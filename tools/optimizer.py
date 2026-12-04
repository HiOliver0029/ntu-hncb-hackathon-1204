"""確定性投組最佳化：參數估計、限制條件、MV / 最小變異 / 風險平價、再平衡。

LLM 不碰這裡的任何數字：agent 只負責選 profile 與 what-if 參數，數值一律由本模組產生，
並在 OptResult.trace 留下可追溯的輸入與求解資訊。

求解器：預設 scipy（SLSQP / L-BFGS-B / linprog），不依賴 cvxpy，方便在任何環境跑。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from sklearn.covariance import LedoitWolf

from .market import ASSET_CLASS, TRADING_DAYS
from .risk import port_vol, risk_contribution_pct

TOL = 1e-6

# ---------------------------------------------------------------- 參數估計

# 參考組合（用來推 Black-Litterman 均衡報酬，不是建議配置）
REFERENCE_WEIGHTS = {
    "0050.TW": 0.15, "00878.TW": 0.05, "00646.TW": 0.20, "00662.TW": 0.15,
    "00679B.TWO": 0.15, "00720B.TWO": 0.15, "00635U.TW": 0.05, "CASH": 0.10,
}


def shrunk_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """年化共變異數：對「相關係數」做 Ledoit-Wolf，再乘回樣本波動。

    直接對共變異數做 LW 會把收縮目標設成 scaled identity，現金這種近零波動的資產會被
    拉高變異數（v0 驗證時 MinVar 的實現/預估波動只有 0.32 就是這個原因）。
    零波動欄位（如固定利率現金）不進 LW，變異數設為 0。
    """
    cols = returns.columns
    sd = returns.std(ddof=1)
    live = sd[sd > 1e-10].index
    z = (returns[live] - returns[live].mean()) / sd[live]
    corr = LedoitWolf(assume_centered=True).fit(z.values).covariance_
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)
    cov = pd.DataFrame(0.0, index=cols, columns=cols)
    cov.loc[live, live] = corr * np.outer(sd[live], sd[live]) * TRADING_DAYS
    return cov


def implied_returns(Sigma: pd.DataFrame, w_ref: dict | None = None, delta: float = 2.5,
                    rf: float = 0.017) -> pd.Series:
    """Black-Litterman 均衡報酬 π = rf + δ Σ w_ref（反推：持有參考組合是最適的報酬）。"""
    w = pd.Series(w_ref or REFERENCE_WEIGHTS).reindex(Sigma.index).fillna(0.0)
    return rf + delta * Sigma @ w


def estimate_inputs(
    returns: pd.DataFrame,
    mu_prior: pd.Series | None = None,
    mu_shrink: float = 1.0,
    delta: float = 2.5,
) -> tuple[pd.Series, pd.DataFrame]:
    """年化 mu 與 Sigma。

    Sigma：相關係數 Ledoit-Wolf shrinkage。
    mu：樣本均值（3 年的 SE 約 σ/√3，20% 波動就是 ±11%，幾乎是噪聲）往 BL 均衡報酬收縮。
        v0 收縮到截面平均會讓所有 risky 資產的 μ 幾乎相同，optimizer 只挑低波動資產、股票權重變 0。
        v1 驗證（validate.py §3）：只要混入 ≥10% 樣本均值就出現角解、bootstrap 換手 ~25%；
        因此預設 mu_shrink=1.0（純均衡報酬），之後要 tilt 請用明確的 BL views，而非樣本均值。
    """
    cols = returns.columns
    Sigma = shrunk_covariance(returns)
    mu_s = returns.mean() * TRADING_DAYS
    rf = float(mu_s["CASH"]) if "CASH" in cols else 0.017
    if mu_prior is None:
        mu_prior = implied_returns(Sigma, delta=delta, rf=rf)
    mu = (1 - mu_shrink) * mu_s + mu_shrink * mu_prior.reindex(cols)
    if "CASH" in cols:
        mu["CASH"] = rf
    return mu, Sigma


# ---------------------------------------------------------------- 風險屬性 → 限制條件

PROFILES: dict[str, dict] = {
    # risk_aversion λ：效用 = w'mu - λ/2 w'Σw。均衡報酬用 δ=2.5，λ=δ 時（無限制）會還原參考組合；
    # λ > δ 等比例降低風險資產、補現金；λ < δ 則加槓桿方向（被現金下限與類別上限擋住）。
    "保守型": dict(risk_aversion=4.5, class_max={"equity": 0.30, "gold": 0.10}, min_cash=0.10, max_single=0.40),
    "穩健型": dict(risk_aversion=3.0, class_max={"equity": 0.60, "gold": 0.15}, min_cash=0.05, max_single=0.40),
    "積極型": dict(risk_aversion=2.0, class_max={"equity": 0.90, "gold": 0.15}, min_cash=0.02, max_single=0.50),
}


@dataclass
class Constraints:
    tickers: list[str]
    lower: np.ndarray
    upper: np.ndarray
    class_max: dict[str, float] = field(default_factory=dict)
    class_min: dict[str, float] = field(default_factory=dict)

    def class_matrix(self, cls: str) -> np.ndarray:
        return np.array([1.0 if ASSET_CLASS.get(t) == cls else 0.0 for t in self.tickers])

    def describe(self) -> dict:
        return {
            "bounds": {t: (round(l, 4), round(u, 4)) for t, l, u in zip(self.tickers, self.lower, self.upper)},
            "class_max": self.class_max,
            "class_min": self.class_min,
        }


def build_constraints(profile: str, tickers: list[str], extra_class_max: dict | None = None) -> Constraints:
    p = PROFILES[profile]
    lower = np.zeros(len(tickers))
    upper = np.full(len(tickers), p["max_single"])
    class_min = {}
    if "CASH" in tickers:
        i = tickers.index("CASH")
        lower[i] = p["min_cash"]
        upper[i] = 1.0  # 現金不受單一上限
        class_min["cash"] = p["min_cash"]
    class_max = dict(p["class_max"])
    if extra_class_max:
        class_max.update(extra_class_max)
    return Constraints(tickers, lower, upper, class_max, class_min)


def _linear_constraints(c: Constraints):
    """回傳 A_ub, b_ub（A w <= b）與 A_eq, b_eq。"""
    A_ub, b_ub = [], []
    for cls, cap in c.class_max.items():
        A_ub.append(c.class_matrix(cls)); b_ub.append(cap)
    for cls, flo in c.class_min.items():
        A_ub.append(-c.class_matrix(cls)); b_ub.append(-flo)
    n = len(c.tickers)
    A_eq, b_eq = np.ones((1, n)), np.array([1.0])
    return (np.array(A_ub) if A_ub else None), (np.array(b_ub) if b_ub else None), A_eq, b_eq


def feasible_point(c: Constraints) -> np.ndarray | None:
    A_ub, b_ub, A_eq, b_eq = _linear_constraints(c)
    res = linprog(np.zeros(len(c.tickers)), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=list(zip(c.lower, c.upper)), method="highs")
    return res.x if res.status == 0 else None


def ensure_feasible(c: Constraints, max_iter: int = 10) -> tuple[Constraints, list[str]]:
    """不可行時逐步放寬（單一上限 → 類別上限），並回報放寬了什麼，讓 agent 告知使用者。"""
    msgs: list[str] = []
    for _ in range(max_iter):
        if feasible_point(c) is not None:
            return c, msgs
        if c.upper.sum() < 1 - TOL:
            c.upper = np.minimum(c.upper + 0.1, 1.0)
            msgs.append("單一資產上限不足以湊滿 100%，已放寬 10 個百分點")
            continue
        for cls in list(c.class_max):
            c.class_max[cls] = min(c.class_max[cls] + 0.1, 1.0)
        msgs.append("類別上限互相衝突，已全部放寬 10 個百分點")
    raise ValueError("限制條件放寬後仍不可行，請檢查輸入")


# ---------------------------------------------------------------- 求解結果

@dataclass
class OptResult:
    method: str
    weights: pd.Series
    exp_return: float
    vol: float
    risk_contrib_pct: pd.Series
    success: bool
    messages: list[str]
    trace: dict

    def table(self) -> pd.DataFrame:
        return pd.DataFrame({"weight": self.weights, "risk_contrib": self.risk_contrib_pct}).round(4)


def _result(method, w, mu, Sigma, ok, msgs, trace) -> OptResult:
    w = np.where(np.abs(w) < 1e-6, 0.0, w) + 0.0  # +0.0 去掉 -0.0
    w = w / w.sum()
    idx = mu.index
    S = Sigma.values
    return OptResult(
        method=method,
        weights=pd.Series(w, index=idx),
        exp_return=float(w @ mu.values),
        vol=port_vol(w, S),
        risk_contrib_pct=pd.Series(np.round(risk_contribution_pct(w, S), 10) + 0.0, index=idx),
        success=ok,
        messages=msgs,
        trace=trace,
    )


# ---------------------------------------------------------------- 最佳化方法

def mean_variance(mu: pd.Series, Sigma: pd.DataFrame, cons: Constraints, risk_aversion: float) -> OptResult:
    """max w'mu - λ/2 w'Σw  s.t.  sum w = 1, bounds, 類別上下限（凸 QP，用 SLSQP 從可行點出發）。"""
    cons, msgs = ensure_feasible(cons)
    m, S, lam = mu.values, Sigma.values, risk_aversion
    A_ub, b_ub, _, _ = _linear_constraints(cons)
    sc = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)}]
    if A_ub is not None:
        sc.append({"type": "ineq", "fun": lambda w: b_ub - A_ub @ w, "jac": lambda w: -A_ub})
    x0 = feasible_point(cons)
    res = minimize(
        lambda w: -(w @ m) + 0.5 * lam * w @ S @ w,
        x0,
        jac=lambda w: -m + lam * S @ w,
        bounds=list(zip(cons.lower, cons.upper)),
        constraints=sc,
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    trace = {"solver": "scipy.SLSQP", "risk_aversion": lam, "constraints": cons.describe(),
             "mu": mu.round(4).to_dict(), "status": res.message, "iterations": int(res.nit)}
    return _result("mean_variance", res.x, mu, Sigma, bool(res.success), msgs, trace)


def min_variance(mu: pd.Series, Sigma: pd.DataFrame, cons: Constraints) -> OptResult:
    r = mean_variance(pd.Series(0.0, index=mu.index), Sigma, cons, risk_aversion=1.0)
    out = _result("min_variance", r.weights.values, mu, Sigma, r.success, r.messages, r.trace)
    return out


def risk_parity(mu: pd.Series, Sigma: pd.DataFrame, budget: np.ndarray | None = None,
                cash_weight: float = 0.0) -> OptResult:
    """風險平價（Spinu 凸化）：min ½ y'Σy - Σ b_i log y_i，w = y / sum(y)。

    現金波動≈0 會讓解發散，所以只對 risky 資產求解，再依 cash_weight 補現金。
    """
    risky = [t for t in mu.index if ASSET_CLASS.get(t) != "cash"]
    S = Sigma.loc[risky, risky].values
    n = len(risky)
    b = np.full(n, 1.0 / n) if budget is None else np.asarray(budget) / np.sum(budget)
    res = minimize(
        lambda y: 0.5 * y @ S @ y - b @ np.log(y),
        np.full(n, 1.0 / np.sqrt(np.diag(S).mean())),
        jac=lambda y: S @ y - b / y,
        bounds=[(1e-10, None)] * n,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 5000},
    )
    w_r = res.x / res.x.sum()
    w = pd.Series(0.0, index=mu.index)
    w[risky] = w_r * (1 - cash_weight)
    if "CASH" in w.index:
        w["CASH"] = cash_weight
    trace = {"solver": "scipy.L-BFGS-B (Spinu)", "budget": dict(zip(risky, b.round(4))),
             "cash_weight": cash_weight, "status": str(res.message)}
    return _result("risk_parity", w.values, mu, Sigma, bool(res.success), [], trace)


def efficient_frontier(mu, Sigma, cons, lambdas=(50, 20, 10, 5, 3, 2, 1, 0.5)) -> pd.DataFrame:
    rows = []
    for lam in lambdas:
        r = mean_variance(mu, Sigma, Constraints(cons.tickers, cons.lower.copy(), cons.upper.copy(),
                                                 dict(cons.class_max), dict(cons.class_min)), lam)
        rows.append({"risk_aversion": lam, "exp_return": r.exp_return, "vol": r.vol})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 再平衡

@dataclass
class RebalancePlan:
    trades: pd.DataFrame   # 每檔：current, target, trade_twd
    turnover: float        # 單邊換手率
    cost_twd: float
    skipped: list[str]


def rebalance(current_twd: pd.Series, target_w: pd.Series, tc_bps: float = 15.0,
              min_trade_twd: float = 5000.0) -> RebalancePlan:
    """把現值（TWD）調到目標權重。小於 min_trade_twd 的交易略過，差額由現金吸收。"""
    idx = target_w.index
    cur = current_twd.reindex(idx).fillna(0.0)
    total = cur.sum()
    trade = target_w * total - cur
    skipped = [t for t in idx if t != "CASH" and 0 < abs(trade[t]) < min_trade_twd]
    trade[skipped] = 0.0
    if "CASH" in idx:  # 現金自動吸收淨流量，維持總額不變
        trade["CASH"] = -trade.drop("CASH").sum()
    risky_trades = trade.drop("CASH", errors="ignore")
    cost = float(risky_trades.abs().sum() * tc_bps / 1e4)
    df = pd.DataFrame({"current_twd": cur, "target_w": target_w, "trade_twd": trade,
                       "after_twd": cur + trade}).round(2)
    return RebalancePlan(df, float(risky_trades.abs().sum() / 2 / total), cost, skipped)
