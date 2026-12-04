"""端到端驗證腳本：
1. 三個 persona 跑完整流程（彙整 → 風險旗標 → 最佳化 → 再平衡）
2. Walk-forward 樣本外回測：EW / MinVar / MV(各屬性) / RP
3. 風險模型校準：事前預估波動 vs 事後實現波動
4. 穩定性：mu 加噪聲時 MV 權重的變動（比較 mu shrinkage 0 vs 0.5）

用法：python validate.py [--source synthetic|yfinance] [--out reports/validation.md]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tools.data_source import MockSource
from tools.market import NAMES, TICKERS, TRADING_DAYS, load_prices, to_returns
from tools.optimizer import (PROFILES, build_constraints, estimate_inputs, mean_variance, min_variance,
                             rebalance, risk_parity)
from tools.risk import summary


def pct(x):
    return f"{x:.1%}"


def md(df: pd.DataFrame, floatfmt=".1%") -> str:
    def fmt(v):
        return format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
    cols = [""] + list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for i, r in df.iterrows():
        lines.append("| " + " | ".join([str(i)] + [fmt(v) for v in r.values]) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------ 1. persona 端到端

def persona_section(rets: pd.DataFrame) -> str:
    mu, S = estimate_inputs(rets.iloc[-3 * TRADING_DAYS:])
    src = MockSource()
    out = ["## 1. Persona 端到端\n"]
    for pid in src.list_personas():
        snap = src.snapshot(pid)
        p = snap.persona
        prof = p["default_profile"]
        res = mean_variance(mu, S, build_constraints(prof, TICKERS), PROFILES[prof]["risk_aversion"])
        plan = rebalance(snap.investable_twd, res.weights)
        cur_w = snap.investable_twd / snap.investable_twd.sum()
        cur_vol = float(np.sqrt(cur_w.values @ S.values @ cur_w.values))
        out.append(f"### {p['name']}（{p['age']} 歲，{p['occupation']}，{prof}）\n")
        out.append(f"- 可交易資產 {snap.tradeable_twd.sum():,.0f}，鎖定（保單）{snap.locked_twd:,.0f}，"
                   f"緊急預備金保留 {snap.emergency_reserve_twd:,.0f}，交給 optimizer {snap.investable_twd.sum():,.0f}")
        for f in snap.flags():
            out.append(f"- ⚠️ {f}")
        out.append(f"- 求解：{res.method}，success={res.success}，預期報酬 {pct(res.exp_return)}，"
                   f"預期波動 {pct(res.vol)}（目前 {pct(cur_vol)}）")
        if res.messages:
            out.append(f"- 放寬限制：{res.messages}")
        t = pd.DataFrame({"名稱": [NAMES[x] for x in TICKERS], "目前": cur_w.values,
                          "建議": res.weights.values, "風險貢獻": res.risk_contrib_pct.values}, index=TICKERS)
        out.append("\n" + md(t) + "\n")
        out.append(f"- 再平衡：單邊換手 {pct(plan.turnover)}，交易成本約 {plan.cost_twd:,.0f} 元，"
                   f"略過小額交易 {plan.skipped or '無'}\n")
    return "\n".join(out)


# ------------------------------------------------------------ 2+3. walk-forward

def strategies(mu, S):
    w = {}
    w["EW"] = pd.Series(1 / len(TICKERS), index=TICKERS)
    w["MinVar(穩健限制)"] = min_variance(mu, S, build_constraints("穩健型", TICKERS)).weights
    for prof in PROFILES:
        w[f"MV-{prof}"] = mean_variance(mu, S, build_constraints(prof, TICKERS),
                                        PROFILES[prof]["risk_aversion"]).weights
    w["RP(現金5%)"] = risk_parity(mu, S, cash_weight=0.05).weights
    return w


def walk_forward(rets: pd.DataFrame, lookback_y=3, rebal_days=63):
    simple = np.exp(rets) - 1
    lb = lookback_y * TRADING_DAYS
    daily = {}
    exante = {}
    for start in range(lb, len(rets) - 1, rebal_days):
        mu, S = estimate_inputs(rets.iloc[start - lb:start])
        ws = strategies(mu, S)
        seg = simple.iloc[start:start + rebal_days]
        growth = (1 + seg).cumprod()
        for name, w in ws.items():
            nav = growth.values @ w.values               # 期間內 buy-and-hold
            prev = np.concatenate([[1.0], nav[:-1]])
            daily.setdefault(name, []).append(pd.Series(np.log(nav / prev), index=seg.index))
            exante.setdefault(name, []).append(np.sqrt(w.values @ S.values @ w.values))
    perf = {k: pd.concat(v) for k, v in daily.items()}
    rf = float(np.exp(rets["CASH"].mean() * TRADING_DAYS) - 1)
    tbl = pd.DataFrame({k: summary(v, rf=rf) for k, v in perf.items()}).T
    tbl["exante_vol(平均)"] = [np.mean(exante[k]) for k in tbl.index]
    tbl["實現/預估"] = tbl["ann_vol"] / tbl["exante_vol(平均)"]
    return tbl


# ------------------------------------------------------------ 4. 穩定性

def multi_path(n_paths=20, years=12):
    """synthetic 多條路徑的 walk-forward 平均，避免單一路徑的運氣主導結論。"""
    tbls = [walk_forward(to_returns(load_prices("synthetic", years=years, seed=s))).astype(float)
            for s in range(100, 100 + n_paths)]
    mean = sum(tbls) / n_paths
    win = sum((t["sharpe"] > t.loc["EW", "sharpe"]).astype(float) for t in tbls) / n_paths
    out = mean[["ann_return", "ann_vol", "sharpe", "max_drawdown", "實現/預估"]].copy()
    out["Sharpe勝EW比例"] = win
    return out


def block_bootstrap(rets: pd.DataFrame, rng, block=21) -> pd.DataFrame:
    n = len(rets)
    starts = rng.integers(0, n - block, size=n // block + 1)
    idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
    return pd.DataFrame(rets.values[idx], columns=rets.columns)


def stability(rets: pd.DataFrame, n_trials=30, seed=0):
    """同一個 3 年視窗做 block bootstrap 重抽，看估計誤差造成的權重變動（單邊換手）。"""
    rng = np.random.default_rng(seed)
    win = rets.iloc[-3 * TRADING_DAYS:]
    samples = [block_bootstrap(win, rng) for _ in range(n_trials)]
    rows = {}
    for shrink in (0.0, 0.5, 0.9, 1.0):
        base = mean_variance(*estimate_inputs(win, mu_shrink=shrink), build_constraints("穩健型", TICKERS), PROFILES["穩健型"]["risk_aversion"]).weights
        tos = [0.5 * (mean_variance(*estimate_inputs(b, mu_shrink=shrink), build_constraints("穩健型", TICKERS),
                                     PROFILES["穩健型"]["risk_aversion"]).weights.values - base.values).__abs__().sum() for b in samples]
        rows[f"MV mu_shrink={shrink}"] = {"平均換手": np.mean(tos), "最大換手": np.max(tos)}
    base = risk_parity(*estimate_inputs(win), cash_weight=0.05).weights.values
    tos = [0.5 * np.abs(risk_parity(*estimate_inputs(b), cash_weight=0.05).weights.values - base).sum() for b in samples]
    rows["RP（不用 mu）"] = {"平均換手": np.mean(tos), "最大換手": np.max(tos)}
    return pd.DataFrame(rows).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synthetic")
    ap.add_argument("--years", type=float, default=12)
    ap.add_argument("--out", default="reports/validation.md")
    a = ap.parse_args()
    kw = {"years": a.years} if a.source == "synthetic" else {}
    rets = to_returns(load_prices(a.source, **kw))

    parts = [f"# 驗證報告（資料來源：{a.source}，{rets.index[0].date()} ~ {rets.index[-1].date()}）\n"]
    if a.source == "synthetic":
        parts.append("> ⚠️ 合成資料：報酬/波動/相關性為示意假設，本報告只驗證「流程與數值正確性」，"
                     "**不代表任何策略的真實績效**。\n")
    parts.append(persona_section(rets))
    parts.append("## 2. Walk-forward 樣本外回測（3 年回看、每季再平衡、期間 buy-and-hold、未計交易成本；Sharpe 以現金利率為 rf）\n")
    parts.append(md(walk_forward(rets).astype(float), ".3f"))
    parts.append("\n`實現/預估` 接近 1 表示風險模型校準良好；明顯 > 1 代表低估風險（厚尾、相關性上升）。\n")
    if a.source == "synthetic":
        parts.append("> 單一路徑的報酬/Sharpe 主要是抽樣運氣（此路徑兩檔債券實現報酬為負）；看下表多路徑平均。\n")
        parts.append("### 2b. 20 條獨立 synthetic 路徑的平均\n")
        parts.append(md(multi_path(), ".3f"))
        parts.append("\n")
    parts.append("## 3. 穩定性：3 年視窗 block bootstrap 30 次，權重相對原始估計的單邊換手（穩健型）\n")
    parts.append(md(stability(rets).astype(float), ".1%"))
    parts.append("\n換手越低代表對估計誤差越不敏感。\n")

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
