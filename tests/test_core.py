import numpy as np
import pandas as pd
import pytest

from tools.data_source import MockSource
from tools.market import ASSET_CLASS, TICKERS, load_prices, to_returns
from tools.optimizer import (PROFILES, Constraints, build_constraints, efficient_frontier, ensure_feasible,
                             estimate_inputs, mean_variance, min_variance, rebalance, risk_parity)
from tools.risk import max_drawdown, risk_contributions, port_vol


@pytest.fixture(scope="module")
def inputs():
    rets = to_returns(load_prices("synthetic", years=5, seed=1))
    return estimate_inputs(rets)


def _check_constraints(w: pd.Series, cons: Constraints, tol=1e-6):
    assert abs(w.sum() - 1) < tol
    assert (w.values >= cons.lower - tol).all() and (w.values <= cons.upper + tol).all()
    for cls, cap in cons.class_max.items():
        assert w[[t for t in w.index if ASSET_CLASS[t] == cls]].sum() <= cap + tol
    for cls, flo in cons.class_min.items():
        assert w[[t for t in w.index if ASSET_CLASS[t] == cls]].sum() >= flo - tol


def test_sigma_psd(inputs):
    _, S = inputs
    assert np.linalg.eigvalsh(S.values).min() > 0


@pytest.mark.parametrize("profile", list(PROFILES))
@pytest.mark.parametrize("seed", range(5))
def test_mv_respects_constraints(profile, seed):
    mu, S = estimate_inputs(to_returns(load_prices("synthetic", years=4, seed=seed)))
    cons = build_constraints(profile, TICKERS)
    r = mean_variance(mu, S, cons, PROFILES[profile]["risk_aversion"])
    assert r.success
    _check_constraints(r.weights, cons)


def test_mv_matches_closed_form():
    """只有 sum=1、寬鬆 bounds 時，SLSQP 應等於解析解 w = Σ⁻¹(μ-η1)/λ。"""
    rng = np.random.default_rng(0)
    n, lam = 5, 4.0
    A = rng.standard_normal((n, n)); S = A @ A.T / n + 0.05 * np.eye(n)
    mu = rng.normal(0.06, 0.03, n)
    Si = np.linalg.inv(S); one = np.ones(n)
    eta = (one @ Si @ mu - lam) / (one @ Si @ one)
    w_star = Si @ (mu - eta * one) / lam
    idx = [f"A{i}" for i in range(n)]
    cons = Constraints(idx, np.full(n, -10.0), np.full(n, 10.0))
    r = mean_variance(pd.Series(mu, idx), pd.DataFrame(S, idx, idx), cons, lam)
    np.testing.assert_allclose(r.weights.values, w_star, atol=1e-5)


def test_risk_parity_equal_contrib(inputs):
    mu, S = inputs
    r = risk_parity(mu, S, cash_weight=0.0)
    risky = [t for t in TICKERS if t != "CASH"]
    rc = r.risk_contrib_pct[risky]
    np.testing.assert_allclose(rc.values, 1 / len(risky), atol=1e-4)


def test_rc_sums_to_vol(inputs):
    _, S = inputs
    w = np.full(len(TICKERS), 1 / len(TICKERS))
    assert abs(risk_contributions(w, S.values).sum() - port_vol(w, S.values)) < 1e-12


def test_min_var_is_lowest(inputs):
    mu, S = inputs
    cons = lambda: build_constraints("穩健型", TICKERS)
    mv = min_variance(mu, S, cons())
    for lam in (1, 3, 10):
        assert mv.vol <= mean_variance(mu, S, cons(), lam).vol + 1e-6


def test_frontier_monotone(inputs):
    mu, S = inputs
    f = efficient_frontier(mu, S, build_constraints("積極型", TICKERS))
    assert (np.diff(f["vol"]) >= -1e-6).all()
    assert (np.diff(f["exp_return"]) >= -1e-6).all()


def test_infeasible_gets_relaxed():
    cons = build_constraints("保守型", TICKERS)
    cons.upper[:] = 0.1  # 8 檔 × 10% < 100%
    fixed, msgs = ensure_feasible(cons)
    assert msgs and fixed.upper.sum() >= 1


def test_rebalance_preserves_total_and_skips_small():
    tw = pd.Series({"0050.TW": 0.4, "00679B.TWO": 0.5, "CASH": 0.1})
    cur = pd.Series({"0050.TW": 39_000.0, "00679B.TWO": 1_000.0, "CASH": 60_000.0})
    plan = rebalance(cur, tw, min_trade_twd=5000)
    assert abs(plan.trades["after_twd"].sum() - cur.sum()) < 1e-6
    assert "0050.TW" in plan.skipped           # 只差 1,000，略過
    assert plan.trades.loc["00679B.TWO", "trade_twd"] == pytest.approx(49_000)


def test_mock_snapshots():
    src = MockSource()
    xm = src.snapshot("xiaoming")
    assert any("台積電" in f for f in xm.flags())
    chen = src.snapshot("student_chen")
    assert chen.emergency_months < 6 and any("緊急預備金" in f for f in chen.flags())
    wang = src.snapshot("auntie_wang")
    assert wang.locked_twd == 800_000
    assert wang.investable_twd.sum() == pytest.approx(wang.tradeable_twd.sum() - wang.emergency_reserve_twd)


def test_max_drawdown_simple():
    r = np.log(np.array([1.0, 0.5, 1.5]))  # NAV: 1 → 0.5 → 0.75
    assert max_drawdown(r) == pytest.approx(-0.5)


def test_bl_prior_recovers_reference():
    """mu 完全等於均衡報酬、λ=δ、限制寬鬆時，MV 應還原參考組合（BL 一致性檢查）。"""
    from tools.optimizer import REFERENCE_WEIGHTS, implied_returns, shrunk_covariance
    S = shrunk_covariance(to_returns(load_prices("synthetic", years=5, seed=3)))
    mu = implied_returns(S, delta=2.5)
    n = len(TICKERS)
    cons = Constraints(TICKERS, np.full(n, -1.0), np.full(n, 2.0))
    r = mean_variance(mu, S, cons, 2.5)
    ref = pd.Series(REFERENCE_WEIGHTS)[TICKERS]
    np.testing.assert_allclose(r.weights[ref.index[:-1]].values, ref.values[:-1], atol=2e-3)


def test_cash_variance_not_inflated():
    rets = to_returns(load_prices("synthetic", years=3, seed=2))
    _, S = estimate_inputs(rets)
    assert np.sqrt(S.loc["CASH", "CASH"]) < 0.01


def test_zero_vol_cash_column():
    rets = to_returns(load_prices("synthetic", years=3, seed=2))
    rets["CASH"] = 0.017 / 252  # yfinance 模式：固定利率現金
    mu, S = estimate_inputs(rets)
    assert S.loc["CASH"].abs().sum() == 0 and np.isfinite(S.values).all()
    r = mean_variance(mu, S, build_constraints("穩健型", TICKERS), 5.0)
    assert r.success
