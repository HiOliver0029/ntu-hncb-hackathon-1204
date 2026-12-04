"""風險指標：組合波動、風險貢獻、VaR/CVaR、最大回撤。全部為確定性計算。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .market import TRADING_DAYS


def port_vol(w: np.ndarray, Sigma: np.ndarray) -> float:
    return float(np.sqrt(max(w @ Sigma @ w, 0.0)))


def risk_contributions(w: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """各資產對組合波動的貢獻 RC_i = w_i (Σw)_i / σ_p，加總 = σ_p。"""
    sig = port_vol(w, Sigma)
    if sig == 0:
        return np.zeros_like(w)
    return w * (Sigma @ w) / sig


def risk_contribution_pct(w: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    rc = risk_contributions(w, Sigma)
    s = rc.sum()
    return rc / s if s else rc


def historical_var_cvar(daily_ret: pd.Series | np.ndarray, alpha: float = 0.95, horizon: int = 1) -> tuple[float, float]:
    """歷史模擬法，回傳正值損失（比例）。horizon > 1 用 sqrt-time 近似。"""
    r = np.asarray(daily_ret)
    q = np.quantile(r, 1 - alpha)
    var = -q * np.sqrt(horizon)
    cvar = -r[r <= q].mean() * np.sqrt(horizon)
    return float(var), float(cvar)


def max_drawdown(daily_log_ret: pd.Series | np.ndarray) -> float:
    nav = np.exp(np.cumsum(np.asarray(daily_log_ret)))
    peak = np.maximum.accumulate(nav)
    return float((nav / peak - 1).min())


def summary(daily_log_ret: pd.Series | np.ndarray, rf: float = 0.0) -> dict:
    r = np.asarray(daily_log_ret)
    ann_ret = float(np.exp(r.mean() * TRADING_DAYS) - 1)
    ann_vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
    var95, cvar95 = historical_var_cvar(r)
    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": (ann_ret - rf) / ann_vol if ann_vol else np.nan,
        "max_drawdown": max_drawdown(r),
        "var95_1d": var95,
        "cvar95_1d": cvar95,
    }
