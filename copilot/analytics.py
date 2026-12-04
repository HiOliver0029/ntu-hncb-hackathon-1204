"""情境分析：壓力測試與蒙地卡羅財富投影（確定性種子，可重現）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from tools.market import ASSET_CLASS

# 股市下跌情境下其他資產的假設反應（示意用，畫面上會標示為假設）
STRESS_BETA = {"equity": 1.0, "bond": -0.10, "gold": -0.15, "cash": 0.0}


def stress_test(weights: pd.Series, equity_shock: float) -> dict:
    """回傳各類資產情境報酬與組合損益（比例）。"""
    cls_ret = {c: equity_shock * b for c, b in STRESS_BETA.items()}
    r = sum(w * cls_ret[ASSET_CLASS[t]] for t, w in weights.items())
    return {"class_return": cls_ret, "portfolio_return": float(r)}


def project(w: pd.Series, mu: pd.Series, Sigma: pd.DataFrame, start_twd: float, years: int = 10,
            monthly_twd: float = 0.0, n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """以組合 μ、σ 做月頻對數常態模擬，回傳每年的 P5 / P50 / P95 資產與累計投入。"""
    w = w.reindex(mu.index).fillna(0).values
    m_ann = float(w @ mu.values)
    s_ann = float(np.sqrt(w @ Sigma.values @ w))
    m, s = m_ann / 12, s_ann / np.sqrt(12)
    rng = np.random.default_rng(seed)
    steps = years * 12
    rets = np.exp(rng.normal(m - 0.5 * s * s, s, size=(n, steps))) - 1
    v = np.full(n, float(start_twd))
    rows = [{"年": 0, "悲觀 P5": start_twd, "中位數 P50": start_twd, "樂觀 P95": start_twd, "累計投入": start_twd}]
    for k in range(steps):
        v = v * (1 + rets[:, k]) + monthly_twd
        if (k + 1) % 12 == 0:
            p5, p50, p95 = np.percentile(v, [5, 50, 95])
            rows.append({"年": (k + 1) // 12, "悲觀 P5": p5, "中位數 P50": p50, "樂觀 P95": p95,
                         "累計投入": start_twd + monthly_twd * (k + 1)})
    return pd.DataFrame(rows).set_index("年")
