"""市場資料：資產池定義、價格載入（yfinance / 合成資料）與報酬率計算。

注意：synthetic 模式的年化報酬、波動、相關係數是「示意用假設」，只用來驗證流程，
不代表任何真實預期。正式 demo 請改用 source="yfinance" 並先快取成 parquet。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass(frozen=True)
class Asset:
    ticker: str
    name: str
    asset_class: str  # equity / bond / gold / cash


UNIVERSE: list[Asset] = [
    Asset("0050.TW", "元大台灣50", "equity"),
    Asset("00878.TW", "國泰永續高股息", "equity"),
    Asset("00646.TW", "元大S&P500", "equity"),
    Asset("00662.TW", "富邦NASDAQ", "equity"),
    Asset("00679B.TWO", "元大美債20年", "bond"),
    Asset("00720B.TWO", "元大投資級公司債", "bond"),
    Asset("00635U.TW", "元大S&P黃金", "gold"),
    Asset("CASH", "台幣定存", "cash"),
]
TICKERS = [a.ticker for a in UNIVERSE]
ASSET_CLASS = {a.ticker: a.asset_class for a in UNIVERSE}
NAMES = {a.ticker: a.name for a in UNIVERSE}

# ---- synthetic 假設（年化）：僅供驗證流程 ----
_SYN_MU = np.array([0.09, 0.07, 0.09, 0.11, 0.03, 0.04, 0.05, 0.017])
_SYN_VOL = np.array([0.20, 0.15, 0.17, 0.24, 0.14, 0.07, 0.15, 0.001])
_SYN_CORR = np.array([
    #  0050  878   646   662   679B  720B  gold  cash
    [1.00, 0.85, 0.55, 0.60, -0.10, 0.10, 0.05, 0.0],
    [0.85, 1.00, 0.45, 0.45, -0.05, 0.15, 0.05, 0.0],
    [0.55, 0.45, 1.00, 0.90, -0.15, 0.20, 0.05, 0.0],
    [0.60, 0.45, 0.90, 1.00, -0.15, 0.15, 0.05, 0.0],
    [-0.10, -0.05, -0.15, -0.15, 1.00, 0.60, 0.25, 0.0],
    [0.10, 0.15, 0.20, 0.15, 0.60, 1.00, 0.20, 0.0],
    [0.05, 0.05, 0.05, 0.05, 0.25, 0.20, 1.00, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
])


def synthetic_prices(years: float = 10, seed: int = 7, fat_tails: bool = True) -> pd.DataFrame:
    """以多變量（可選 t 分配厚尾）幾何布朗運動產生日價格。"""
    rng = np.random.default_rng(seed)
    n = int(years * TRADING_DAYS)
    d = len(TICKERS)
    cov_d = np.outer(_SYN_VOL, _SYN_VOL) * _SYN_CORR / TRADING_DAYS
    L = np.linalg.cholesky(cov_d + 1e-12 * np.eye(d))
    z = rng.standard_normal((n, d))
    if fat_tails:  # t(5) 縮放成單位變異
        nu = 5
        z = z / np.sqrt(rng.chisquare(nu, size=(n, 1)) / nu) * np.sqrt((nu - 2) / nu)
    shocks = z @ L.T
    drift = (_SYN_MU - 0.5 * _SYN_VOL**2) / TRADING_DAYS
    logp = np.cumsum(drift + shocks, axis=0)
    idx = pd.bdate_range("2016-01-04", periods=n)
    return pd.DataFrame(100 * np.exp(logp), index=idx, columns=TICKERS)


def yfinance_prices(start: str = "2016-01-01", cash_rate: float = 0.017) -> pd.DataFrame:
    """從 yfinance 抓還原收盤價；CASH 以固定定存利率合成。需要網路。"""
    import yfinance as yf  # 延遲匯入：沒裝也不影響 synthetic 模式

    risky = [t for t in TICKERS if t != "CASH"]
    px = yf.download(risky, start=start, auto_adjust=True, progress=False)["Close"]
    px = px[risky].dropna(how="all").ffill().dropna()
    days = np.arange(len(px))
    px["CASH"] = 100 * (1 + cash_rate) ** (days / TRADING_DAYS)
    return px[TICKERS]


def load_prices(source: str = "synthetic", cache: str | Path | None = None, **kw) -> pd.DataFrame:
    """source: 'synthetic' | 'yfinance' | 'cache'。yfinance 抓完會寫入 cache（若有指定）。"""
    if source == "cache":
        return pd.read_parquet(cache) if str(cache).endswith(".parquet") else pd.read_csv(cache, index_col=0, parse_dates=True)
    if source == "yfinance":
        px = yfinance_prices(**kw)
        if cache:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            px.to_csv(cache) if str(cache).endswith(".csv") else px.to_parquet(cache)
        return px
    return synthetic_prices(**kw)


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices).diff().dropna()
