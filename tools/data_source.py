"""帳戶資料來源：目前為 mock；之後把 OpenFinanceSource 換成主辦方 API 即可，介面不變。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .market import ASSET_CLASS, TICKERS

DEFAULT_MOCK = Path(__file__).resolve().parent.parent / "data" / "mock_accounts.json"
EMERGENCY_MONTHS = 6


@dataclass
class Snapshot:
    persona: dict
    holdings: pd.DataFrame       # 每筆部位
    tradeable_twd: pd.Series     # 依 proxy 加總、可交易部位（含現金）
    locked_twd: float
    emergency_months: float
    emergency_reserve_twd: float  # 要從可投資金額中保留的現金
    investable_twd: pd.Series    # 扣掉緊急預備金後，交給 optimizer 的部位

    def exposure_by_class(self) -> pd.Series:
        s = self.tradeable_twd.groupby(lambda t: ASSET_CLASS[t]).sum()
        return s / s.sum()

    def flags(self) -> list[str]:
        out = []
        if self.emergency_months < EMERGENCY_MONTHS:
            out.append(f"緊急預備金只夠 {self.emergency_months:.1f} 個月（建議 ≥ {EMERGENCY_MONTHS} 個月），建議先補足現金")
        ss = self.holdings[self.holdings.get("single_stock", False) == True]  # noqa: E712
        total = self.holdings["value"].sum()
        for _, r in ss.iterrows():
            if r["value"] / total > 0.2:
                out.append(f"單一個股 {r['id']} 占總資產 {r['value'] / total:.0%}，集中度偏高")
        eq = self.exposure_by_class().get("equity", 0)
        if eq > 0.8:
            out.append(f"股票類曝險 {eq:.0%}，波動風險高")
        return out


class MockSource:
    def __init__(self, path: str | Path = DEFAULT_MOCK):
        self.data = json.loads(Path(path).read_text(encoding="utf-8"))["personas"]

    def list_personas(self) -> list[str]:
        return list(self.data)

    def snapshot(self, persona_id: str) -> Snapshot:
        p = self.data[persona_id]
        rows = []
        for acc in p["accounts"]:
            for h in acc["holdings"]:
                rows.append({"institution": acc["institution"], "type": acc["type"], **h})
        df = pd.DataFrame(rows)
        for col in ("locked", "single_stock"):
            df[col] = df[col].fillna(False).astype(bool) if col in df else False
        unknown = set(df["proxy"]) - set(TICKERS)
        if unknown:
            raise ValueError(f"未知 proxy：{unknown}")
        tradeable = df[~df["locked"]].groupby("proxy")["value"].sum().reindex(TICKERS).fillna(0.0)
        locked = float(df.loc[df["locked"], "value"].sum())
        cash = tradeable.get("CASH", 0.0)
        months = cash / p["monthly_expense"]
        reserve = min(cash, EMERGENCY_MONTHS * p["monthly_expense"])
        investable = tradeable.copy()
        investable["CASH"] = cash - reserve
        return Snapshot(p, df, tradeable, locked, months, reserve, investable)
