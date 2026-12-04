"""合規檢查：配置面（適合度、集中度、預備金…）與文字面（禁用語、數字一致、池外標的）。"""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from tools.market import ASSET_CLASS, TICKERS
from tools.optimizer import PROFILES

DISCLAIMER = ("本建議由系統依您提供的資料與風險屬性試算，僅供參考，不構成投資建議或獲利保證；"
              "投資一定有風險，過去績效不代表未來表現，請審慎評估並詳閱各商品公開說明書。")

BANNED = ["保證", "穩賺", "必賺", "必漲", "無風險", "零風險", "一定會漲", "穩定獲利", "包賺", "穩賠不了"]


@dataclass
class Check:
    id: str
    name: str
    status: str  # pass | warn | fail
    detail: str

    @property
    def icon(self) -> str:
        return {"pass": "✅", "warn": "⚠️", "fail": "❌"}[self.status]


def class_weights(w: pd.Series) -> pd.Series:
    return w.groupby(lambda t: ASSET_CLASS[t]).sum().reindex(["equity", "bond", "gold", "cash"]).fillna(0.0)


def check_allocation(target_w: pd.Series, opt_w: pd.Series, profile: str, snapshot, turnover: float,
                     goal_reserve: float = 0.0, goal_amount: float | None = None) -> list[Check]:
    p = PROFILES[profile]
    out: list[Check] = []
    outside = [t for t, v in target_w.items() if v > 1e-6 and t not in TICKERS]
    out.append(Check("A1", "商品池", "fail" if outside else "pass",
                     f"池外標的：{outside}" if outside else "所有標的皆在核可商品池（ETF + 定存）"))
    cw = class_weights(opt_w)
    viol = [f"{c} {cw[c]:.1%} > {cap:.0%}" for c, cap in p["class_max"].items() if cw[c] > cap + 1e-4]
    if cw["cash"] < p["min_cash"] - 1e-4:
        viol.append(f"現金 {cw['cash']:.1%} < {p['min_cash']:.0%}")
    out.append(Check("A2", f"適合度（{profile}）", "fail" if viol else "pass",
                     "；".join(viol) if viol else
                     f"股票 {cw['equity']:.1%} ≤ {p['class_max']['equity']:.0%}，現金 ≥ {p['min_cash']:.0%}"))
    risky = opt_w.drop("CASH", errors="ignore")
    over = risky[risky > p["max_single"] + 1e-4]
    out.append(Check("A3", "單一標的上限", "fail" if len(over) else "pass",
                     f"超過 {p['max_single']:.0%}：{list(over.index)}" if len(over) else f"單一 ETF ≤ {p['max_single']:.0%}"))
    if snapshot.emergency_months < 6:
        out.append(Check("A4", "緊急預備金", "warn",
                         f"僅 {snapshot.emergency_months:.1f} 個月，已保留 {snapshot.emergency_reserve_twd:,.0f} 元不投入並提示補足至 6 個月"))
    else:
        out.append(Check("A4", "緊急預備金", "pass",
                         f"{snapshot.emergency_months:.1f} 個月，已保留 {snapshot.emergency_reserve_twd:,.0f} 元不投入"))
    out.append(Check("A5", "鎖定資產", "pass",
                     f"保單等不可交易資產 {snapshot.locked_twd:,.0f} 元未納入交易" if snapshot.locked_twd else "無鎖定資產"))
    out.append(Check("A6", "換手揭露", "warn" if turnover > 0.5 else "pass",
                     f"單邊換手 {turnover:.0%}，建議分 2–3 批執行以降低時點風險" if turnover > 0.5 else f"單邊換手 {turnover:.0%}"))
    if goal_amount:
        short = goal_amount - goal_reserve
        out.append(Check("A7", "目標資金", "warn" if short > 1 else "pass",
                         f"可預留 {goal_reserve:,.0f} 元，仍差 {short:,.0f} 元" if short > 1 else
                         f"已預留 {goal_reserve:,.0f} 元放定存，不承擔市場風險"))
    return out


def _allowed_pcts(facts) -> set[float]:
    vals: set[float] = {100.0}

    def walk(x, key=""):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, key if key.endswith("_pct") else k)  # *_pct 底下的巢狀值也算
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif isinstance(x, (int, float)) and key.endswith("_pct"):
            vals.add(round(abs(float(x)), 1))
    walk(facts)
    return vals


_CODE = re.compile(r"(?<![\d,.])(\d{4}|00\d{3}[A-Z]?)(?![\d,.%萬元年月日歲])")


def check_text(text: str, facts: dict, allowed_codes: set[str]) -> list[Check]:
    out: list[Check] = []
    hit = [b for b in BANNED if b in text]
    out.append(Check("T1", "禁用語", "fail" if hit else "pass", f"出現：{hit}" if hit else "無保證獲利等用語"))
    allowed = _allowed_pcts(facts)
    bad = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%", text):
        v = float(m.group(1))
        if not any(abs(v - a) <= 0.6 for a in allowed):
            bad.append(m.group(0))
    out.append(Check("T2", "數字一致", "fail" if bad else "pass",
                     f"說明中的數字與計算結果不符：{bad}" if bad else "說明中的百分比皆來自計算結果"))
    codes = {c for c in _CODE.findall(text) if not (1900 <= int(re.sub(r'\D', '', c) or 0) <= 2100 and len(c) == 4)}
    extra = sorted(c for c in codes if c not in allowed_codes)
    out.append(Check("T3", "不推薦池外個股", "fail" if extra else "pass",
                     f"提及池外代號：{extra}" if extra else "未推薦商品池以外的標的"))
    return out


def passed(checks: list[Check]) -> bool:
    return all(c.status != "fail" for c in checks)
