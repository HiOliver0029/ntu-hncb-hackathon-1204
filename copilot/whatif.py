"""What-if：把使用者的自然語言轉成「結構化參數」，數值計算交給 pipeline。

LLM 只負責抽取參數（並經 pydantic 驗證），失敗就用規則式解析，兩者都留在 trace。
"""
from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from . import gateway, llm
from .shield import block_secrets

Kind = Literal["goal", "profile", "stress", "contribution", "unknown"]


class WhatIf(BaseModel):
    kind: Kind = "unknown"
    amount_twd: Optional[float] = Field(None, ge=0, le=1e9, description="一次性支出金額（goal）")
    months: Optional[int] = Field(None, ge=0, le=600, description="距今幾個月要用到")
    profile: Optional[Literal["保守型", "穩健型", "積極型"]] = None
    equity_shock: Optional[float] = Field(None, ge=-0.9, le=0.5, description="股市情境報酬，如 -0.3")
    monthly_twd: Optional[float] = Field(None, ge=0, le=1e7, description="每月定期定額")
    label: str = ""

    def summary(self) -> str:
        if self.kind == "goal":
            return f"{self.months} 個月後要用 {self.amount_twd:,.0f} 元"
        if self.kind == "profile":
            return f"改用「{self.profile}」重新配置"
        if self.kind == "stress":
            return f"壓力測試：股市 {self.equity_shock:+.0%}"
        if self.kind == "contribution":
            return f"每月定期定額 {self.monthly_twd:,.0f} 元"
        return "無法辨識的情境"


EXAMPLES = [
    "我明年要買車，頭期款 50 萬",
    "如果股市崩跌 30% 會怎樣？",
    "我想改成積極型",
    "每月定期定額投入 1 萬元",
]

_SYSTEM = """你是銀行理財 App 的參數抽取器。把使用者的情境轉成 JSON，只輸出 JSON，不要其他文字。
欄位：kind（goal=未來一次性大額支出 / profile=想改變風險屬性 / stress=市場下跌情境 / contribution=每月定期投入 / unknown），
amount_twd（新台幣元，數字）、months（距今幾個月，整數；「明年」=12）、profile（保守型/穩健型/積極型）、
equity_shock（股市報酬率，例如下跌 30% 為 -0.3）、monthly_twd（每月金額，元）。不適用的欄位填 null。"""


def _amount(text: str) -> Optional[float]:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(萬|千|元|k|K)?", text.replace(",", ""))
    if not m:
        return None
    v = float(m.group(1))
    unit = m.group(2) or ""
    return v * {"萬": 1e4, "千": 1e3, "k": 1e3, "K": 1e3}.get(unit, 1)


_ZH_NUM = {"一": 1, "兩": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "半": 0.5}


def _months(text: str) -> Optional[int]:
    m = re.search(r"([一兩二三四五六七八九十半])\s*(年|個月)", text)
    if m:
        n = _ZH_NUM[m.group(1)]
        return int(n * 12) if m.group(2) == "年" else int(n)
    if "明年" in text:
        return 12
    if "後年" in text:
        return 24
    m = re.search(r"(\d+)\s*年", text)
    if m:
        return int(m.group(1)) * 12
    m = re.search(r"(\d+)\s*個?月(?!投)", text)
    if m and "每月" not in text:
        return int(m.group(1))
    return None


def parse_rules(text: str) -> WhatIf:
    t = text.strip()
    for p in ("保守型", "穩健型", "積極型"):
        if p[:2] in t and any(k in t for k in ("改", "換", "變", "調", "想", "用")):
            return WhatIf(kind="profile", profile=p, label=t)
    if any(k in t for k in ("跌", "崩", "股災", "熊市", "空頭")):
        m = re.search(r"(\d+(?:\.\d+)?)\s*%", t)
        shock = -float(m.group(1)) / 100 if m else -0.3
        return WhatIf(kind="stress", equity_shock=shock, label=t)
    if any(k in t for k in ("每月", "每個月", "定期定額", "定額")):
        return WhatIf(kind="contribution", monthly_twd=_amount(t), label=t)
    if any(k in t for k in ("買", "換", "車", "房", "頭期", "學費", "婚", "旅", "支出", "要用", "裝潢", "出國", "留學", "小孩")):
        amt = _amount(re.sub(r"\d+\s*(年|個?月)", "", t))
        if amt is None:  # 沒有金額 → 交給模型或請使用者補充
            return WhatIf(kind="unknown", label=t)
        return WhatIf(kind="goal", amount_twd=amt, months=_months(t) or 12, label=t)
    return WhatIf(kind="unknown", label=t)


def parse(text: str, use_llm: bool = True, target: str = "cloud") -> tuple[WhatIf, dict]:
    """地端優先：先用規則式解析；看不懂才把「遮罩後」的句子送模型抽參數，結果再經 pydantic 驗證。"""
    trace: dict = {"input_len": len(text)}
    blocked = block_secrets(text)
    if blocked:  # 密碼／OTP／金鑰：不替換、不解析、不送出
        trace.update({"blocked": blocked, "parser": "blocked"})
        return WhatIf(kind="unknown", label="（已在本機擋下）"), trace
    text, hits = gateway.redact_text(text)  # 地端先遮罩個資，規則式與模型都只看遮罩後的句子
    if hits:
        trace["local_redactions"] = hits
    w = parse_rules(text)
    if w.kind != "unknown" or not (use_llm and llm.available(target)):
        trace["parser"] = "rules"
        return w, trace
    safe = text
    trace.update({"sent": safe, "redactions": hits, "target": target})
    try:
        raw = gateway.call("parse", _SYSTEM, safe, target=target, redactions=hits, max_tokens=200, temperature=0)
        trace["llm_raw"] = raw
        w = WhatIf(**{k: v for k, v in llm.extract_json(raw).items() if k in WhatIf.model_fields}, label=text)
        if w.kind == "goal" and (w.amount_twd is None or w.months is None):
            raise ValueError("goal 缺少金額或月數")
        trace["parser"] = "llm"
        return w, trace
    except (Exception, ValidationError) as e:  # noqa: BLE001
        trace["llm_error"] = f"{type(e).__name__}: {e}"[:300]
        trace["parser"] = "rules"
        return parse_rules(text), trace
