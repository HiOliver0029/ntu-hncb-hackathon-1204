"""輸出驗證：雲端模型的回覆在給客戶看之前，先在本地檢查。

規則：
- 百分比只能是我們送出去的那些（或它們之間的差）
- 不能自己寫金額，要提金額只能用我們給的代碼
- 不能出現保證獲利這類字眼
- 不能自己發明代碼
"""
from __future__ import annotations

import re

BANNED = ["保證獲利", "保證報酬", "保本", "穩賺", "零風險", "一定賺", "穩定獲利", "必漲", "不會虧"]
NEGATIONS = ("不", "無法", "並非", "沒有", "不能", "非")
_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*[%％]")
_MONEY = re.compile(r"(?:NT\$|＄|\$)\s*\d[\d,]*|\d[\d,]*(?:\.\d+)?\s*(?:萬|億|元)")
_TOKEN = re.compile(r"\[\[[^\[\]]+\]\]")
_PROMISE = re.compile(r"(?<![不非])保證.{0,6}(?:獲利|報酬|賺|收益)")


def _banned_hits(text: str) -> list[str]:
    hits = []
    for w in BANNED:
        start = 0
        while (i := text.find(w, start)) != -1:
            before = text[max(0, i - 2):i]
            if not before.endswith(NEGATIONS):  # 「不保證獲利」是正常的風險提醒
                hits.append(w)
                break
            start = i + len(w)
    return hits


def check_output(text: str, allowed_pcts: set[int], vault: dict[str, str]) -> list[str]:
    violations = []
    for m in _PCT.finditer(text):
        v = float(m.group(1))
        if not any(abs(v - a) < 0.51 for a in allowed_pcts):
            violations.append(f"未授權的百分比：{m.group(0)}")
    for m in _MONEY.finditer(text):
        violations.append(f"模型自己寫了金額：{m.group(0).strip()}")
    for w in _banned_hits(text):
        violations.append(f"禁用字眼：{w}")
    for m in _PROMISE.finditer(text):
        violations.append(f"承諾報酬：{m.group(0)}")
    for m in _TOKEN.finditer(text):
        if m.group(0) not in vault:
            violations.append(f"未知代碼：{m.group(0)}")
    seen, out = set(), []
    for v in violations:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out
