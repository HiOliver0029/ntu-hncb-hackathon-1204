"""風險屬性問卷（確定性計分）。分數 → 保守型 / 穩健型 / 積極型。"""
from __future__ import annotations

QUESTIONS = [
    ("這筆錢預計多久之後才會用到？", ["1 年內", "1–3 年", "3–7 年", "7 年以上"]),
    ("投資組合一年內跌 20%，你會怎麼做？", ["全部賣掉", "賣掉一部分", "不動", "加碼"]),
    ("你的收入穩定度？", ["不穩定", "普通", "穩定", "非常穩定且有餘裕"]),
    ("你能接受的最大年度虧損？", ["5% 以內", "10% 以內", "20% 以內", "30% 以上"]),
    ("你的投資經驗？", ["沒有", "只有存款或保單", "基金或 ETF", "股票或衍生性商品"]),
]


def score(answers: list[int]) -> int:
    """answers: 每題選項 index（0–3），總分 0–15。"""
    return int(sum(answers))


def to_profile(total: int) -> str:
    if total <= 5:
        return "保守型"
    if total <= 10:
        return "穩健型"
    return "積極型"
