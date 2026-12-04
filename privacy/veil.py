"""隱私層的共用小工具：比例取整、年齡層、預備金級距，以及送出前的硬性檢查。

硬性檢查對應 DR-SL 的「確定性硬性底線」：不靠模型，直接用字串比對，
確認所有已宣告的原始值一個都不在要送出的內容裡。
"""
from __future__ import annotations

from .population import CLASSES

CLASS_ZH = {"cash": "現金", "equity": "股票", "bond": "債券", "gold": "黃金", "other": "債券與黃金"}


def round_weights(w: dict[str, float], step: int) -> dict[str, int]:
    """把比例取到 step% 的倍數，並保證總和是 100（最大餘數法）。"""
    units = 100 // step
    raw = {k: v * units for k, v in w.items()}
    base = {k: int(v) for k, v in raw.items()}
    left = units - sum(base.values())
    for k in sorted(raw, key=lambda k: raw[k] - base[k], reverse=True)[:left]:
        base[k] += 1
    return {k: v * step for k, v in base.items()}


def weights_of(amounts: dict[str, float]) -> dict[str, float]:
    total = sum(amounts.values()) or 1.0
    return {c: amounts.get(c, 0.0) / total for c in CLASSES}


def merge_classes(w: dict[str, float], n_classes: int) -> dict[str, float]:
    if n_classes == 4:
        return {c: w[c] for c in CLASSES}
    return {"cash": w["cash"], "equity": w["equity"], "other": w["bond"] + w["gold"]}


def age_band(age: int, width: int) -> str:
    # 寫成「50 多歲」而不是「50–59 歲」，避免區間的端點剛好等於真實年齡
    lo = age // width * width
    return f"{lo} 多歲" if width == 10 else f"{lo} 多歲到 {lo + 10} 多歲"


def months_label(cash: float, monthly_expense: float, bands) -> str | None:
    if bands is None:
        return None
    m = cash / monthly_expense if monthly_expense else 99
    if bands == 2:
        return "不到 6 個月" if m < 6 else "6 個月以上"
    return "不到 3 個月" if m < 3 else ("3 到 6 個月" if m < 6 else "6 個月以上")


def forbidden_strings(persona: dict, holdings: list[dict], extra_amounts: list[float]) -> list[str]:
    """絕對不能出現在送出內容裡的原始值。"""
    out = [persona["name"], persona["occupation"], f"{persona['age']} 歲", f"{persona['age']}歲",
           persona.get("phone", ""), persona.get("national_id", "")]
    nums = [persona["monthly_expense"]] + [h["value"] for h in holdings] + list(extra_amounts)
    for h in holdings:
        out += [h["institution"], h.get("account_no", "")]
        if any(ch.isdigit() for ch in str(h["id"])):  # 股票或基金代號
            out.append(str(h["id"]))
    for n in nums:
        n = int(round(n))
        if n >= 1000:
            out += [str(n), f"{n:,}"]
    return sorted({s for s in out if s}, key=len, reverse=True)


def hard_check(text: str, forbidden: list[str]) -> list[str]:
    """回傳在內容裡找到的原始值；空清單才可以送出。"""
    return [s for s in forbidden if s in text]
