"""Explainer：只拿 facts（全部由確定性模組算出）寫說明；未通過合規就重寫一次，再不行用模板。"""
from __future__ import annotations

import json

from . import gateway, llm
from .compliance import check_text, passed

SYSTEM = """你是台灣銀行理財 App 的配置說明助理，對象是一般民眾。請用繁體中文、口語但專業，寫 150–250 字。
規則（違反會被系統退回）：
1. 只能使用 facts JSON 裡的數字，不得自行計算或捏造任何數字；百分比請照抄 *_pct 欄位（保留一位小數）。
2. 不得推薦商品池以外的個股或基金；不得使用「保證、穩賺、無風險」等字眼。
3. 先講結論（風險從多少降/升到多少），再講 2–3 個主要調整與理由，最後一句提醒 flags 中最重要的事項。
4. 不要寫免責聲明（系統會自動附上），不要用條列以外的 markdown 標題。
5. facts 裡的 <AMT_1>、<F_1>、<S_1> 是隱私標記，請一字不改照抄（不要猜原值）；稱呼客戶時照抄 persona 欄位的姓名。"""


def _m(v) -> str:
    """金額：上雲版是 <AMT_n> 標記（回本機再還原），地端版是數字。"""
    return v if isinstance(v, str) else f"{v:,.0f} 元"


def template(f: dict) -> str:
    lines = [f"{f['persona']}您好，依您的「{f['profile']}」屬性，建議把可投資資產的預期年化波動從 {f['vol_now_pct']:.1f}% "
             f"調整到 {f['vol_new_pct']:.1f}%，預期年化報酬約 {f['ret_new_pct']:.1f}%（目前約 {f['ret_now_pct']:.1f}%）。"]
    if f["changes"]:
        ch = "；".join(f"{c['name']} {c['from_pct']:.1f}% → {c['to_pct']:.1f}%" for c in f["changes"][:3])
        lines.append(f"主要調整：{ch}。")
    eq_now, eq_new = f["class_now_pct"]["股票"], f["class_new_pct"]["股票"]
    if eq_new < eq_now - 1:
        lines.append(f"股票比重由 {eq_now:.1f}% 降到 {eq_new:.1f}%，並分散到債券與黃金，降低單一市場的波動。")
    elif eq_new > eq_now + 1:
        lines.append(f"股票比重由 {eq_now:.1f}% 提高到 {eq_new:.1f}%，以符合您可承受的風險與長期目標。")
    if f.get("goal") and not f["goal"]["reserved"]:
        lines.append(f"{f['goal']['months']} 個月後的 {_m(f['goal']['amount'])}支出距今超過 3 年，"
                     f"先維持投資配置，建議在使用前 3 年逐步轉入定存。")
    elif f.get("goal"):
        lines.append(f"為了 {f['goal']['months']} 個月後的 {_m(f['goal']['amount'])}支出，"
                     f"已先預留 {_m(f['goal']['reserved'])}放在定存，不承擔市場風險。")
    if f.get("stress"):
        s = f["stress"]
        lines.append(f"若股市 {s['shock_pct']:.1f}%，目前組合約變動 {s['now_pct']:.1f}%，建議組合約變動 {s['new_pct']:.1f}%。")
    if f.get("contribution"):
        c = f["contribution"]
        lines.append(f"若每月再投入 {_m(c['monthly_twd'])}，10 年後資產的中位數估計約 {_m(c['p50_10y_twd'])}，"
                     f"悲觀情境（P5）約 {_m(c['p5_10y_twd'])}。")
    if f["flags"]:
        lines.append(f"提醒：{f['flags'][0]}。")
    return "".join(lines)


def explain(facts: dict, allowed_codes: set[str], use_llm: bool = True,
            target: str = "cloud") -> tuple[str, str, list, dict]:
    """回傳 (說明文字, 來源 llm|template, 文字合規檢查, trace)。facts 必須是 gateway.sanitize_facts 之後的版本。"""
    trace: dict = {"target": target}
    if use_llm and llm.available(target):
        user = "facts =\n" + json.dumps(facts, ensure_ascii=False, indent=1)
        for attempt in range(2):
            try:
                text = gateway.call("explain", SYSTEM, user, target=target).strip()
            except Exception as e:  # noqa: BLE001
                trace[f"llm_error_{attempt}"] = f"{type(e).__name__}: {e}"[:300]
                break
            checks = check_text(text, facts, allowed_codes)
            trace[f"attempt_{attempt}"] = {"text": text, "checks": [(c.id, c.status, c.detail) for c in checks]}
            if passed(checks):
                return text, "llm", checks, trace
            fails = "；".join(c.detail for c in checks if c.status == "fail")
            user += f"\n\n上一版被合規檢查退回：{fails}。請修正後重寫。"
    text = template(facts)
    return text, "template", check_text(text, facts, allowed_codes), trace
