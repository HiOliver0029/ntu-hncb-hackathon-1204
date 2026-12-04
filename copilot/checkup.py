"""配置健檢（給小額／年輕用戶）：5 項指標各 20 分，加上依優先順序排列的 to-do。全部是確定性規則。

優先順序（理財急救順位）：預備金 → 近期目標 → 集中度 → 風險過高/過低 → 開始定期投入
"""
from __future__ import annotations

import math

from .compliance import class_weights

LIGHT = {"green": "良好", "yellow": "留意", "red": "需調整"}


def _clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _light(v, good, ok, higher_is_better=True):
    if higher_is_better:
        return "green" if v >= good else ("yellow" if v >= ok else "red")
    return "green" if v <= good else ("yellow" if v <= ok else "red")


def checkup(plan) -> dict:
    snap, m, f = plan.snapshot, plan.metrics, plan.facts
    p = snap.persona
    comps, todos = [], []

    # 1 預備金
    months = snap.emergency_months
    comps.append({"key": "emergency", "name": "緊急預備金", "score": 20 * _clip(months / 6),
                  "light": _light(months, 6, 3), "value": f"{months:.1f} 個月生活費", "target": "≥ 6 個月"})
    if months < 6:
        need = 6 * p["monthly_expense"] - snap.tradeable_twd.get("CASH", 0.0)
        monthly = int(math.ceil(need / 6 / 1000) * 1000)
        todos.append({"priority": 1, "tag": "預備金", "title": f"每月自動轉存 {monthly:,} 元，6 個月補足預備金",
                      "detail": f"目前只夠 {months:.1f} 個月，還差約 {need:,.0f} 元。",
                      "why": "預備金讓你遇到失業、生病等突發狀況時，不必在虧損時賣掉投資。一般建議存 6 個月生活費。"})

    # 2 集中度（以實際持有部位計，不含存款與鎖定資產）
    h = snap.holdings[(~snap.holdings["locked"]) & (snap.holdings["type"] != "deposit")]
    inv_total = float(snap.investable_twd.sum()) or 1.0
    top = h.sort_values("value", ascending=False).iloc[0] if len(h) else None
    maxw = float(top["value"]) / inv_total if top is not None else 0.0
    comps.append({"key": "concentration", "name": "單一標的集中", "score": 20 * (1 - _clip((maxw - 0.3) / 0.5)),
                  "light": _light(maxw, 0.3, 0.5, higher_is_better=False),
                  "value": f"最大部位占 {maxw:.0%}" + (f"（{top['id']}）" if top is not None else ""), "target": "≤ 30%"})
    if maxw > 0.3:
        todos.append({"priority": 3, "tag": "分散", "title": f"暫停加碼 {top['id']}，新的錢改投分散型 ETF",
                      "detail": f"{top['id']} 占可投資資產 {maxw:.0%}。",
                      "why": f"單一標的占 {maxw:.0%} 時，它下跌 10%，你的資產就少 {maxw * 10:.1f}%。分散到不同市場與資產，可以降低單一事件的衝擊。"})

    # 3 風險匹配（波動太高比太低嚴重）
    r = m["vol_now"] / m["vol_new"] if m["vol_new"] else 1.0
    d = abs(math.log(r)) * (1.0 if r >= 1 else 0.5) if r > 0 else 1.0
    comps.append({"key": "risk", "name": f"風險符合「{plan.profile}」", "score": 20 * _clip(1 - d / 1.2),
                  "light": _light(d, 0.3, 0.7, higher_is_better=False),
                  "value": f"目前波動 {m['vol_now']:.1%}", "target": f"建議約 {m['vol_new']:.1%}"})
    eq_now, eq_new = f["class_now_pct"]["股票"], f["class_new_pct"]["股票"]
    if d > 0.3 and r > 1:
        todos.append({"priority": 4, "tag": "風險", "title": f"股票比重分 3 個月，從 {eq_now:.0f}% 逐步調到 {eq_new:.0f}%",
                      "detail": f"預期年化波動可從 {m['vol_now']:.1%} 降到 {m['vol_new']:.1%}。",
                      "why": f"你的風險屬性是「{plan.profile}」。波動代表一年內資產可能上下擺動的幅度，太高容易在大跌時恐慌賣出。分批調整可避免一次買在高點。"})
    elif d > 0.3 and r < 1:
        todos.append({"priority": 4, "tag": "風險", "title": f"閒置現金可分批轉入長期投資，股票比重約 {eq_new:.0f}%",
                      "detail": f"目前股票 {eq_now:.0f}%，對「{plan.profile}」來說偏保守。",
                      "why": "現金很安全，但長期報酬可能跟不上物價上漲。在可承受的範圍內放一部分在長期投資，購買力比較不會被侵蝕。"})

    # 4 資產類別分散
    cw = class_weights(plan.current_w)
    n_cls = int((cw >= 0.05).sum())
    comps.append({"key": "diversify", "name": "資產類別分散", "score": 20 * _clip(n_cls / 3),
                  "light": _light(n_cls, 3, 2), "value": f"持有 {n_cls} 類（股/債/金/現金）", "target": "≥ 3 類"})

    # 5 持續投入
    mi = p.get("monthly_invest", 0)
    comps.append({"key": "habit", "name": "持續投入", "score": 20.0 if mi > 0 else 8.0,
                  "light": "green" if mi > 0 else "yellow",
                  "value": f"每月 {mi:,.0f} 元" if mi else "尚未設定", "target": "每月固定投入"})
    if not mi:
        todos.append({"priority": 5, "tag": "習慣", "title": "設定每月定期定額 3,000 元起",
                      "detail": "預備金補足後再開始也可以。",
                      "why": "固定時間投入固定金額，可以分散進場時點，不用猜高低點。金額小也能開始，重點是養成習慣。"})

    # What-if 目標
    if plan.whatif and plan.whatif.kind == "goal" and plan.goal_reserve:
        todos.append({"priority": 2, "tag": "目標", "title": f"先把 {plan.goal_reserve:,.0f} 元放定存，留給 {plan.whatif.months} 個月後的目標",
                      "detail": plan.whatif.label or plan.whatif.summary(),
                      "why": "3 年內要用的錢不適合放在股票，萬一剛好遇到下跌，可能來不及回本。"})

    score = round(sum(c["score"] for c in comps))
    for c in comps:
        c["score"] = round(float(c["score"]), 1)
        c["light_text"] = LIGHT[c["light"]]
    todos.sort(key=lambda t: t["priority"])
    label = "健康" if score >= 80 else ("尚可" if score >= 60 else "需要調整")
    return {"score": score, "label": label, "components": comps, "todos": todos[:3], "more_todos": len(todos) - 3}
