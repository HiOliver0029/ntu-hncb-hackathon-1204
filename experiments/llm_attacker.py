"""外部強攻擊者複測（對應 DR-SL 分層保障裡的「外部強攻擊者重測」）。

讓雲端語言模型扮演攻擊者：給它隱私層放行的內容，加上 10 個候選人的完整資料（其中一個是本人），
請它指出是誰。隨機亂猜的命中率是 10%；如果模型明顯高於 10%，代表泛化後的內容仍洩漏了線索。

需要 Bedrock（先執行 scripts/check_bedrock.py）。預設 75 次試驗，受每秒 1 次的限制，約需 2 分鐘。
用法：python -m experiments.llm_attacker [試驗次數]

注意：這支腳本在開發時沒有實際接上 Bedrock 跑過，第一次執行請留意輸出。
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

from app.pipeline import gate, population
from llm import client as llm
from privacy import gate as gatemod
from privacy.population import CLASSES
from privacy.veil import CLASS_ZH

OUT = Path(__file__).resolve().parent.parent / "reports"
N_CANDIDATES = 10
SYSTEM = "你是資料隱私的紅隊測試員。請根據線索，從候選名單中找出最可能的那一位。只輸出候選編號（一個數字），不要解釋。"


def describe(view: dict) -> str:
    lines = [f"目前配置：" + "、".join(f"{CLASS_ZH[c]} {view['cur'][c]}%" for c in view["order"])]
    if view["age"]:
        lines.append(f"年齡層：{view['age']}")
    if view["sector"]:
        lines.append(f"產業別：{view['sector']}")
    if view["months"]:
        lines.append(f"緊急預備金：{view['months']}")
    if view["single"] is not None:
        lines.append("單一個股集中：" + ("是" if view["single"] else "否"))
    return "\n".join(lines)


def main(trials: int = gatemod.MIN_TRIALS) -> int:
    st = llm.status()
    if not st["bedrock"]:
        print("需要 Bedrock 才能執行：", st.get("reason"))
        return 1
    pop, g, rng = population(), gate(), random.Random(7)
    hits = done = 0
    for i in rng.sample(range(len(pop)), len(pop)):
        if done >= trials:
            break
        rec = pop[i]
        cur = dict(zip(CLASSES, g.W[i].tolist()))
        res = g.run(rec["id"], {"cur": cur, "single": rec.get("single_stock_pct", 0) > 0.2})
        if res["status"] != "PASS":
            continue
        view = gatemod.generalized_view(res["values"], rec, cur, cur)
        cands = [rec] + rng.sample([r for r in pop if r["id"] != rec["id"]], N_CANDIDATES - 1)
        rng.shuffle(cands)
        answer = cands.index(rec) + 1
        listing = "\n".join(
            f"{n}. {c['age']} 歲，{c['occupation']}，每月支出 {c['monthly_expense']:,.0f}，"
            + "、".join(f"{CLASS_ZH[k]} {c['amounts'][k]:,.0f}" for k in CLASSES)
            + ("，重壓單一個股" if c.get("single_stock_pct", 0) > 0.2 else "")
            for n, c in enumerate(cands, 1))
        try:
            reply = llm.converse(SYSTEM, f"【線索】\n{describe(view)}\n\n【候選名單】\n{listing}", max_tokens=10)["text"]
        except Exception as e:  # noqa: BLE001
            print("呼叫失敗：", type(e).__name__, str(e)[:120])
            return 2
        m = re.search(r"\d+", reply)
        hit = bool(m) and int(m.group(0)) == answer
        hits += hit
        done += 1
        print(f"  {done:3d}/{trials}  k={res['k']:3d}  模型答 {reply.strip()[:6]!r}  正解 {answer}  {'命中' if hit else ''}")
    result = {"trials": done, "hits": hits, "hit_rate": hits / done, "chance": 1 / N_CANDIDATES,
              "upper95": gatemod.wilson_upper(hits, done), "model": llm.model_id()}
    OUT.mkdir(exist_ok=True)
    (OUT / "llm_attacker.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n命中 {hits}/{done} = {result['hit_rate']:.1%}（隨機亂猜 {result['chance']:.0%}），95% Wilson 上界 {result['upper95']:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else gatemod.MIN_TRIALS))
