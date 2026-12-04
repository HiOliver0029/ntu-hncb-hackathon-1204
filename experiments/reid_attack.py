"""重識別實驗：攻擊者拿到雲端收到的內容，能不能認出是哪一個客戶？

設定
- 母體：預設 20,000 個合成客戶 + 3 個 Demo 人物（全部虛構；環境變數 POP_N 可調整）
- 攻擊者（DR-SL 的 A3 等級）：手上有完整名單（年齡、職業、各類資產金額），
  數出和雲端內容吻合的人數 k。k ≤ 5 算「命中」。這是對攻擊者最有利的假設。
- 把名單上每個人都當成目標跑一次，比較三種保護方式。

指標
- 命中率：k ≤ 5 的比例，附 95% Wilson 上界（DR-SL 的通過門檻是上界 ≤ 0.05、至少 75 次試驗）
- 平均猜中率：1/k 的平均，也就是攻擊者從吻合的人裡隨機猜一個的成功機率
- 隱私層另外回報：放行比例、平均效用、各屬性被加強的次數

用法：python -m experiments.reid_attack
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

from app.pipeline import gate, population
from privacy import gate as gatemod
from privacy.population import CLASSES

OUT = Path(__file__).resolve().parent.parent / "reports"
NAME = {"raw": "無保護", "vtr": "可逆假名化（只遮直接識別資訊）", "layer": "金融隱私層"}


def _stats(ks: list[int]) -> dict:
    n = len(ks)
    hits = sum(k <= gatemod.K_STAR for k in ks)
    return {"n": n, "hits": hits, "hit_rate": hits / n if n else 0.0,
            "hit_upper95": gatemod.wilson_upper(hits, n),
            "reid_rate": sum(1 / k for k in ks) / n if n else 0.0,
            "median_k": statistics.median(ks) if ks else 0, "min_k": min(ks) if ks else 0}


def run() -> dict:
    pop, g = population(), gate()
    released, utilities, strengthened, infeasible = [], [], Counter(), 0
    for i, rec in enumerate(pop):
        truth = {"cur": dict(zip(CLASSES, g.W[i].tolist())), "single": rec.get("single_stock_pct", 0) > 0.2}
        res = g.run(rec["id"], truth)
        if res["status"] == "PASS":
            released.append(res["k"])
            utilities.append(res["utility"])
        else:
            infeasible += 1
        strengthened.update(s["attr"] for s in res["steps"])

    layer = _stats(released)
    result = {
        "n": len(pop),
        "k_star": gatemod.K_STAR, "tau_l": gatemod.TAU_L, "tau_u": gatemod.TAU_U, "min_trials": gatemod.MIN_TRIALS,
        "modes": {"raw": _stats([1] * len(pop)), "vtr": _stats(g.k_naive.tolist()), "layer": layer},
        "layer_release_rate": len(released) / len(pop),
        "layer_infeasible": infeasible,
        "layer_mean_utility": sum(utilities) / len(utilities) if utilities else 0.0,
        "layer_strengthened": dict(strengthened.most_common()),
        "layer_pass_dr_sl": layer["hit_upper95"] <= gatemod.TAU_L and layer["n"] >= gatemod.MIN_TRIALS,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "reid.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# 重識別實驗結果\n",
          f"母體 {result['n']:,} 人，全部為合成資料。攻擊者持有完整名單，k ≤ {gatemod.K_STAR} 算命中。\n",
          "| 保護方式 | 送出筆數 | 命中率（k ≤ 5） | 95% Wilson 上界 | 平均猜中率（1/k） | k 的中位數 |",
          "|---|---|---|---|---|---|"]
    for m, s in result["modes"].items():
        md.append(f"| {NAME[m]} | {s['n']:,} | {s['hit_rate']:.1%} | {s['hit_upper95']:.2%} | "
                  f"{s['reid_rate']:.1%} | {s['median_k']:g} |")
    md += ["",
           f"- 隱私層放行 {result['layer_release_rate']:.1%}；其餘 {infeasible:,} 人怎麼泛化都達不到 k > {gatemod.K_STAR}，"
           "閘門輸出 INFEASIBLE，不送雲端，改由本地產生說明。",
           f"- 放行的案例裡命中 {layer['hits']} 次，Wilson 上界 {layer['hit_upper95']:.2%}，"
           f"{'低於' if result['layer_pass_dr_sl'] else '高於'} DR-SL 的門檻 {gatemod.TAU_L:.0%}。"
           "這是閘門定義的直接結果（k ≤ 5 就不放行），不是獨立的證據。",
           f"- 放行案例的平均效用 U = {result['layer_mean_utility']:.2f}（門檻 {gatemod.TAU_U}）。",
           f"- 各屬性被加強的次數：{result['layer_strengthened']}",
           "",
           "限制：母體是合成的，分布不代表真實客戶；結果會隨母體大小改變；"
           "真實攻擊者可能有名單以外的線索。語言模型攻擊者的複測見 experiments/llm_attacker.py。"]
    (OUT / "reid.md").write_text("\n".join(md), encoding="utf-8")
    return result


if __name__ == "__main__":
    r = run()
    for m, s in r["modes"].items():
        print(f"{m:6s} n={s['n']:6d} 命中率 {s['hit_rate']:.1%}（上界 {s['hit_upper95']:.2%}） "
              f"猜中率 {s['reid_rate']:.1%}  k 中位數 {s['median_k']:g}")
    print(f"隱私層放行 {r['layer_release_rate']:.1%}，擋下 {r['layer_infeasible']}，平均效用 {r['layer_mean_utility']:.2f}，"
          f"加強次數 {r['layer_strengthened']}")
