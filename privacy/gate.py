"""本地釋出閘門：依 DR-SL（arXiv:2609.14883）方法章節的結構實作。

對照論文：
  再識別分支  攻擊者 A3 用合成人口數出「看起來一樣的人」k；k ≤ k* = 5 算命中   → Gate.k
  效用        用一組任務問題（QA 探測）檢查泛化後還答不答得出來，門檻 τ_U = 0.7 → utility()
  詞典序迴圈  第一階段放寬到效用達標；第二階段每輪加強「洩漏貢獻最大」的屬性，
              只有效用不低於門檻才接受；輪數上限 B = 3|S| + 5                     → Gate.run
  輸出        PASS，或 INFEASIBLE 並附殘留洩漏報告、拒絕外送、交人工              → Gate.run
  統計門檻    命中率的 95% Wilson 上界 ≤ τ_L = 0.05，至少 75 次試驗               → wilson_upper()

和論文不同的地方：
  - 論文用本地語言模型抓自由文字裡的準識別資訊。這裡的資料是結構化的，
    準識別欄位由資料綱要直接宣告，沒有用語言模型。
  - 論文的攻擊者有 A0–A3 四級且含語言模型；這裡的閘門只用 A3（人口計數），
    是確定性的，所以論文要求的穩定視窗（連續 3 次一致）自動成立。
    語言模型攻擊者放在 experiments/llm_attacker.py，當作釋出後的外部複測。
  - 還原分支（由脫水結果重建原文的相似度）論文只當診斷用，這裡沒有實作。
"""
from __future__ import annotations

import math

import numpy as np

from .population import CLASSES, SECTOR
from .veil import age_band, merge_classes, months_label, round_weights

K_STAR = 5      # k ≤ 5 視為可被認出（論文的 k*）
TAU_U = 0.7     # 效用門檻（論文結果章節的嚴格版）
TAU_L = 0.05    # 命中率 Wilson 上界門檻
MIN_TRIALS = 75

# 每個屬性的泛化階梯：索引 0 最細（最寬鬆），越後面越強
ATTRS = {
    "weights": [5, 10, 20],        # 比例取到幾 %
    "classes": [4, 3],             # 資產類別數（3 = 債券與黃金合併）
    "age": [10, 20, None],         # 年齡層寬度；None = 不送
    "sector": [True, False],       # 是否送產業別
    "months": [3, 2, None],        # 預備金分幾級；None = 不送
    "single": [True, False],       # 是否送「單一個股集中」
}
ATTR_ZH = {"weights": "比例精度", "classes": "資產類別", "age": "年齡層", "sector": "產業別",
           "months": "預備金級距", "single": "單一個股註記"}
BUDGET = 3 * len(ATTRS) + 5
SECTORS = sorted(set(SECTOR.values())) + ["其他"]


def wilson_upper(hits: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 1.0
    p = hits / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + half) / (1 + z * z / n))


def describe(state: dict) -> str:
    v = {a: ATTRS[a][i] for a, i in state.items()}
    parts = [f"比例取到 {v['weights']}%", "四類資產" if v["classes"] == 4 else "債券與黃金合併",
             f"年齡層 {v['age']} 歲" if v["age"] else "不送年齡",
             "送產業別" if v["sector"] else "不送產業別",
             f"預備金分 {v['months']} 級" if v["months"] else "不送預備金",
             "送個股集中註記" if v["single"] else "不送個股集中註記"]
    return "、".join(parts)


def _months_idx(m: np.ndarray, bands) -> np.ndarray:
    if bands is None:
        return np.zeros(len(m), dtype=np.int64)
    if bands == 2:
        return (m >= 6).astype(np.int64) + 1
    return (m >= 3).astype(np.int64) + (m >= 6).astype(np.int64) + 1


class Gate:
    def __init__(self, population: list[dict]):
        self.pop = population
        self.index = {r["id"]: i for i, r in enumerate(population)}
        amt = np.array([[r["amounts"][c] for c in CLASSES] for r in population], dtype=float)
        tot = amt.sum(axis=1, keepdims=True)
        tot[tot == 0] = 1.0
        self.W = amt / tot
        self.age = np.array([r["age"] for r in population], dtype=np.int64)
        self.sector = np.array([SECTORS.index(SECTOR.get(r["occupation"], "其他")) for r in population], dtype=np.int64)
        exp = np.array([r["monthly_expense"] or 1 for r in population], dtype=float)
        self.months = amt[:, 0] / exp
        self.single = np.array([r.get("single_stock_pct", 0) > 0.2 for r in population], dtype=np.int64)
        self._codes: dict[tuple, tuple] = {}
        # 只遮直接識別資訊時，雲端仍看得到的東西：年齡、職業、各類金額、每月支出
        naive = [(r["age"], r["occupation"], tuple(r["amounts"][c] for c in CLASSES), r["monthly_expense"])
                 for r in population]
        seen: dict[tuple, int] = {}
        for t in naive:
            seen[t] = seen.get(t, 0) + 1
        self.k_naive = np.array([seen[t] for t in naive], dtype=np.int64)

    # ---------- 在某個泛化狀態下，雲端看得到的簽章
    def _rounded_units(self, step: int, n_classes: int) -> np.ndarray:
        W = self.W if n_classes == 4 else np.column_stack([self.W[:, 0], self.W[:, 1], self.W[:, 2] + self.W[:, 3]])
        units = 100 // step
        raw = W * units
        base = np.floor(raw).astype(np.int64)
        left = units - base.sum(axis=1)
        order = np.argsort(-(raw - base), axis=1, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(W.shape[1])[None, :].repeat(len(W), 0), axis=1)
        return base + (rank < left[:, None])

    def _state_counts(self, state: dict) -> tuple[np.ndarray, dict]:
        key = tuple(state[a] for a in ATTRS)
        if key not in self._codes:
            v = {a: ATTRS[a][i] for a, i in state.items()}
            code = np.zeros(len(self.pop), dtype=np.int64)
            for col in self._rounded_units(v["weights"], v["classes"]).T:
                code = code * 21 + col
            code = code * 10 + (self.age // v["age"] + 1 if v["age"] else 0)
            code = code * 10 + (self.sector + 1 if v["sector"] else 0)
            code = code * 4 + _months_idx(self.months, v["months"])
            code = code * 3 + (self.single + 1 if v["single"] else 0)
            uniq, cnt = np.unique(code, return_counts=True)
            self._codes[key] = (code, dict(zip(uniq.tolist(), cnt.tolist())))
        return self._codes[key]

    def k(self, state: dict, idx: int) -> int:
        code, counts = self._state_counts(state)
        return counts[int(code[idx])]

    # ---------- 詞典序迴圈
    def run(self, rec_id: str, truth: dict) -> dict:
        """truth：算效用要用的真實值（cur、tgt 為各類別比例；months；single）。"""
        idx = self.index[rec_id]
        state = {a: 0 for a in ATTRS}          # 從最寬鬆（最細）開始，所以第一階段的效用已經是最高
        u = utility(state, truth)
        k = self.k(state, idx)
        steps, residual, rounds = [], [], 0
        while k <= K_STAR and rounds < BUDGET:
            rounds += 1
            best = None
            for a in ATTRS:
                if a in residual or state[a] == len(ATTRS[a]) - 1:
                    continue
                trial = dict(state, **{a: state[a] + 1})
                u2 = utility(trial, truth)
                if u2 < TAU_U:               # 效用硬閘門：會讓效用掉到門檻以下的加強一律拒絕
                    residual.append(a)
                    continue
                k2 = self.k(trial, idx)
                if best is None or (k2, u2) > (best[0], best[1]):
                    best = (k2, u2, a, trial)
            if best is None:
                break
            steps.append({"attr": ATTR_ZH[best[2]], "k_before": k, "k_after": best[0], "utility": round(best[1], 2)})
            k, u, state = best[0], best[1], best[3]
        return {"state": state, "values": {a: ATTRS[a][i] for a, i in state.items()}, "k": k, "utility": u,
                "status": "PASS" if k > K_STAR else "INFEASIBLE", "steps": steps,
                "residual": [ATTR_ZH[a] for a in residual], "rounds": rounds, "budget": BUDGET,
                "desc": describe(state), "k_naive": int(self.k_naive[idx])}


# ---------- 效用：泛化之後，任務需要的問題還答不答得出來

def _direction(d: float, tol: float) -> int:
    return 0 if abs(d) < tol else (1 if d > 0 else -1)


def utility(state: dict, truth: dict) -> float:
    v = {a: ATTRS[a][i] for a, i in state.items()}
    cur_t, tgt_t = truth["cur"], truth.get("tgt")
    cur_g = round_weights(merge_classes(cur_t, v["classes"]), v["weights"])
    probes = [
        (cur_t["cash"] >= 0.6) == (cur_g["cash"] >= 60),         # 現金是否過高
        (cur_t["equity"] >= 0.8) == (cur_g["equity"] >= 80),     # 股票是否過高
        v["months"] is not None,                                 # 預備金是否低於 6 個月
        v["months"] == 3,                                        # 預備金是否低於 3 個月
        v["single"] or not truth["single"],                      # 有沒有單一個股集中
        v["age"] == 10,                                          # 人生階段（十歲一級）
    ]
    if tgt_t is not None:                                        # 每一類該往哪個方向調
        tgt_g = round_weights(merge_classes(tgt_t, v["classes"]), v["weights"])
        true_dir = {c: _direction(tgt_t[c] - cur_t[c], 0.025) for c in CLASSES}
        for c in ("cash", "equity"):
            probes.append(_direction(tgt_g[c] - cur_g[c], 1) == true_dir[c])
        if v["classes"] == 4:
            for c in ("bond", "gold"):
                probes.append(_direction(tgt_g[c] - cur_g[c], 1) == true_dir[c])
        else:
            merged = _direction(tgt_g["other"] - cur_g["other"], 1)
            for c in ("bond", "gold"):
                probes.append(true_dir[c] in (merged, 0))
    return sum(bool(p) for p in probes) / len(probes)


def generalized_view(values: dict, rec: dict, cur: dict, tgt: dict) -> dict:
    """依閘門決定的泛化程度，組出雲端可以看到的欄位。"""
    order = ["cash", "equity", "bond", "gold"] if values["classes"] == 4 else ["cash", "equity", "other"]
    return {
        "order": order,
        "cur": round_weights(merge_classes(cur, values["classes"]), values["weights"]),
        "tgt": round_weights(merge_classes(tgt, values["classes"]), values["weights"]),
        "age": age_band(rec["age"], values["age"]) if values["age"] else None,
        "sector": SECTOR.get(rec["occupation"], "其他") if values["sector"] else None,
        "months": months_label(rec["amounts"]["cash"], rec["monthly_expense"], values["months"]),
        "single": (rec.get("single_stock_pct", 0) > 0.2) if values["single"] else None,
    }
