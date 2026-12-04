"""合成客戶母體。全部虛構，只用在本地的重識別風險檢查（k 值）與實驗。

用途：假設攻擊者手上有一份完整的客戶名單（例如外洩的資料），
看到雲端收到的內容後，能把範圍縮小到幾個人。符合條件的人數就是 k。
"""
from __future__ import annotations

import random

SURNAMES = list("陳林黃張李王吳劉蔡楊許鄭謝郭洪")
GIVEN = ["怡君", "志豪", "美玲", "家豪", "淑芬", "建宏", "雅婷", "俊傑", "佩珊", "冠宇",
         "詩涵", "承恩", "宜蓁", "柏翰", "欣怡", "宗翰", "雅雯", "信宏", "惠如", "彥廷"]

# 職業 → 泛化後的產業別
SECTOR = {
    "軟體工程師": "科技業", "半導體製程工程師": "科技業", "硬體工程師": "科技業", "資料分析師": "科技業",
    "公務員": "軍公教", "國小教師": "軍公教", "職業軍人": "軍公教",
    "護理師": "醫療業", "藥師": "醫療業",
    "銀行行員": "金融業", "會計師": "金融業",
    "業務專員": "服務業", "餐飲店長": "服務業", "行銷企劃": "服務業",
    "研究生": "學生", "自由接案設計師": "自由業",
}
CLASSES = ["cash", "equity", "bond", "gold"]


def generate(n: int = 500, seed: int = 20261204) -> list[dict]:
    rng = random.Random(seed)
    occs = list(SECTOR)
    out = []
    for i in range(n):
        age = rng.randint(22, 70)
        occ = "研究生" if age < 26 and rng.random() < 0.5 else rng.choice([o for o in occs if o != "研究生"])
        total = round(10 ** rng.uniform(5.0, 7.2), -3)
        # 年紀越大現金與債券越多；加上隨機性
        alpha = {"cash": 1.2 + age / 40, "equity": 2.2 - age / 60, "bond": 0.3 + age / 90, "gold": 0.15}
        g = {c: rng.gammavariate(a, 1.0) for c, a in alpha.items()}
        if rng.random() < 0.45:
            g["gold"] = 0.0
        if rng.random() < 0.35:
            g["bond"] = 0.0
        s = sum(g.values())
        amounts = {c: round(total * g[c] / s, -3) for c in CLASSES}
        expense = round(rng.uniform(15000, 90000), -3)
        single = round(rng.uniform(0.2, 0.6), 2) if rng.random() < 0.18 and amounts["equity"] > 0 else 0.0
        out.append({
            "id": f"SYN{i:04d}",
            "name": rng.choice(SURNAMES) + rng.choice(GIVEN),
            "age": age,
            "occupation": occ,
            "monthly_expense": expense,
            "amounts": amounts,
            "single_stock_pct": single,
        })
    return out
