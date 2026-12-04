"""金融可逆假名化（Veil → Cloud → Reveal），也就是「三明治模式」。

1. 偵測：姓名、金額、持股名稱、個股代號、帳戶機構都視為敏感；密碼／OTP／金鑰類輸入直接擋下。
2. 替換（Veil）：
   - 姓名 → 擬真替身（HMAC(session_key) 從中文姓名池挑），每次健檢換一把 session key，雲端無法跨次串聯。
   - 金額 → <AMT_n>：雲端只看到比例（*_pct），精確金額留在本機 vault。
   - 基金／個股 → <F_n> / <S_n> ＋ 特徵描述（例如「台股大盤 ETF」），持股組合不再是指紋。
   - 年齡 → 10 歲區間（準識別資訊泛化，不需還原）。
3. 硬性檢查：送出前用字串比對確認原始姓名、金額、持股名稱一個都不剩，否則禁止上雲。
4. 還原（Reveal）：雲端回覆回到本機，用 vault 換回原值（含「林小姐」這類衍生稱呼）；殘留未知標記就標示並改用模板。
vault 與 session key 只存在記憶體，不寫檔、不外送。
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from dataclasses import dataclass, field

SURNAMES = "陳林黃張李王吳劉蔡楊許鄭謝郭洪曾邱廖賴周"
GIVEN = ["怡君", "志豪", "雅婷", "俊宏", "佩珊", "建宏", "淑芬", "家豪", "宜蓁", "冠廷", "思妤", "承翰", "詩涵", "宗翰", "欣怡", "柏宇"]

FEATURES = {
    "0050.TW": "台股大盤 ETF", "00878.TW": "台股高股息 ETF", "00646.TW": "美股大盤 ETF",
    "00662.TW": "美股科技 ETF", "00679B.TWO": "美國長天期公債 ETF", "00720B.TWO": "投資級公司債 ETF",
    "00635U.TW": "黃金 ETF", "CASH": "台幣定存",
}
MONEY_KEYS = {"investable_twd", "cost_twd", "amount", "reserved", "monthly_twd", "p50_10y_twd", "p5_10y_twd"}
TOKEN_RE = re.compile(r"<(AMT|F|S)_\d+>")

SECRET_PATTERNS = [
    ("API 金鑰", re.compile(r"\b(sk|pk|AKIA|ghp)[-_A-Za-z0-9]{12,}")),
    ("密碼", re.compile(r"(密碼|password|passwd|pwd)\s*[:：是為=]?\s*\S+", re.I)),
    ("驗證碼", re.compile(r"(OTP|驗證碼|動態密碼)\s*[:：是為=]?\s*\d{4,8}", re.I)),
    ("助記詞", re.compile(r"(助記詞|seed phrase|私鑰|private key)", re.I)),
]


def block_secrets(text: str) -> list[str]:
    """密碼、OTP、API key、助記詞：不替換、不送出，直接擋下。"""
    return [label for label, pat in SECRET_PATTERNS if pat.search(text or "")]


@dataclass
class Veil:
    key: bytes = field(default_factory=lambda: os.urandom(32))
    vault: dict = field(default_factory=dict)       # token / 替身 → 原值（只在本機）
    features: dict = field(default_factory=dict)    # token → 特徵描述（會送出）
    secrets: list = field(default_factory=list)     # 不得出現在外送內容的原值
    _n: dict = field(default_factory=dict)

    @property
    def sid(self) -> str:
        return hashlib.sha256(self.key).hexdigest()[:8]

    def _tok(self, kind: str, real: str) -> str:
        for t, v in self.vault.items():
            if v == real and t.startswith(f"<{kind}_"):
                return t
        self._n[kind] = self._n.get(kind, 0) + 1
        t = f"<{kind}_{self._n[kind]}>"
        self.vault[t] = real
        return t

    def surrogate(self, real: str) -> str:
        d = hmac.new(self.key, real.encode(), hashlib.sha256).digest()
        s = SURNAMES[d[0] % len(SURNAMES)] + GIVEN[d[1] % len(GIVEN)]
        self.vault[s] = real
        self.vault[s[0] + "先生"] = real   # 衍生稱呼也登記，避免雲端改寫後還原失敗
        self.vault[s[0] + "小姐"] = real
        return s

    def money(self, v) -> str:
        self.secrets += [f"{float(v):,.0f}", f"{float(v):.0f}"]
        return self._tok("AMT", f"{float(v):,.0f} 元")

    def holding(self, name: str, ticker: str | None = None, single: bool = False) -> str:
        t = self._tok("S" if single else "F", name)
        self.features[t] = "單一個股" if single else FEATURES.get(ticker or "", "基金")
        if single:
            self.secrets += [name] + name.split()
        return t

    # ---------- veil ----------
    def facts(self, facts: dict, snap=None) -> dict:
        f = json.loads(json.dumps(facts, ensure_ascii=False))
        real_name = f["persona"]
        f["persona"] = self.surrogate(real_name)
        self.secrets.append(real_name)
        if snap is not None:
            p = snap.persona
            f["age_band"] = f"{p['age'] // 10 * 10}–{p['age'] // 10 * 10 + 9} 歲"
            for a in p["accounts"]:
                self.secrets.append(a["institution"])
            for h in snap.holdings.itertuples():
                if getattr(h, "single_stock", False):
                    self.holding(str(h.id), single=True)
                if h.value >= 1000:
                    self.secrets += [f"{h.value:,.0f}", f"{h.value:.0f}"]

        def walk(x, key=""):
            if isinstance(x, dict):
                return {k: (self.money(v) if k in MONEY_KEYS and isinstance(v, (int, float)) and v else walk(v, k))
                        for k, v in x.items()}
            if isinstance(x, list):
                return [walk(v, key) for v in x]
            return x
        f = walk(f)
        for c in f.get("changes", []):
            c["name"] = self.holding(c["name"], c.get("ticker"))
            c["feature"] = self.features[c["name"]]
            c.pop("ticker", None)
        flags = []
        for s in f.get("flags", []):
            for t, real in self.vault.items():
                if t.startswith("<S_") and real in s:
                    s = s.replace(real, t)
            flags.append(s)
        f["flags"] = flags
        if self.features:
            f["token_features"] = dict(self.features)
        self.secrets = sorted({s for s in self.secrets if s and len(s) >= 2})
        return f

    # ---------- checks ----------
    def hard_check(self, payload: str) -> list[str]:
        """外送內容不得含任何原值（字串比對，不靠模型）。"""
        return [s for s in self.secrets if s in payload]

    # ---------- reveal ----------
    def reveal(self, text: str) -> tuple[str, list[str]]:
        out = text
        for t in sorted(self.vault, key=len, reverse=True):
            out = out.replace(t, self.vault[t])
        return out, TOKEN_RE.findall(out)

    def public_vault(self) -> list[dict]:
        """給畫面顯示用：只列 token 與替身（實際只在本機記憶體）。"""
        return [{"token": t, "real": v, "feature": self.features.get(t, "")}
                for t, v in self.vault.items() if not t.endswith(("先生", "小姐"))]
