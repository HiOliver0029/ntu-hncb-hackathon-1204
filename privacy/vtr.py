"""可逆假名化：依 Veil-then-Reveal（arXiv:2610.22800）方法章節的結構實作。

對照論文：
  偵測        每個實體記錄（值、起點、終點、類型）              → detect()
  金鑰        主金鑰留在裝置；每個 session 用 HKDF 衍生 K_s，
              再以不同標籤衍生 K_syn（結構化）與 K_sem（語意）   → Session.__init__
  結構化 PII  格式保留加密：只加密數字，標點與分組原樣保留，
              類型各有 tweak                                    → Session.fpe / unfpe
  語意 PII    HMAC(K_sem, 類別‖r‖正規化值) mod |候選池| 選替身，
              撞到就遞增 r；對照表存本地 vault，session 結束清除 → Session.surrogate / clear
  還原        結構化用解密，語意用 vault 精確比對                → Session.restore

和論文不同的地方（請勿當成合規實作）：
  - 論文用 NIST FF1（AES）。Python 標準函式庫沒有 AES，這裡保留 FF1 的 Feistel 結構，
    回合函數改用 HMAC-SHA256。可逆、保留格式，但不是經過認證的 FF1。
  - 論文的日期處理（rank-then-encipher、文件層級平移）沒有實作，因為資料裡沒有日期。
  - 候選池是自建的繁體中文虛構名稱；論文的池不含中文。
  - 另外登記了「姓氏＋稱謂」這類衍生形式，處理模型把全名改寫成「陳小姐」的情況。
"""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets

MASTER_KEY = secrets.token_bytes(32)  # 只存在本機記憶體

# 候選池：全部是虛構名稱
POOLS = {
    "PERSON": [s + g for s in "陳林黃張李吳劉蔡楊許鄭謝" for g in
               ("怡君", "志豪", "美玲", "家豪", "淑芬", "建宏", "雅婷", "俊傑")],
    "ORG:銀行": ["青禾銀行", "松濤銀行", "暮山銀行", "映川銀行", "晴嵐銀行", "朝露銀行"],
    "ORG:證券": ["青禾證券", "松濤證券", "暮山證券", "映川證券", "晴嵐證券", "朝露證券"],
    "ORG:壽險": ["青禾人壽", "松濤人壽", "暮山人壽", "映川人壽", "晴嵐人壽", "朝露人壽"],
}
TITLES = ("先生", "小姐", "女士", "太太")

# 結構化 PII 的格式（台灣）
PATTERNS = {
    "TWID": re.compile(r"(?<![A-Za-z0-9])[A-Z]\d{9}(?!\d)"),
    "PHONE": re.compile(r"(?<!\d)09\d{2}-?\d{3}-?\d{3}(?!\d)"),
    "ACCT": re.compile(r"(?<!\d)\d{3}-\d{3}-\d{7}(?!\d)"),
}
KEEP_PREFIX = {"TWID": 0, "PHONE": 2, "ACCT": 0}  # 手機保留 09 開頭（對應論文保留國碼）
ROUNDS = 10


def hkdf(key: bytes, info: bytes, length: int = 32, salt: bytes = b"") -> bytes:
    """RFC 5869 HKDF（HMAC-SHA256）。"""
    prk = hmac.new(salt or b"\x00" * 32, key, hashlib.sha256).digest()
    okm, block, i = b"", b"", 1
    while len(okm) < length:
        block = hmac.new(prk, block + info + bytes([i]), hashlib.sha256).digest()
        okm += block
        i += 1
    return okm[:length]


def detect(text: str) -> list[dict]:
    """找出文字中的結構化 PII。每個實體：值、起點、終點、類型。"""
    out = []
    for typ, pat in PATTERNS.items():
        for m in pat.finditer(text):
            out.append({"value": m.group(0), "start": m.start(), "end": m.end(), "type": typ})
    return sorted(out, key=lambda e: e["start"])


def _prf(key: bytes, tweak: bytes, rnd: int, data: str, m: int) -> int:
    d = hmac.new(key, tweak + bytes([rnd]) + data.encode(), hashlib.sha256).digest()
    return int.from_bytes(d, "big") % (10 ** m)


def _feistel(key: bytes, tweak: bytes, digits: str, decrypt: bool = False) -> str:
    n = len(digits)
    if n < 4:
        return digits
    u, v = n // 2, n - n // 2
    a, b = digits[:u], digits[u:]
    if not decrypt:
        for i in range(ROUNDS):
            m = u if i % 2 == 0 else v
            c = (int(a) + _prf(key, tweak, i, b, m)) % (10 ** m)
            a, b = b, str(c).zfill(m)
    else:
        for i in reversed(range(ROUNDS)):
            m = u if i % 2 == 0 else v
            prev_b = a
            prev_a = (int(b) - _prf(key, tweak, i, prev_b, m)) % (10 ** m)
            a, b = str(prev_a).zfill(m), prev_b
    return a + b


class Session:
    """一次對話。金鑰與對照表只在這個物件裡，clear() 之後就無法還原。"""

    def __init__(self, master: bytes | None = None, session_id: str | None = None):
        self.id = session_id or secrets.token_hex(8)
        k_s = hkdf(master or MASTER_KEY, b"session|" + self.id.encode())
        self.k_syn = hkdf(k_s, b"structured")
        self.k_sem = hkdf(k_s, b"semantic")
        self.vault: dict[str, str] = {}      # 替身 → 原值
        self.reverse: dict[tuple, str] = {}  # (類別, 正規化原值) → 替身
        self.derived: dict[str, str] = {}    # 「陳小姐」這類衍生形式 → 原值

    # ---------- 結構化 PII
    def _fpe(self, value: str, typ: str, decrypt: bool) -> str:
        keep = KEEP_PREFIX[typ]
        pos = [i for i, ch in enumerate(value) if ch.isdigit()][keep:]
        out = _feistel(self.k_syn, typ.encode(), "".join(value[i] for i in pos), decrypt)
        chars = list(value)
        for i, ch in zip(pos, out):
            chars[i] = ch
        return "".join(chars)

    def fpe(self, value: str, typ: str) -> str:
        return self._fpe(value, typ, False)

    def unfpe(self, value: str, typ: str) -> str:
        return self._fpe(value, typ, True)

    # ---------- 語意 PII
    def surrogate(self, value: str, bucket: str) -> str:
        norm = " ".join(value.split()).lower()
        if (bucket, norm) in self.reverse:
            return self.reverse[(bucket, norm)]
        pool, r = POOLS[bucket], 0
        while True:
            h = hmac.new(self.k_sem, f"{bucket}|{r}|{norm}".encode(), hashlib.sha256).digest()
            s = pool[int.from_bytes(h, "big") % len(pool)]
            if r >= 4 * len(pool):
                s = f"{s}{r}"
            if s not in self.vault and s != value:
                break
            r += 1
        self.vault[s] = value
        self.reverse[(bucket, norm)] = s
        if bucket == "PERSON":
            for t in TITLES:
                self.derived[s[0] + t] = value
        return s

    def code(self, value: str) -> str:
        """不想用擬真姓名時，給一個只在本次對話有效的代號。"""
        return "C-" + hmac.new(self.k_sem, b"code|" + value.encode(), hashlib.sha256).hexdigest()[:4].upper()

    # ---------- 套用與還原
    def veil_text(self, text: str) -> str:
        for e in reversed(detect(text)):
            text = text[:e["start"]] + self.fpe(e["value"], e["type"]) + text[e["end"]:]
        return text

    def restore(self, text: str) -> str:
        for e in reversed(detect(text)):
            text = text[:e["start"]] + self.unfpe(e["value"], e["type"]) + text[e["end"]:]
        for table in (self.vault, self.derived):
            for s in sorted(table, key=len, reverse=True):
                text = text.replace(s, table[s])
        return text

    def clear(self) -> None:
        self.vault.clear()
        self.reverse.clear()
        self.derived.clear()
        self.k_syn = self.k_sem = b""
