"""地端隱私閘道（Privacy Gateway）：決定什麼留在地端、什麼可以上雲，並留下外送紀錄。

設計原則
1. 計算一律在地端：健檢、最佳化、壓力測試、合規檢查都是確定性程式，不需要模型。
2. 上雲前先去識別化：姓名換代號、金額取整到萬元、自由文字遮罩身分證／手機／帳號／Email。
3. 雲端只做語言工作：白話解釋、看不懂的情境句子才送雲端抽參數。
4. 每次外送都寫入 hash chain 紀錄（時間、任務、位元組數、遮罩數、內容雜湊），可事後稽核。
5. 模式切換：hybrid（地端計算＋雲端語言）／local（全地端：Ollama 或模板，0 位元組外送）。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

from . import llm

LOG_PATH = Path(os.getenv("EGRESS_LOG", Path(__file__).resolve().parent.parent / "logs" / "egress.jsonl"))
_LOCK = threading.Lock()

PII_PATTERNS = [
    ("身分證", re.compile(r"\b[A-Z][12]\d{8}\b")),
    ("手機", re.compile(r"\b09\d{2}-?\d{3}-?\d{3}\b")),
    ("Email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
    ("帳號", re.compile(r"\b\d{10,16}\b")),
]


def redact_text(text: str, names: list[str] | None = None, limit: int | None = 300) -> tuple[str, list[str]]:
    hits: list[str] = []
    out = text[:limit] if limit else text  # 自由文字長度上限
    for label, pat in PII_PATTERNS:
        out, n = pat.subn(f"[{label}]", out)
        hits += [label] * n
    for nm in names or []:
        if nm and nm in out:
            out = out.replace(nm, "[姓名]")
            hits.append("姓名")
    return out, hits


def _round_money(v):
    return round(float(v), -4) if isinstance(v, (int, float)) and abs(v) >= 1e4 else v


def sanitize_facts(facts: dict) -> dict:
    """上雲版 facts：去姓名、去部位名稱中的個股代號以外資訊、金額取整到萬元。百分比不動（合規比對要用）。"""
    f = json.loads(json.dumps(facts, ensure_ascii=False))
    f["persona"] = "客戶A"
    f["flags"] = [re.sub(r"\d{4,6}[A-Z]?(\.TWO?)?\s*[^\s占]*", "[個股]", x) for x in f.get("flags", [])]
    for k in ("investable_twd", "cost_twd"):
        if k in f:
            f[k] = _round_money(f[k])
    for k in ("goal", "contribution"):
        if k in f:
            f[k] = {kk: _round_money(vv) if not kk.endswith("_pct") and kk != "months" else vv for kk, vv in f[k].items()}
    return f


def _last_hash() -> str:
    if not LOG_PATH.exists():
        return "0" * 64
    lines = LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    return json.loads(lines[-1])["hash"] if lines else "0" * 64


def record(task: str, target: str, payload: str, redactions: list[str], ok: bool) -> dict:
    with _LOCK:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "task": task, "target": target,
                 "provider": llm.describe(target), "bytes": len(payload.encode()),
                 "payload_sha256": hashlib.sha256(payload.encode()).hexdigest()[:16],
                 "redactions": len(redactions), "ok": ok, "prev": _last_hash()}
        entry["hash"] = hashlib.sha256(json.dumps(entry, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry


def verify_log() -> tuple[bool, int]:
    """重算 hash chain，任一筆被改動就回傳 False。"""
    if not LOG_PATH.exists():
        return True, 0
    prev = "0" * 64
    lines = LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    for line in lines:
        e = json.loads(line)
        h = e.pop("hash")
        if e["prev"] != prev or hashlib.sha256(json.dumps(e, sort_keys=True, ensure_ascii=False).encode()).hexdigest() != h:
            return False, len(lines)
        prev = h
    return True, len(lines)


def tail(n: int = 5) -> list[dict]:
    if not LOG_PATH.exists():
        return []
    return [json.loads(x) for x in LOG_PATH.read_text(encoding="utf-8").strip().splitlines()[-n:]]


def call(task: str, system: str, user: str, target: str = "cloud", redactions: list[str] | None = None, **kw) -> str:
    """所有模型呼叫的唯一出口。target=cloud 的內容必須已去識別化（由呼叫端保證，這裡再掃一次）。"""
    if target == "cloud":
        user, extra = redact_text(user, limit=None)  # 最後一道防線
        redactions = (redactions or []) + extra
    try:
        out = llm.chat(system, user, target=target, **kw)
        if target == "cloud":
            record(task, target, system + user, redactions or [], True)
        return out
    except Exception:
        if target == "cloud":
            record(task, target, system + user, redactions or [], False)
        raise
