"""AlloCopilot 健檢小視窗的後端（只用 Python 標準函式庫）。

執行：python api.py   →  打開 http://localhost:8000
環境變數：ANTHROPIC_API_KEY / OPENAI_API_KEY（雲端語言模型，選用）、OLLAMA_MODEL（地端模型，選用）
"""
from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
_env = ROOT / ".env"
if _env.exists():
    for _line in _env.read_text(encoding="utf-8").splitlines():
        if "=" in _line and not _line.lstrip().startswith("#"):
            _k, _v = _line.split("=", 1)
            if _v.strip():
                os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

from copilot import gateway, llm  # noqa: E402
from copilot.checkup import checkup  # noqa: E402
from copilot.compliance import DISCLAIMER  # noqa: E402
from copilot.explainer import SYSTEM as EXPLAIN_SYSTEM  # noqa: E402
from copilot.pipeline import run  # noqa: E402
from copilot.whatif import EXAMPLES, parse  # noqa: E402
from tools.data_source import MockSource  # noqa: E402

SRC = MockSource()
LOCAL_STEPS = ["彙整帳戶", "風險屬性", "情境解析", "最佳化", "壓力測試", "合規檢查", "健檢評分", "可逆假名化", "硬性檢查", "本機還原"]


def build(pid: str, q: str, mode: str) -> dict:
    target = "cloud" if mode == "hybrid" else "local"
    w, wtrace = parse(q, target=target) if q else (None, {})
    if w is not None and w.kind == "unknown":
        w = None
    plan = run(pid, whatif=w, whatif_trace=wtrace, mode=mode)
    ck = checkup(plan)
    p = plan.snapshot.persona
    payload = "facts =\n" + json.dumps(plan.facts_out, ensure_ascii=False, indent=1)
    ok, n = gateway.verify_log()
    return {
        "persona": {"id": pid, "name": p["name"], "age": p["age"], "occupation": p["occupation"]},
        "total_twd": float(plan.snapshot.holdings["value"].sum()),
        "profile": plan.profile, **ck,
        "explanation": {"text": plan.explanation, "source": plan.explanation_source},
        "disclaimer": DISCLAIMER,
        "compliance": [{"id": c.id, "name": c.name, "status": c.status, "detail": c.detail} for c in plan.checks],
        "whatif": None if not q else {"input": q, "understood": w.summary() if w else "看不懂這個情境",
                                      "parser": wtrace.get("parser"), "sent": wtrace.get("sent"),
                                      "blocked": wtrace.get("blocked")},
        "flow": {
            "mode": mode,
            "local_steps": LOCAL_STEPS,
            "local_ms": round(sum(s.get("ms", 0) for s in plan.trace if isinstance(s.get("ms"), (int, float))), 1),
            "cloud_provider": llm.describe("cloud"), "cloud_ready": llm.available("cloud"),
            "local_model": llm.describe("local"), "local_ready": llm.available("local"),
            "would_send": payload if mode == "hybrid" else "",
            "would_send_bytes": len((EXPLAIN_SYSTEM + payload).encode()) if mode == "hybrid" else 0,
            "local_only_fields": ["真實姓名", "帳戶機構", "精確金額", "個股名稱", "替身對照表", "session 金鑰"],
            "veil": {"session": plan.veil.sid, "vault": plan.veil.public_vault(),
                     "veiled_text": plan.veiled_text, "restored_text": plan.explanation,
                     "secrets_checked": len(plan.veil.secrets), "leaks": plan.leaks},
            "egress_tail": gateway.tail(5), "log_ok": ok, "log_n": n,
        },
    }


class H(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("content-type", ctype)
        self.send_header("cache-control", "no-store")
        self.send_header("x-content-type-options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        qs = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, (ROOT / "static" / "widget.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/personas":
                data = [{"id": k, "name": v["name"], "age": v["age"], "occupation": v["occupation"]}
                        for k, v in SRC.data.items()]
                return self._send(200, json.dumps({"personas": data, "examples": EXAMPLES}, ensure_ascii=False).encode(),
                                  "application/json; charset=utf-8")
            if u.path == "/api/checkup":
                pid = qs.get("pid", "student_chen")
                if pid not in SRC.data:
                    return self._send(400, b'{"error":"unknown persona"}', "application/json")
                mode = qs.get("mode", "hybrid") if qs.get("mode") in ("hybrid", "local") else "hybrid"
                out = build(pid, qs.get("q", "").strip()[:200], mode)
                return self._send(200, json.dumps(out, ensure_ascii=False, default=float).encode(),
                                  "application/json; charset=utf-8")
            return self._send(404, b"not found", "text/plain")
        except Exception as e:  # noqa: BLE001
            return self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}, ensure_ascii=False).encode(),
                              "application/json; charset=utf-8")

    def log_message(self, fmt, *args):
        sys.stderr.write("[api] " + (fmt % args) + "\n")


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    print(f"AlloCopilot → http://localhost:{port}   cloud: {llm.describe('cloud')}   local: {llm.describe('local')}")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
