"""本機網頁伺服器（只用 Python 標準函式庫）。

用法：python -m app.server        然後開 http://localhost:8000
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import pipeline  # noqa: E402
from llm import client as llm  # noqa: E402

INDEX = Path(__file__).resolve().parent / "index.html"   # 解說模式（一頁一個重點）
APP = Path(__file__).resolve().parent / "app.html"       # 操作模式（手機畫面＋幕後）
REID = ROOT / "reports" / "reid.json"


def reid() -> dict:
    if not REID.exists():
        from experiments.reid_attack import run
        return run()
    return json.loads(REID.read_text(encoding="utf-8"))


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False, default=float).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        try:
            if self.path in ("/", "/app"):
                self._send(200, APP.read_bytes(), "text/html; charset=utf-8")
            elif self.path in ("/story", "/index.html"):
                self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/personas":
                src = pipeline._source()
                self._json({"personas": [{"id": pid, **{k: src.data[pid][k] for k in
                                                         ("name", "age", "occupation", "default_profile")}}
                                         for pid in src.list_personas()],
                            "profiles": list(pipeline.PROFILES), "modes": pipeline.MODES,
                            "llm": llm.status()})
            elif self.path == "/api/reid":
                self._json(reid())
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
            if self.path == "/api/analyze":
                self._json(pipeline.analyze(
                    body["persona"], body.get("mode", "layer"), body.get("profile") or None,
                    body.get("llm", "auto"), bool(body.get("hallucinate"))))
            elif self.path == "/api/ask":
                self._json(pipeline.ask(body["persona"], body.get("question", ""), body.get("profile") or None,
                                        body.get("llm", "auto")))
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def log_message(self, fmt: str, *args) -> None:
        if "/api/" in (args[0] if args else ""):
            sys.stderr.write("  " + fmt % args + "\n")


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    st = llm.status()
    print("資產健檢 Demo")
    print("  雲端模型：" + (f"Bedrock {st['model']}（{st['region']}）" if st["bedrock"]
                          else f"離線模擬（{st['reason']}）"))
    print("  正在準備市場資料與合成母體…")
    pipeline.population()
    pipeline._market()
    reid()
    print(f"  完成。請開啟 http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
