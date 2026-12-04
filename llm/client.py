"""雲端模型呼叫：Amazon Bedrock（Converse API），沒有憑證或套件時退回離線模擬。

環境變數：
  AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN   Workshop Studio 的 CLI 憑證
  AWS_REGION            預設 us-west-2（比賽只開放 us-east-1 與 us-west-2）
  BEDROCK_MODEL_ID      指定模型；沒設定時讀 .bedrock_model（由 scripts/check_bedrock.py 產生）
  MOCK_LLM=1            強制使用離線模擬
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = ROOT / ".bedrock_model"
MIN_INTERVAL = 1.2  # 比賽規範：呼叫頻率低於每秒 1 次
# 2026-12-04 在比賽帳號（us-west-2）用 Converse API 實測可用的模型；第一個當預設
VERIFIED_MODELS = ["us.anthropic.claude-haiku-4-5-20251001-v1:0", "us.anthropic.claude-haiku-5-5",
                   "us.amazon.nova-lite-v1:0", "us.amazon.nova-micro-v1:0"]

_lock = threading.Lock()
_last_call = 0.0
_client = None


def region() -> str:
    return os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-west-2"


def model_id() -> str | None:
    if os.environ.get("BEDROCK_MODEL_ID"):
        return os.environ["BEDROCK_MODEL_ID"].strip()
    if MODEL_FILE.exists() and MODEL_FILE.read_text(encoding="utf-8").strip():
        return MODEL_FILE.read_text(encoding="utf-8").strip()
    return VERIFIED_MODELS[0]


def status() -> dict:
    """給介面顯示用：現在能不能呼叫 Bedrock、為什麼不能。"""
    if os.environ.get("MOCK_LLM") == "1":
        return {"bedrock": False, "reason": "MOCK_LLM=1"}
    try:
        import boto3  # noqa: F401
    except ImportError:
        return {"bedrock": False, "reason": "沒有安裝 boto3"}
    if not (os.environ.get("AWS_ACCESS_KEY_ID") or os.environ.get("AWS_PROFILE")
            or (Path.home() / ".aws" / "credentials").exists()):
        return {"bedrock": False, "reason": "找不到 AWS 憑證"}
    return {"bedrock": True, "model": model_id(), "region": region()}


def _get_client():
    global _client
    if _client is None:
        import boto3
        _client = boto3.client("bedrock-runtime", region_name=region())
    return _client


_no_temperature: set[str] = set()   # 有些較新的模型不接受 temperature 參數（實測 claude-haiku-5-5 會回 ValidationException）


def _call(mid: str, system: str, user: str, max_tokens: int) -> dict:
    cfg = {"maxTokens": max_tokens}
    if mid not in _no_temperature:
        cfg["temperature"] = 0.2
    return _get_client().converse(
        modelId=mid,
        system=[{"text": system}],
        messages=[{"role": "user", "content": [{"text": user}]}],
        inferenceConfig=cfg,
    )


def converse(system: str, user: str, max_tokens: int = 700, model: str | None = None) -> dict:
    """呼叫 Bedrock。回傳 {text, model, tokens_in, tokens_out, seconds}。失敗時丟出例外。"""
    global _last_call
    mid = model or model_id()
    with _lock:
        wait = MIN_INTERVAL - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        t0 = time.time()
        try:
            try:
                resp = _call(mid, system, user, max_tokens)
            except Exception as e:  # noqa: BLE001
                if "temperature" not in str(e) or mid in _no_temperature:
                    raise
                _no_temperature.add(mid)
                time.sleep(MIN_INTERVAL)
                resp = _call(mid, system, user, max_tokens)
        finally:
            _last_call = time.time()
    text = "".join(part.get("text", "") for part in resp["output"]["message"]["content"])
    usage = resp.get("usage", {})
    return {"text": text.strip(), "model": mid, "tokens_in": usage.get("inputTokens"),
            "tokens_out": usage.get("outputTokens"), "seconds": round(time.time() - t0, 2)}
