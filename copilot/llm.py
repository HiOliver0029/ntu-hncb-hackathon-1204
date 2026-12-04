"""LLM 呼叫層：Anthropic / OpenAI（純 HTTP，不需 SDK）/ AWS Bedrock（boto3，選用）。

沒有設定任何金鑰時 available() 回傳 False，上層一律改用確定性模板，demo 不會因 LLM 掛掉。
環境變數：
  LLM_PROVIDER = anthropic | openai | bedrock   （未設定時依有哪把 key 自動判斷）
  ANTHROPIC_API_KEY, ANTHROPIC_MODEL（預設 claude-sonnet-4-5）
  OPENAI_API_KEY,    OPENAI_MODEL（預設 gpt-4o-mini）
  BEDROCK_MODEL_ID,  AWS_REGION（用 AWS 預設憑證鏈）
  OLLAMA_MODEL, OLLAMA_URL（地端模型，選用；預設 http://localhost:11434）
"""
from __future__ import annotations

import json
import os
import urllib.request

TIMEOUT = 25


def provider(target: str = "cloud") -> str | None:
    """target="cloud"：雲端模型；target="local"：地端模型（Ollama，OLLAMA_MODEL 有設定才啟用）。"""
    if target == "local":
        return "ollama" if os.getenv("OLLAMA_MODEL") else None
    p = os.getenv("LLM_PROVIDER", "").lower().strip()
    if p:
        return p
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("BEDROCK_MODEL_ID"):
        return "bedrock"
    return None


def available(target: str = "cloud") -> bool:
    return provider(target) is not None


def describe(target: str = "cloud") -> str:
    p = provider(target)
    if p == "ollama":
        return f"Ollama（地端）· {os.getenv('OLLAMA_MODEL')}"
    if p == "anthropic":
        return f"Anthropic · {os.getenv('ANTHROPIC_MODEL', 'claude-sonnet-4-5')}"
    if p == "openai":
        return f"OpenAI · {os.getenv('OPENAI_MODEL', 'gpt-4o-mini')}"
    if p == "bedrock":
        return f"Bedrock · {os.getenv('BEDROCK_MODEL_ID')}"
    return "未設定（使用確定性模板）"


def _post(url: str, headers: dict, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.loads(r.read())


def chat(system: str, user: str, max_tokens: int = 800, temperature: float = 0.2, target: str = "cloud") -> str:
    """回傳模型文字；任何錯誤都丟例外，由呼叫端決定 fallback。"""
    p = provider(target)
    if p == "ollama":
        out = _post(
            os.getenv("OLLAMA_URL", "http://localhost:11434") + "/api/chat", {},
            {"model": os.environ["OLLAMA_MODEL"], "stream": False,
             "options": {"temperature": temperature, "num_predict": max_tokens},
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
        )
        return out["message"]["content"]
    if p == "anthropic":
        out = _post(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
            {"model": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"), "max_tokens": max_tokens,
             "temperature": temperature, "system": system, "messages": [{"role": "user", "content": user}]},
        )
        return "".join(b.get("text", "") for b in out["content"])
    if p == "openai":
        out = _post(
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/chat/completions",
            {"authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            {"model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"), "max_tokens": max_tokens, "temperature": temperature,
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
        )
        return out["choices"][0]["message"]["content"]
    if p == "bedrock":
        import boto3  # 選用依賴
        client = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))
        out = client.converse(
            modelId=os.environ["BEDROCK_MODEL_ID"], system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": temperature},
        )
        return "".join(c.get("text", "") for c in out["output"]["message"]["content"])
    raise RuntimeError("LLM 未設定")


def extract_json(text: str) -> dict:
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e < s:
        raise ValueError("回應中沒有 JSON")
    return json.loads(text[s:e + 1])
