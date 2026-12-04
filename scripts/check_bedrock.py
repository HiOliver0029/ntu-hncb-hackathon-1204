"""找出這個 AWS 帳號實際能呼叫的 Bedrock 模型，並把第一個可用的存成預設。

用法（先在同一個終端機貼上 Workshop Studio 給的 AWS 憑證）：
    python scripts/check_bedrock.py            # 自動尋找
    python scripts/check_bedrock.py <modelId>  # 只測指定的模型

比賽規範是每秒少於 1 次請求，所以每次測試之間會停 1.2 秒。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm import client  # noqa: E402

# 偏好順序：先找便宜、夠用的；名稱只做關鍵字比對，不寫死版本
PREFER = ["haiku", "nova-lite", "nova-micro", "sonnet", "nova-pro", "llama", "mistral"]
# 列不出清單時的備用猜測（可能已過時，失敗是正常的）
FALLBACK = ["us.amazon.nova-lite-v1:0", "amazon.nova-lite-v1:0", "us.amazon.nova-micro-v1:0",
            "amazon.nova-micro-v1:0", "us.anthropic.claude-haiku-4-5-20251001-v1:0"]
MAX_TRIES = 12


def candidates() -> list[str]:
    import boto3
    br = boto3.client("bedrock", region_name=client.region())
    ids: list[str] = []
    try:
        for p in br.list_inference_profiles().get("inferenceProfileSummaries", []):
            ids.append(p["inferenceProfileId"])
    except Exception as e:  # noqa: BLE001
        print(f"（列不出 inference profiles：{type(e).__name__}）")
    try:
        for m in br.list_foundation_models(byOutputModality="TEXT").get("modelSummaries", []):
            if "ON_DEMAND" in m.get("inferenceTypesSupported", []):
                ids.append(m["modelId"])
    except Exception as e:  # noqa: BLE001
        print(f"（列不出 foundation models：{type(e).__name__}）")
    if not ids:
        print("改用備用清單。")
        return FALLBACK

    def rank(mid: str) -> int:
        low = mid.lower()
        return next((i for i, kw in enumerate(PREFER) if kw in low), len(PREFER))

    ids = sorted(dict.fromkeys(ids), key=rank)
    return [i for i in ids if rank(i) < len(PREFER)][:MAX_TRIES] or ids[:MAX_TRIES]


def main() -> int:
    st = client.status()
    if not st["bedrock"]:
        print("無法開始：", st["reason"])
        return 1
    todo = sys.argv[1:] or (client.VERIFIED_MODELS + [m for m in candidates() if m not in client.VERIFIED_MODELS])
    print(f"區域 {client.region()}，要測 {len(todo)} 個模型\n")
    ok = []
    for mid in todo:
        try:
            r = client.converse("只回答兩個字。", "請回答：收到", max_tokens=20, model=mid)
            print(f"  可用  {mid}  →  {r['text'][:20]!r}  ({r['seconds']}s)")
            ok.append(mid)
            if not sys.argv[1:]:
                break
        except Exception as e:  # noqa: BLE001
            print(f"  失敗  {mid}  →  {type(e).__name__}: {str(e)[:110]}")
        time.sleep(0.2)
    if not ok:
        print("\n沒有找到可用的模型。請到 Bedrock 主控台的 Model catalog 開一個模型的 Playground 試一次，"
              "或把看到的錯誤訊息貼給 Claude。App 仍可用離線模擬模式執行。")
        return 2
    client.MODEL_FILE.write_text(ok[0], encoding="utf-8")
    print(f"\n已將預設模型設為 {ok[0]}（存在 .bedrock_model）。現在可以執行：python -m app.server")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
