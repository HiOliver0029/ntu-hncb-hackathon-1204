#!/bin/bash
# 在 Mac 上雙擊這個檔案就能啟動 Demo。也可以在終端機執行：bash run_demo.command
cd "$(dirname "$0")" || exit 1
echo "=== 資產健檢 × 金融隱私層 Demo ==="

if ! command -v python3 >/dev/null 2>&1; then
  echo "找不到 python3。請先安裝 Python 3.9 以上（https://www.python.org/downloads/），或請有 Python 的隊友執行。"
  read -r -p "按 Enter 結束" _; exit 1
fi
python3 --version

if [ ! -d .venv ]; then
  echo "第一次執行：建立虛擬環境並安裝套件（約 1 到 3 分鐘，需要網路）…"
  python3 -m venv .venv || { echo "建立虛擬環境失敗"; read -r -p "按 Enter 結束" _; exit 1; }
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -c "import numpy, pandas, scipy, sklearn, boto3" 2>/dev/null || pip install -q -r requirements.txt || {
  echo "套件安裝失敗（可能是網路或磁碟空間不足）。"; read -r -p "按 Enter 結束" _; exit 1; }

echo
echo "要接 AWS Bedrock 的話：到 Workshop Studio 左側選單「Get AWS CLI credentials」，"
echo "把那幾行 export 貼在這裡，然後多按一次 Enter。"
echo "不接 AWS 就直接按 Enter，會用離線模擬執行。"
while IFS= read -r line; do
  [ -z "$line" ] && break
  if [[ "$line" =~ ^[[:space:]]*export[[:space:]]+AWS_[A-Z_]+= ]]; then eval "$line"; fi
done
export AWS_REGION="${AWS_REGION:-${AWS_DEFAULT_REGION:-us-west-2}}"
clear   # 把剛才貼上的憑證從畫面上清掉

if [ -n "$AWS_ACCESS_KEY_ID" ]; then
  echo "已讀到 AWS 憑證，區域 $AWS_REGION。正在找可用的 Bedrock 模型…"
  python scripts/check_bedrock.py || echo "（找不到可用模型，先用離線模擬。請把上面的錯誤訊息貼給 Claude。）"
else
  echo "沒有 AWS 憑證，使用離線模擬。"
fi

echo
echo "執行測試…"
python -m pytest -q tests 2>&1 | tail -1

echo
export PORT="${PORT:-8000}"
if lsof -i ":$PORT" >/dev/null 2>&1; then
  echo "連接埠 $PORT 已被占用（可能是前一次的 Demo 還開著），改用 $((PORT + 1))。"
  export PORT=$((PORT + 1))
fi
( sleep 4; open "http://localhost:$PORT" ) &
python -m app.server
