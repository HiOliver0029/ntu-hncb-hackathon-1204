# alloc-copilot：跨帳戶資產配置 Copilot

> **v0.2 新增：資產健檢 Demo 與金融隱私層。** 身分和金額留在本地，雲端模型只看得到比例與泛化後的輪廓，回覆在本地驗證並還原。
> 執行方式、Demo 情境、實驗結果見 [DEMO.md](DEMO.md)。快速開始：`pip install -r requirements.txt && python -m app.server`

以下是 v0.1 計算核心的說明。

這是題目 A 的**確定性計算核心**和驗證工具，還不包含 LLM agent 和 UI。
設計原則：LLM 不碰任何數字，只負責選 profile、提出 what-if 參數和解釋結果。

## 快速開始

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests                  # 50 個測試（核心 28 + 隱私層 22）
python validate.py                         # synthetic 資料 → reports/validation.md（約 25 秒）
python validate.py --source yfinance --out reports/validation_real.md   # 真實 ETF 資料（需要網路）
```

## 模組

| 檔案 | 內容 |
|------|------|
| `tools/market.py` | 資產池（8 檔台灣掛牌 ETF 加上現金）、yfinance / synthetic 價格、報酬率 |
| `tools/risk.py` | 組合波動、風險貢獻、歷史 VaR/CVaR、最大回撤 |
| `tools/optimizer.py` | 相關係數 Ledoit-Wolf 共變異數、BL 均衡報酬、風險屬性 → 限制條件、可行性檢查與自動放寬、MV / MinVar / 風險平價、再平衡（交易成本、最小交易門檻） |
| `tools/data_source.py` | Mock 帳戶彙整、緊急預備金、集中度與曝險旗標（之後換成主辦方 API） |
| `data/mock_accounts.json` | 3 個虛構 persona：小明（集中持有台積電）、王阿姨（以定存加儲蓄險為主）、陳同學（預備金不足） |
| `validate.py` | 端到端 persona、walk-forward、多路徑平均、bootstrap 穩定性 |

## 驗證發現的問題與修正（v0 → v0.1）

| # | 現象 | 根因 | 修正 |
|---|------|------|------|
| 1 | 所有 profile 的股票權重都是 0 | μ 往截面平均收縮後，各風險資產的 μ 幾乎相同，optimizer 只挑低波動資產 | 改用 Black-Litterman 均衡報酬 π = rf + δΣw_ref 當 prior |
| 2 | MinVar 的實現波動只有預估的 0.32 倍 | 對共變異數做 Ledoit-Wolf 時，收縮目標是 scaled identity，把現金近零的變異數拉高 | 改成對相關係數矩陣做收縮，再乘回樣本波動；零波動欄位不進 LW |
| 3 | 穩定性測試的結論顛倒 | 噪聲加在收縮後的 μ 上，測試設計本身錯誤 | 改用 block bootstrap 重抽報酬 |
| 4 | 即使只混入 10% 樣本均值，仍出現角解，bootstrap 換手約 25% | 3 年樣本的均值 SE 約 ±11%，基本上是噪聲 | 預設 `mu_shrink=1.0`（純均衡報酬）；之後要 tilt 改用明確的 BL views |
| 5 | λ=5 時有一半資產放現金 | λ 沒有對齊 δ=2.5 | λ 重新校準：保守型 4.5、穩健型 3.0、積極型 2.0 |

## 目前結論（synthetic，20 條路徑平均）

- **風險模型校準良好**：所有策略的實現 / 預估波動都在 1.00–1.02 之間。
- **不同風險屬性確實拉開了風險層級**：年化波動依序約為 5.4% / 8.2% / 11.7%，最大回撤約為 -10% / -17% / -24%。
- **穩定性**：純均衡報酬的 MV 在 bootstrap 下的換手約 0.1%，混入樣本均值時約 25–28%。
- **沒有 alpha**：Sharpe 和等權重組合差不多，這符合預期，因為均衡 prior 本來就不含觀點。這套系統的價值在**風險控管、適合度和可解釋性**，不在打敗市場。demo 時不要宣稱超額報酬。

## 已知限制 / 下一步

- [ ] 用 `--source yfinance` 跑真實 ETF 資料（部分 ETF 的上市日較晚，要處理資料起始日）
- [ ] 參考組合 `REFERENCE_WEIGHTS` 目前是手動設定，可以改用市值權重
- [ ] BL views 介面（例如「我看好台股」→ 一個帶信心度的 view），讓 what-if 有正式的數學入口
- [ ] 單一個股目前用 0050 當 proxy，會低估個股風險；可以加入個股或特殊風險項
- [ ] LangGraph agents（Profiler / Explainer / Compliance）和 Streamlit UI
- [ ] 求解器目前用 scipy；如果環境可以裝 cvxpy，可以換成 QP solver，求解會更穩定

## v0.2 新增的模組

| 檔案 | 內容 |
|------|------|
| `privacy/vtr.py` | 可逆假名化（Veil-then-Reveal 的結構）：HKDF、格式保留加密、金鑰雜湊替身、vault、還原 |
| `privacy/gate.py` | 釋出閘門（DR-SL 的結構）：k 值、效用探測、詞典序迴圈、PASS／INFEASIBLE、Wilson 上界 |
| `privacy/veil.py` | 比例取整、年齡層等共用工具，以及送出前的硬性檢查 |
| `privacy/verify.py` | 雲端回覆的輸出驗證：百分比、金額、禁用字眼、代碼 |
| `privacy/population.py` | 合成客戶母體（k 值檢查與實驗用，全部虛構） |
| `llm/client.py` | Amazon Bedrock Converse API 呼叫，含每秒 1 次以下的限速；沒有憑證時退回離線模擬 |
| `app/pipeline.py` | 完整流程：本地計算 → 隱私層 → 雲端 → 驗證還原 |
| `app/server.py`、`app/index.html` | 本機網頁介面（只用標準函式庫） |
| `experiments/reid_attack.py` | 重識別實驗 → `reports/reid.md` |
| `experiments/llm_attacker.py` | 讓雲端模型扮演攻擊者的複測（需要 Bedrock） |
| `scripts/check_bedrock.py` | 找出帳號實際可呼叫的 Bedrock 模型 |
