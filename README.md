# AlloCopilot：跨帳戶資產配置 Copilot

> NTU × 華南金融科技黑客松 2026｜Track 3：Open Finance × AI

把分散在多家銀行、券商、保單的資產彙整起來，依風險屬性給出可解釋、可追溯、通過合規檢查的配置建議，
並能用一句話做 What-if（買車、股災、改風險屬性、定期定額）。

**核心設計：LLM 只負責「理解」與「解釋」，所有數字由確定性模組計算。**
LLM 產生的說明會經過合規檢查（禁用語、數字是否與計算結果一致、是否推薦池外個股），沒通過就退回重寫，再不行改用模板。

## 主打：配置健檢小視窗（給小額／年輕用戶）

```bash
python api.py      # 只用標準函式庫起伺服器 → http://localhost:8000
```

登入銀行 App 後彈出健檢：**分數 + 5 個紅黃綠燈 + 今天可以做的 3 件事（附「為什麼？」）+ 一句話 What-if**。
右側即時顯示資料流：哪些在地端算、什麼送上雲、送了幾個位元組、外送紀錄的 hash chain 是否完整。

### 地端 × 雲端混合架構

| 層 | 做什麼 | 為什麼放這裡 |
|---|---|---|
| ① 地端（確定性程式） | 帳戶彙整、最佳化、壓力測試、合規、健檢評分、to-do 排序 | 數字必須可重現、可稽核，不能交給模型 |
| ② 可逆假名化閘道 `copilot/shield.py`、`gateway.py` | 姓名→擬真替身（HMAC，每次健檢換 session key）、金額→`<AMT_n>`（只送比例）、持股→`<F_n>`/`<S_n>`＋特徵、年齡→區間；密碼/OTP/金鑰直接擋下；送出前字串比對原值殘留必須為 0；回覆回本機才用 vault 還原（含「林小姐」等衍生稱呼），標記被改壞就改用模板；外送寫入 hash chain | 雲端不知道你是誰、有多少錢、持有哪一檔，也無法跨次串聯；外送可稽核 |
| ③ 雲端語言模型 | 把結果寫成白話；地端規則看不懂的句子才抽參數 | 只做語言工作，輸出再過合規檢查，不過就重寫或改用模板 |

- **全地端模式**：畫面右上角切換，0 位元組外送；設定 `OLLAMA_MODEL` 可用地端模型寫說明，沒設定就用模板。
- **雲端模型（選用）**：`.env` 填 `ANTHROPIC_API_KEY` 或 `OPENAI_API_KEY`。

## 執行分析後台（Streamlit）

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # 選用：填入 LLM API key；不填也能跑
streamlit run app.py
python -m pytest -q tests     # 66 個測試
```

## 架構

```
Mock 開放金融資料 ─▶ DataAgent（彙整、預備金、集中度）
                      │
問卷 ───────────────▶ Profiler（保守 / 穩健 / 積極 → 限制條件）
                      │
一句話 What-if ─LLM─▶ 結構化參數（pydantic 驗證；失敗改用規則式）
                      │
                      ▼
               Optimizer（BL 均衡報酬 + LW 共變異數 + MV）─▶ 再平衡、壓力測試、蒙地卡羅
                      │
                      ▼
               Compliance（適合度、單一上限、預備金、換手揭露、目標資金）
                      │
                      ▼
               Explainer（LLM 只看 facts）─▶ 文字合規 ─不過─▶ 重寫 1 次 ─▶ 模板
```

| 目錄 | 內容 |
|------|------|
| `api.py`、`static/widget.html` | 健檢小視窗與資料流視覺化（標準函式庫 HTTP + 原生 JS，無外部 CDN） |
| `copilot/gateway.py`、`copilot/checkup.py` | 隱私閘道與外送紀錄；健檢評分與 to-do |
| `app.py` | Streamlit 分析後台：資產總覽、風險問卷、配置建議、What-if、決策軌跡 |
| `copilot/` | pipeline、what-if 解析、合規檢查、說明生成、LLM 呼叫層（Anthropic / OpenAI / Bedrock，純 HTTP） |
| `tools/` | 市場資料、風險指標、最佳化、mock 帳戶 |

---

# 計算核心與驗證（賽前技術驗證 v0.1）

這是題目 A 的**確定性計算核心**和驗證工具，還不包含 LLM agent 和 UI。
設計原則：LLM 不碰任何數字，只負責選 profile、提出 what-if 參數和解釋結果。

## 快速開始

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests                  # 28 個測試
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
