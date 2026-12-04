"""AlloCopilot：跨帳戶資產配置 Copilot（Streamlit）。

執行：streamlit run app.py
LLM（選用）：export ANTHROPIC_API_KEY=... 或 OPENAI_API_KEY=...（沒設定也能跑，改用模板說明）
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from copilot import llm, profiler
from copilot.compliance import DISCLAIMER
from copilot.pipeline import CLASS_ZH, run
from copilot.whatif import EXAMPLES, WhatIf, parse
from tools.data_source import MockSource
from tools.market import ASSET_CLASS, NAMES, TICKERS

# 讀 .env（不另外依賴 python-dotenv）
_env = Path(__file__).with_name(".env")
if _env.exists():
    for _line in _env.read_text(encoding="utf-8").splitlines():
        if "=" in _line and not _line.lstrip().startswith("#"):
            _k, _v = _line.split("=", 1)
            if _v.strip():
                os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

st.set_page_config(page_title="AlloCopilot 跨帳戶資產配置", page_icon="📊", layout="wide")

SRC = MockSource()
PIDS = SRC.list_personas()
PRESET_ANSWERS = {"保守型": [0, 1, 2, 0, 1], "穩健型": [2, 2, 2, 1, 2], "積極型": [3, 2, 3, 3, 2]}
PCT = st.column_config.NumberColumn(format="%.1f%%")


@st.cache_resource(max_entries=64, show_spinner="計算中…")
def get_plan(pid: str, profile: str | None, whatif_json: str | None, source: str, use_llm: bool):
    w = WhatIf.model_validate_json(whatif_json) if whatif_json else None
    tr = st.session_state.get("wi_trace", {}).get(whatif_json) if whatif_json else None
    return run(pid, profile=profile, whatif=w, source=source, use_llm=use_llm, whatif_trace=tr)


@st.cache_resource(max_entries=64, show_spinner="理解您的情境…")
def get_whatif(text: str, use_llm: bool):
    return parse(text, use_llm=use_llm)


def twd(v) -> str:
    return f"{v:,.0f}"


def pct_df(s: pd.Series) -> pd.Series:
    return (s * 100).round(1)


def by_name(w: pd.Series) -> pd.Series:
    return pd.Series(w.values * 100, index=[NAMES[t] for t in w.index]).round(1)


# ---------------------------------------------------------------- 側欄
ss = st.session_state
ss.setdefault("profile_override", {})
ss.setdefault("whatif", {})
ss.setdefault("wi_trace", {})

with st.sidebar:
    st.title("📊 AlloCopilot")
    st.caption("開放金融 × AI｜跨帳戶資產配置助理")
    pid = st.selectbox("示範用戶（mock 開放金融資料）", PIDS,
                       format_func=lambda k: f"{SRC.data[k]['name']}（{SRC.data[k]['age']} 歲，{SRC.data[k]['occupation']}）")
    source = st.radio("市場資料", ["synthetic", "yfinance"],
                      format_func=lambda s: {"synthetic": "合成資料（離線穩定）", "yfinance": "真實 ETF（需網路）"}[s])
    use_llm = st.toggle("LLM 解釋與情境理解", value=llm.available(), disabled=not llm.available())
    st.caption(f"LLM：{llm.describe()}")
    st.divider()
    st.caption("設計原則：LLM 只負責理解需求與解釋；所有數字由確定性模組（最佳化、風險模型）計算，"
               "每一步都可在「決策軌跡」追溯。")

profile = ss["profile_override"].get(pid)
try:
    plan = get_plan(pid, profile, None, source, use_llm)
except Exception as e:  # noqa: BLE001  真實資料抓不到就退回合成資料
    st.warning(f"真實市場資料載入失敗（{type(e).__name__}），已改用合成資料。")
    source = "synthetic"
    plan = get_plan(pid, profile, None, source, use_llm)

snap, m = plan.snapshot, plan.metrics

# ---------------------------------------------------------------- 頁首指標
st.header(f"{snap.persona['name']} 的資產配置建議")
c1, c2, c3, c4 = st.columns(4)
c1.metric("可投資資產", f"{m['total_twd']:,.0f} 元",
          help=f"可交易 {snap.tradeable_twd.sum():,.0f} − 緊急預備金 {snap.emergency_reserve_twd:,.0f}")
c2.metric("預期年化波動", f"{m['vol_new']:.1%}", f"{(m['vol_new'] - m['vol_now']) * 100:+.1f} pp", delta_color="inverse")
c3.metric("預期年化報酬", f"{m['ret_new']:.1%}", f"{(m['ret_new'] - m['ret_now']) * 100:+.1f} pp")
s = plan.stress
c4.metric(f"股市 {s['shock']:.0%} 時", f"{s['new']['portfolio_return']:+.1%}",
          f"目前組合 {s['now']['portfolio_return']:+.1%}", delta_color="off")

t1, t2, t3, t4, t5 = st.tabs(["① 資產總覽", "② 風險屬性", "③ 配置建議", "④ What-if", "⑤ 決策軌跡"])

# ---------------------------------------------------------------- ① 資產總覽
with t1:
    for f in snap.flags():
        st.warning(f)
    a, b = st.columns([3, 2])
    with a:
        st.subheader("跨機構帳戶彙整")
        h = snap.holdings.rename(columns={"institution": "機構", "type": "類型", "id": "部位", "value": "市值",
                                          "proxy": "對應標的", "locked": "不可交易"})
        h["市值"] = h["市值"].map(twd)
        st.dataframe(h[["機構", "類型", "部位", "市值", "對應標的", "不可交易"]], hide_index=True,
                     use_container_width=True)
        st.caption(f"總資產 {snap.holdings['value'].sum():,.0f} 元｜鎖定（保單）{snap.locked_twd:,.0f} 元｜"
                   f"緊急預備金 {snap.emergency_months:.1f} 個月")
    with b:
        st.subheader("資產類別曝險")
        st.bar_chart(pd.Series(snap.exposure_by_class().values * 100,
                               index=[CLASS_ZH[c] for c in snap.exposure_by_class().index], name="%"))

# ---------------------------------------------------------------- ② 風險屬性
with t2:
    st.subheader("風險屬性問卷")
    preset = PRESET_ANSWERS[profile or snap.persona["default_profile"]]
    answers = [st.radio(q, opts, index=preset[i], horizontal=True, key=f"q{i}_{pid}")
               for i, (q, opts) in enumerate(profiler.QUESTIONS)]
    idx = [profiler.QUESTIONS[i][1].index(a) for i, a in enumerate(answers)]
    total = profiler.score(idx)
    result = profiler.to_profile(total)
    st.metric("問卷結果", result, f"{total} / 15 分", delta_color="off")
    cols = st.columns(2)
    if cols[0].button("套用此風險屬性", type="primary", key=f"apply_{pid}"):
        ss["profile_override"][pid] = result
        st.rerun()
    if cols[1].button("還原預設", key=f"reset_profile_{pid}"):
        ss["profile_override"].pop(pid, None)
        st.rerun()
    st.caption(f"目前使用：{plan.profile}（≤5 分保守型、6–10 分穩健型、≥11 分積極型）")

# ---------------------------------------------------------------- ③ 配置建議
with t3:
    st.subheader("AI 配置說明")
    badge = "🤖 LLM 生成（已通過合規檢查）" if plan.explanation_source == "llm" else "📐 確定性模板"
    st.info(plan.explanation)
    st.caption(f"{badge}｜{DISCLAIMER}")

    a, b = st.columns(2)
    with a:
        st.markdown("**配置前後（%）**")
        st.bar_chart(pd.DataFrame({"目前": by_name(plan.current_w), "建議": by_name(plan.target_w)}), stack=False)
    with b:
        st.markdown("**建議組合的風險貢獻（%）**")
        st.bar_chart(by_name(plan.opt.risk_contrib_pct.reindex(TICKERS)).rename("風險貢獻"))

    st.markdown("**合規檢查**")
    st.dataframe(pd.DataFrame([{"": c.icon, "項目": f"{c.id} {c.name}", "說明": c.detail} for c in plan.checks]),
                 hide_index=True, use_container_width=True)

    st.markdown("**再平衡交易**")
    tr = plan.rebal.trades.copy()
    tr.insert(0, "名稱", [NAMES[t] for t in tr.index])
    tr["target_w"] = pct_df(tr["target_w"])
    tr["動作"] = ["買進" if v > 0 else ("賣出" if v < 0 else "—") for v in tr["trade_twd"]]
    for col in ("current_twd", "trade_twd", "after_twd"):
        tr[col] = tr[col].map(twd)
    st.dataframe(tr.rename(columns={"current_twd": "目前市值", "target_w": "目標權重", "trade_twd": "交易金額",
                                    "after_twd": "調整後市值"}),
                 column_config={"目標權重": PCT},
                 use_container_width=True)
    st.caption(f"單邊換手 {plan.rebal.turnover:.0%}｜預估交易成本 {plan.rebal.cost_twd:,.0f} 元（15 bps）"
               + (f"｜略過小額交易：{plan.rebal.skipped}" if plan.rebal.skipped else ""))

    st.markdown("**10 年財富投影（蒙地卡羅 3,000 次）**")
    st.line_chart(plan.projection[["悲觀 P5", "中位數 P50", "樂觀 P95"]])
    st.caption("以建議組合的預期報酬與波動模擬；僅為情境估計，不代表未來績效。")

# ---------------------------------------------------------------- ④ What-if
with t4:
    st.subheader("What-if：用一句話改變情境")
    key_in = f"wi_input_{pid}"

    def _set(v: str):
        st.session_state[key_in] = v

    cols = st.columns(len(EXAMPLES))
    for i, ex in enumerate(EXAMPLES):
        cols[i].button(ex, key=f"ex{i}_{pid}", use_container_width=True, on_click=_set, args=(ex,))
    wi_text = st.text_input("或自己輸入", key=key_in, placeholder="例如：三年後要出國留學 120 萬").strip()
    ss["whatif"][pid] = wi_text

    if wi_text:
        w, wtrace = get_whatif(wi_text, use_llm)
        wj = w.model_dump_json()
        ss["wi_trace"][wj] = wtrace
        st.markdown(f"**系統理解為：** {w.summary()}（解析：{'LLM' if wtrace.get('parser') == 'llm' else '規則式'}）")
        with st.expander("抽取出的結構化參數（交給計算模組的唯一輸入）"):
            st.json(w.model_dump(exclude_none=True))
        if w.kind == "unknown":
            st.warning("看不懂這個情境，試試：買車／買房頭期款、股市下跌、改變風險屬性、每月定期定額。")
        else:
            wp = get_plan(pid, profile, wj, source, use_llm)
            st.info(wp.explanation)
            st.caption(("🤖 LLM 生成（已通過合規檢查）" if wp.explanation_source == "llm" else "📐 確定性模板") + f"｜{DISCLAIMER}")
            def row(p):
                return [p.profile, f"{p.metrics['vol_new']:.1%}", f"{p.metrics['ret_new']:.1%}",
                        f"{p.stress['new']['portfolio_return']:+.1%}", f"{p.projection['中位數 P50'].iloc[-1]:,.0f}",
                        f"{p.goal_reserve:,.0f}"]
            cmp = pd.DataFrame({"原建議": row(plan), "情境後": row(wp)},
                               index=["風險屬性", "預期年化波動", "預期年化報酬", f"股市 {wp.stress['shock']:.0%} 時損益",
                                      "10 年資產中位數（元）", "目標預留現金（元）"])
            st.table(cmp)
            a, b = st.columns(2)
            with a:
                st.markdown("**配置變化（%）**")
                st.bar_chart(pd.DataFrame({"原建議": by_name(plan.target_w), "情境後": by_name(wp.target_w)}), stack=False)
            with b:
                if w.kind == "stress":
                    st.markdown("**壓力情境下各類資產假設報酬（%）**")
                    st.bar_chart(pd.Series({CLASS_ZH[c]: v * 100 for c, v in wp.stress["new"]["class_return"].items()},
                                           name="情境報酬"))
                    st.caption("其他資產對股市下跌的反應為示意假設（債券、黃金常見避險效果）。")
                else:
                    st.markdown("**10 年財富投影**")
                    st.line_chart(wp.projection[["悲觀 P5", "中位數 P50", "樂觀 P95", "累計投入"]])
            bad = [c for c in wp.checks if c.status != "pass"]
            if bad:
                st.markdown("**合規提醒**")
                for c in bad:
                    st.write(f"{c.icon} {c.id} {c.name}：{c.detail}")
        st.button("清除情境", key=f"clear_{pid}", on_click=_set, args=("",))

# ---------------------------------------------------------------- ⑤ 決策軌跡
with t5:
    st.subheader("決策軌跡：每個數字從哪裡來")
    st.caption("Data → Profiler → (What-if) → Optimizer → 情境分析 → Compliance → Explainer")
    show = plan
    if ss["whatif"].get(pid):
        w, _ = get_whatif(ss["whatif"][pid], use_llm)
        if w.kind != "unknown":
            show = get_plan(pid, profile, w.model_dump_json(), source, use_llm)
            st.caption(f"顯示 What-if「{w.summary()}」的軌跡")
    for step in show.trace:
        with st.expander(f"{step['step']}  ·  {step.get('ms', '')} ms"):
            st.json({k: v for k, v in step.items() if k not in ("step", "ms")})
    with st.expander("Explainer 收到的 facts（LLM 唯一能用的數字）"):
        st.json(show.facts)
