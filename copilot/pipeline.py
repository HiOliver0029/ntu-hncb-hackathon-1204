"""端到端流程：Data → Profile → What-if → Optimizer → Compliance → Explainer。

每一步都寫進 trace，UI 的「決策軌跡」分頁直接顯示，證明每個數字的來源。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from tools.data_source import MockSource, Snapshot
from tools.market import ASSET_CLASS, NAMES, TICKERS, TRADING_DAYS, load_prices, to_returns
from tools.optimizer import PROFILES, OptResult, RebalancePlan, build_constraints, estimate_inputs, mean_variance, rebalance
from tools.risk import port_vol

import json

from . import analytics, gateway
from .shield import Veil
from .compliance import Check, check_allocation, class_weights
from .explainer import explain
from .whatif import WhatIf

CLASS_ZH = {"equity": "股票", "bond": "債券", "gold": "黃金", "cash": "現金"}
GOAL_HORIZON_MONTHS = 36   # 3 年內要用的錢全額預留為現金
DEFAULT_SHOCK = -0.30


@lru_cache(maxsize=4)
def market_inputs(source: str = "synthetic") -> tuple[pd.Series, pd.DataFrame]:
    kw = {"years": 12} if source == "synthetic" else {}
    rets = to_returns(load_prices(source, **kw))
    return estimate_inputs(rets.iloc[-3 * TRADING_DAYS:])


@dataclass
class Plan:
    persona_id: str
    profile: str
    snapshot: Snapshot
    whatif: WhatIf | None
    opt: OptResult
    current_w: pd.Series          # 可投資部位目前權重
    target_w: pd.Series           # 建議權重（含目標預留現金）
    goal_reserve: float
    rebal: RebalancePlan
    metrics: dict
    stress: dict
    projection: pd.DataFrame
    facts: dict
    explanation: str
    explanation_source: str
    checks: list[Check]
    trace: list[dict] = field(default_factory=list)

    def compare_table(self) -> pd.DataFrame:
        return pd.DataFrame({
            "名稱": [NAMES[t] for t in TICKERS],
            "類別": [CLASS_ZH[ASSET_CLASS[t]] for t in TICKERS],
            "目前": self.current_w.values,
            "建議": self.target_w.values,
            "風險貢獻": self.opt.risk_contrib_pct.reindex(TICKERS).values,
        }, index=TICKERS)


def _step(trace: list, name: str, t0: float, **data):
    trace.append({"step": name, "ms": round((time.perf_counter() - t0) * 1000, 1), **data})


def _pct(x: float) -> float:
    return round(float(x) * 100, 1)


def run(persona_id: str, profile: str | None = None, whatif: WhatIf | None = None,
        source: str = "synthetic", use_llm: bool = True, whatif_trace: dict | None = None,
        mode: str = "hybrid") -> Plan:
    trace: list[dict] = []

    t0 = time.perf_counter()
    snap = MockSource().snapshot(persona_id)
    _step(trace, "DataAgent：彙整帳戶", t0, accounts=len(snap.persona["accounts"]),
          tradeable_twd=float(snap.tradeable_twd.sum()), locked_twd=snap.locked_twd,
          emergency_months=round(snap.emergency_months, 2), flags=snap.flags())

    t0 = time.perf_counter()
    profile = profile or snap.persona["default_profile"]
    if whatif and whatif.kind == "profile" and whatif.profile:
        profile = whatif.profile
    _step(trace, "Profiler：風險屬性", t0, profile=profile, params=PROFILES[profile])
    if whatif:
        trace.append({"step": "What-if 參數抽取", **(whatif_trace or {}), "parsed": whatif.model_dump()})

    t0 = time.perf_counter()
    mu, S = market_inputs(source)
    inv = snap.investable_twd.copy()
    total = float(inv.sum())
    goal_reserve, goal_amount = 0.0, None
    if whatif and whatif.kind == "goal" and whatif.amount_twd:
        goal_amount = float(whatif.amount_twd)
        if (whatif.months or 0) <= GOAL_HORIZON_MONTHS:
            goal_reserve = min(goal_amount, total)
    opt = mean_variance(mu, S, build_constraints(profile, TICKERS), PROFILES[profile]["risk_aversion"])
    tgt_twd = opt.weights * (total - goal_reserve)
    tgt_twd["CASH"] += goal_reserve
    target_w = tgt_twd / total
    current_w = inv / total
    plan_r = rebalance(inv, target_w)
    m = {
        "total_twd": total,
        "ret_now": float(current_w @ mu), "ret_new": float(target_w @ mu),
        "vol_now": port_vol(current_w.values, S.values), "vol_new": port_vol(target_w.values, S.values),
    }
    _step(trace, "Optimizer：均值-變異數", t0, solver=opt.trace["solver"], success=opt.success,
          risk_aversion=opt.trace["risk_aversion"], goal_reserve_twd=goal_reserve,
          expected_return=round(m["ret_new"], 4), vol=round(m["vol_new"], 4), relaxed=opt.messages)

    t0 = time.perf_counter()
    shock = whatif.equity_shock if (whatif and whatif.kind == "stress" and whatif.equity_shock is not None) else DEFAULT_SHOCK
    stress = {"shock": shock, "now": analytics.stress_test(current_w, shock),
              "new": analytics.stress_test(target_w, shock)}
    monthly = whatif.monthly_twd if (whatif and whatif.kind == "contribution" and whatif.monthly_twd) else 0.0
    proj = analytics.project(target_w, mu, S, total, years=10, monthly_twd=monthly)
    _step(trace, "情境分析：壓力測試 + 蒙地卡羅", t0, shock=shock,
          loss_now=round(stress["now"]["portfolio_return"], 4), loss_new=round(stress["new"]["portfolio_return"], 4),
          monthly_twd=monthly, p50_10y=round(float(proj["中位數 P50"].iloc[-1])))

    t0 = time.perf_counter()
    short_goal = goal_amount if (whatif and (whatif.months or 0) <= GOAL_HORIZON_MONTHS) else None
    checks = check_allocation(target_w, opt.weights, profile, snap, plan_r.turnover, goal_reserve, short_goal)
    _step(trace, "Compliance：配置檢查", t0, checks=[(c.id, c.status, c.detail) for c in checks])

    diff = (target_w - current_w).sort_values(key=np.abs, ascending=False)
    facts = {
        "persona": snap.persona["name"], "profile": profile,
        "investable_twd": round(total), "emergency_months": round(snap.emergency_months, 1),
        "ret_now_pct": _pct(m["ret_now"]), "ret_new_pct": _pct(m["ret_new"]),
        "vol_now_pct": _pct(m["vol_now"]), "vol_new_pct": _pct(m["vol_new"]),
        "class_now_pct": {CLASS_ZH[c]: _pct(v) for c, v in class_weights(current_w).items()},
        "class_new_pct": {CLASS_ZH[c]: _pct(v) for c, v in class_weights(target_w).items()},
        "changes": [{"ticker": t, "name": NAMES[t], "from_pct": _pct(current_w[t]), "to_pct": _pct(target_w[t])}
                    for t in diff.index if abs(diff[t]) >= 0.02][:5],
        "turnover_pct": _pct(plan_r.turnover), "cost_twd": round(plan_r.cost_twd),
        "flags": snap.flags(),
    }
    if goal_amount:
        facts["goal"] = {"amount": goal_amount, "months": whatif.months, "reserved": goal_reserve}
    if whatif and whatif.kind == "stress":
        facts["stress"] = {"shock_pct": _pct(shock), "now_pct": _pct(stress["now"]["portfolio_return"]),
                           "new_pct": _pct(stress["new"]["portfolio_return"])}
    if monthly:
        facts["contribution"] = {"monthly_twd": monthly, "p50_10y_twd": round(float(proj["中位數 P50"].iloc[-1])),
                                 "p5_10y_twd": round(float(proj["悲觀 P5"].iloc[-1]))}

    t0 = time.perf_counter()
    allowed_codes = {t.split(".")[0] for t in TICKERS} | {
        str(h).split()[0] for h in snap.holdings["id"] if str(h)[:1].isdigit()}
    target = "cloud" if mode == "hybrid" else "local"
    veil = Veil()                                   # 每次健檢一把新的 session key
    facts_out = veil.facts(facts, snap)             # 姓名→替身、金額→<AMT_n>、持股→<F_n>/<S_n>＋特徵
    leaks = veil.hard_check(json.dumps(facts_out, ensure_ascii=False))
    if leaks:                                       # 硬性檢查沒過：禁止上雲，改走地端
        target = "local"
    veiled_text, src, tchecks, etrace = explain(facts_out, allowed_codes, use_llm=use_llm, target=target)
    text, leftover = veil.reveal(veiled_text)       # 回到本機才換回原值
    if leftover:                                    # 雲端改壞標記 → 用地端模板
        from .explainer import template
        veiled_text = template(facts_out)
        text, leftover = veil.reveal(veiled_text)
        src = "template"
    _step(trace, "可逆假名化 + Explainer + 文字合規 + 還原", t0, mode=mode, source=src, session=veil.sid,
          tokens=len(veil.vault), hard_check_leaks=leaks, leftover_tokens=leftover,
          checks=[(c.id, c.status, c.detail) for c in tchecks], **etrace)

    plan = Plan(persona_id, profile, snap, whatif, opt, current_w, target_w, goal_reserve, plan_r, m, stress,
                proj, facts, text, src, checks + tchecks, trace)
    plan.facts_out, plan.mode, plan.veil, plan.veiled_text, plan.leaks = facts_out, mode, veil, veiled_text, leaks
    return plan
