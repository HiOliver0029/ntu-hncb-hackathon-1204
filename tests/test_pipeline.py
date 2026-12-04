import pytest

from copilot import llm
from copilot.compliance import check_text
from copilot.pipeline import run
from copilot.whatif import EXAMPLES, parse, parse_rules

PIDS = ["xiaoming", "auntie_wang", "student_chen"]
CODES = {"0050", "00878", "00646", "00662", "00679B", "00720B", "00635U", "2330"}


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    monkeypatch.setattr(llm, "available", lambda *a, **k: False)


@pytest.mark.parametrize("pid", PIDS)
@pytest.mark.parametrize("text", [None] + EXAMPLES)
def test_pipeline_no_compliance_fail(pid, text):
    w, tr = parse(text) if text else (None, None)
    p = run(pid, whatif=w, whatif_trace=tr)
    assert abs(p.target_w.sum() - 1) < 1e-9
    assert all(c.status != "fail" for c in p.checks), [(c.id, c.detail) for c in p.checks]


@pytest.mark.parametrize("text,kind,field,value", [
    ("我明年要買車，頭期款 50 萬", "goal", "amount_twd", 500000),
    ("我明年要買車，頭期款 50 萬", "goal", "months", 12),
    ("三年後要出國留學 120萬", "goal", "amount_twd", 1200000),
    ("三年後要出國留學 120萬", "goal", "months", 36),
    ("如果股市崩跌 30% 會怎樣？", "stress", "equity_shock", -0.3),
    ("我想改成積極型", "profile", "profile", "積極型"),
    ("每月定期定額投入 1 萬元", "contribution", "monthly_twd", 10000),
])
def test_rules_parser(text, kind, field, value):
    w = parse_rules(text)
    assert w.kind == kind and getattr(w, field) == value


def test_goal_reserved_as_cash():
    w = parse_rules("我明年要買車，頭期款 50 萬")
    base, p = run("xiaoming"), run("xiaoming", whatif=w)
    assert p.goal_reserve == 500000
    assert p.target_w["CASH"] > base.target_w["CASH"]
    assert p.metrics["vol_new"] < base.metrics["vol_new"]


def test_stress_new_portfolio_loses_less():
    p = run("xiaoming", whatif=parse_rules("股市跌 30%"))
    assert p.stress["new"]["portfolio_return"] > p.stress["now"]["portfolio_return"]


@pytest.mark.parametrize("text,cid", [("保證每年穩賺", "T1"), ("建議買進 2454 聯發科", "T3"), ("波動會降到 55.5%", "T2")])
def test_text_compliance_catches(text, cid):
    p = run("xiaoming")
    assert any(c.id == cid and c.status == "fail" for c in check_text(text, p.facts, CODES))


def test_llm_retry_then_pass(monkeypatch):
    calls = []

    def fake(system, user, **k):
        calls.append(user)
        return "保證穩賺" if len(calls) == 1 else "波動從 18.5% 降到 7.9%。"
    monkeypatch.setattr(llm, "available", lambda *a, **k: True)
    monkeypatch.setattr(llm, "chat", fake)
    p = run("xiaoming")
    assert p.explanation_source == "llm" and len(calls) == 2 and "退回" in calls[1]


def test_llm_failure_falls_back(monkeypatch):
    monkeypatch.setattr(llm, "available", lambda *a, **k: True)
    monkeypatch.setattr(llm, "chat", lambda *a, **k: (_ for _ in ()).throw(TimeoutError()))
    assert run("xiaoming").explanation_source == "template"
