import json

from copilot import gateway, llm
from copilot.pipeline import run
from copilot.whatif import parse


def test_redact_text():
    out, hits = gateway.redact_text("我是 A123456789，手機 0912-345-678，信箱 a@b.com，帳號 1234567890123")
    assert "A123456789" not in out and "0912" not in out and "a@b.com" not in out and "1234567890123" not in out
    assert sorted(set(hits)) == ["Email", "帳號", "手機", "身分證"]


def test_pii_not_parsed_as_amount(monkeypatch):
    monkeypatch.setattr(llm, "available", lambda *a, **k: False)
    w, tr = parse("A123456789 0912345678 能不能買房")
    assert w.kind == "unknown" and tr["local_redactions"]


def test_sanitized_facts_have_no_name_or_stock(monkeypatch):
    monkeypatch.setattr(llm, "available", lambda *a, **k: False)
    p = run("xiaoming")
    s = json.dumps(p.facts_out, ensure_ascii=False)
    assert "小明" not in s and "台積電" not in s and "2330" not in s and "C證券" not in s
    assert p.facts_out["investable_twd"].startswith("<AMT_") and p.leaks == []
    assert "小明" in p.explanation and "<AMT_" not in p.explanation  # 回本機後已還原


def test_session_keys_rotate_so_sessions_cannot_be_linked(monkeypatch):
    monkeypatch.setattr(llm, "available", lambda *a, **k: False)
    names = {run("xiaoming").facts_out["persona"] for _ in range(6)}
    assert len(names) >= 3  # 同一個人，不同次健檢拿到不同替身


def test_cloud_reply_restored_including_derived_forms(monkeypatch):
    from copilot.shield import Veil
    v = Veil()
    sur = v.surrogate("陳同學")
    amt = v.money(80000)
    txt, left = v.reveal(f"{sur[0]}小姐您好，{amt}已預留。")
    assert txt == "陳同學您好，80,000 元已預留。" and left == []


def test_broken_tokens_fall_back_to_template(monkeypatch):
    monkeypatch.setattr(llm, "available", lambda *a, **k: True)
    monkeypatch.setattr(llm, "chat", lambda *a, **k: "建議調整 <AMT_99> 的部位，波動由 18.5% 降到 7.9%。")
    p = run("xiaoming")
    assert "<AMT_" not in p.explanation and p.explanation_source == "template"


def test_secrets_blocked_locally(monkeypatch):
    calls = []
    monkeypatch.setattr(llm, "available", lambda *a, **k: True)
    monkeypatch.setattr(llm, "chat", lambda *a, **k: calls.append(1) or "{}")
    w, tr = parse("我的網銀密碼是 abc12345，幫我看要不要換積極型")
    assert tr["parser"] == "blocked" and w.kind == "unknown" and calls == []


def test_hash_chain_detects_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway, "LOG_PATH", tmp_path / "eg.jsonl")
    for i in range(3):
        gateway.record("explain", "cloud", f"payload {i}", [], True)
    assert gateway.verify_log() == (True, 3)
    lines = gateway.LOG_PATH.read_text(encoding="utf-8").splitlines()
    e = json.loads(lines[1]); e["bytes"] = 1
    lines[1] = json.dumps(e, ensure_ascii=False)
    gateway.LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert gateway.verify_log()[0] is False


def test_local_mode_never_calls_cloud(monkeypatch):
    calls = []
    monkeypatch.setattr(llm, "available", lambda target="cloud": target == "cloud")
    monkeypatch.setattr(llm, "chat", lambda *a, **k: calls.append(k.get("target")) or "x")
    p = run("xiaoming", mode="local")
    assert calls == [] and p.explanation_source == "template"
