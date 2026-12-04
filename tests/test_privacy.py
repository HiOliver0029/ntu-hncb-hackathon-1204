"""隱私層、可逆假名化、釋出閘門與輸出驗證的測試。"""
import random

import pytest

from app import pipeline
from privacy import gate as gatemod
from privacy import veil, verify, vtr

PIDS = pipeline._source().list_personas()


# ---------- 可逆假名化（VtR 式）

def test_hkdf_matches_rfc5869_test_vector():
    okm = vtr.hkdf(b"\x0b" * 22, bytes.fromhex("f0f1f2f3f4f5f6f7f8f9"), 42, bytes.fromhex("000102030405060708090a0b0c"))
    assert okm.hex() == ("3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf"
                         "34007208d5b887185865")


def test_fpe_keeps_format_and_roundtrips():
    s = vtr.Session()
    for v, t in [("A123456789", "TWID"), ("0912-345-678", "PHONE"), ("137-311-8654321", "ACCT")]:
        e = s.fpe(v, t)
        assert e != v and len(e) == len(v) and s.unfpe(e, t) == v
        assert [c.isdigit() for c in e] == [c.isdigit() for c in v]      # 標點與分組位置不變
    assert s.fpe("0912-345-678", "PHONE").startswith("09")              # 保留 09 開頭
    rng = random.Random(0)
    for _ in range(500):
        d = "".join(rng.choice("0123456789") for _ in range(rng.randint(4, 16)))
        assert vtr._feistel(b"k" * 32, b"t", vtr._feistel(b"k" * 32, b"t", d), True) == d


def test_sessions_are_unlinkable_but_internally_consistent():
    a, b = vtr.Session(), vtr.Session()
    assert a.fpe("A123456789", "TWID") != b.fpe("A123456789", "TWID")   # 不同 session 得到不同替身
    assert a.surrogate("王阿姨", "PERSON") == a.surrogate("王阿姨", "PERSON")  # 同一 session 內一致
    assert a.surrogate("王阿姨", "PERSON") != "王阿姨"


def test_restore_handles_title_rewrite_and_clear_wipes_vault():
    s = vtr.Session()
    n = s.surrogate("王阿姨", "PERSON")
    assert s.restore(f"{n[0]}小姐您好") == "王阿姨您好"                   # 模型改寫成「姓＋稱謂」也能還原
    s.clear()
    assert s.restore(f"{n} 您好") == f"{n} 您好"                          # session 結束後無法還原


@pytest.mark.parametrize("pid", PIDS)
def test_vtr_mode_hides_direct_identifiers_but_not_quasi(pid):
    r = pipeline.analyze(pid, "vtr", use_llm="mock")
    p = r["facts"]["persona"]
    for direct in (p["name"], p["national_id"], p["phone"], *[h["account_no"] for h in r["facts"]["holdings"]],
                   *[h["institution"] for h in r["facts"]["holdings"]]):
        assert direct not in r["payload"]
    assert p["occupation"] in r["payload"] and r["checks"]["k"] == 1     # 職業、金額還在，可以直接認出本人
    assert p["name"] in r["final"] and r["checks"]["leftover"] == []


# ---------- 釋出閘門（DR-SL 式）

@pytest.mark.parametrize("pid", PIDS)
def test_layer_payload_has_no_raw_values_and_passes_gate(pid):
    r = pipeline.analyze(pid, "layer", use_llm="mock")
    c = r["checks"]
    assert c["leaked"] == [] and not c["blocked"]
    assert c["gate"]["status"] == "PASS" and c["gate"]["k"] > gatemod.K_STAR
    assert c["gate"]["utility"] >= gatemod.TAU_U and c["gate"]["rounds"] <= c["gate"]["budget"]


def test_vectorised_rounding_matches_reference():
    g = pipeline.gate()
    for step, n in [(5, 4), (10, 4), (20, 3), (10, 3)]:
        units = g._rounded_units(step, n)
        for i in random.Random(1).sample(range(len(g.pop)), 300):
            w = veil.merge_classes(dict(zip(("cash", "equity", "bond", "gold"), g.W[i].tolist())), n)
            assert list(veil.round_weights(w, step).values()) == (units[i] * step).tolist()


def test_gate_refuses_when_utility_would_break():
    g = pipeline.gate()
    truth = {"cur": {"cash": 0.61, "equity": 0.39, "bond": 0.0, "gold": 0.0}, "single": False}
    coarse = {a: len(v) - 1 for a, v in gatemod.ATTRS.items()}
    assert gatemod.utility(coarse, truth) < gatemod.utility({a: 0 for a in gatemod.ATTRS}, truth)
    assert g.run(pipeline.population()[0]["id"], truth)["status"] in ("PASS", "INFEASIBLE")


def test_wilson_upper_bound():
    assert gatemod.wilson_upper(0, 75) < 0.05 and gatemod.wilson_upper(4, 75) > 0.05
    assert gatemod.wilson_upper(0, 0) == 1.0


# ---------- 輸出驗證與還原

@pytest.mark.parametrize("pid", PIDS)
def test_restore_puts_real_values_back(pid):
    r = pipeline.analyze(pid, "layer", use_llm="mock")
    assert r["facts"]["persona"]["name"] in r["final"]
    assert "[[" not in r["final"] and "<客戶>" not in r["final"] and "NT$" in r["final"]


def test_wrong_number_is_caught_and_replaced():
    r = pipeline.analyze("xiaoming", "layer", use_llm="mock", hallucinate=True)
    v = "；".join(r["checks"]["violations"])
    assert "12%" in v and "30 萬" in v and "保證" in v
    assert "12%" not in r["final"] and "保證每年" not in r["final"]


def test_disclaimer_is_not_flagged():
    assert verify.check_output("本建議不保證獲利。", {10}, {}) == []
    assert verify.check_output("現金由 10% 調整。", {10}, {}) == []
    assert verify.check_output("請參考 [[不存在的代碼]]。", {10}, {}) != []


def test_round_weights_sum_to_100():
    for step in (5, 10, 20):
        w = veil.round_weights({"cash": 0.333, "equity": 0.333, "bond": 0.334, "gold": 0.0}, step)
        assert sum(w.values()) == 100 and all(x % step == 0 for x in w.values())


REAL_BEDROCK_REPLY = """診斷

[[客戶稱呼]]您好，您目前現金部位達 85%，遠高於建議的 55%。雖然這樣的配置能提供充足的流動性，但長期來看，資產成長可能跟不上通膨步伐。值得欣慰的是，您的[[緊急預備金]]已足以支應 6 個月以上的生活開銷，這是相當穩健的準備。

建議

考慮逐步調整資產配置，將部分[[現金減少金額]]轉配至股票、債券與黃金。建議增加[[股票增加金額]]以參與長期成長機會，配置[[債券增加金額]]來穩定收益，並適度配置[[黃金增加金額]]作為資產保護。這樣的調整符合保守型投資人的風險屬性，同時能提升資產的多元性。

提醒

任何資產配置調整都應循序漸進，不必急於一時。建議您定期檢視投資組合表現，並根據人生階段與財務目標進行必要的微調。若對具體商品有疑問，歡迎洽詢理財專員進一步討論。"""


def test_real_bedrock_reply_passes_verification_and_restores():
    """2026-12-04 由 Claude Haiku 4.5（Bedrock us-west-2）對王阿姨的隱私層內容實際產生的回覆，人工抄錄。"""
    facts = pipeline.compute("auntie_wang")
    session = vtr.Session()
    pl = pipeline.build_payload(facts, "layer", session)
    tokens = {t: v for t, v in pl["amounts"].items() if t.startswith("[[")}
    assert verify.check_output(REAL_BEDROCK_REPLY, pl["allowed_pcts"], tokens) == []
    final = pipeline.restore(REAL_BEDROCK_REPLY, pl, session)
    assert "王阿姨您好" in final and "[[" not in final and "NT$270,000" in final


def test_client_retries_without_temperature(monkeypatch):
    """實測 claude-haiku-5-5 會拒絕 temperature 參數；client 應自動改用不帶 temperature 的呼叫。"""
    from llm import client

    class Fake:
        calls = []

        def converse(self, **kw):
            self.calls.append(kw["inferenceConfig"])
            if "temperature" in kw["inferenceConfig"]:
                raise RuntimeError("ValidationException: `temperature` is deprecated for this model.")
            return {"output": {"message": {"content": [{"text": "好"}]}}, "usage": {"inputTokens": 1, "outputTokens": 1}}

    fake = Fake()
    monkeypatch.setattr(client, "_client", fake)
    monkeypatch.setattr(client, "MIN_INTERVAL", 0)
    client._no_temperature.discard("m-x")
    assert client.converse("s", "u", model="m-x")["text"] == "好"
    assert len(fake.calls) == 2 and "temperature" not in fake.calls[1]
    client.converse("s", "u", model="m-x")
    assert len(fake.calls) == 3                      # 之後直接不帶 temperature


def test_markdown_symbols_are_stripped_on_restore():
    facts = pipeline.compute("auntie_wang")
    s = vtr.Session()
    pl = pipeline.build_payload(facts, "layer", s)
    assert pipeline.restore("## 診斷\n**[[客戶稱呼]]**您好", pl, s) == "診斷\n王阿姨您好"


def test_ask_veils_question_and_restores_answer():
    from app import pipeline
    r = pipeline.ask("auntie_wang", "王阿姨有 310 萬，身分證 F223456781，AI 會看到嗎？", use_llm="mock")
    for raw in ("王阿姨", "310", "F223456781"):
        assert raw not in r["sent_question"]
    assert "[[" not in r["answer"] and "王阿姨" in r["answer"] and not r["violations"]


def test_ask_default_answer_passes_verification():
    from app import pipeline
    for q in ("為什麼要減少現金？", "我怕賠錢怎麼辦？", "急用怎麼辦"):
        r = pipeline.ask("auntie_wang", q, use_llm="mock")
        assert not r["violations"] and not r["blocked"] and "NT$" in r["answer"]
