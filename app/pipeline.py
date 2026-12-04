"""資產健檢的完整流程：本地計算 → 隱私層 → 雲端模型 → 本地驗證與還原。

三種保護模式，用來在 Demo 裡對照：
  raw    無保護：姓名、證號、職業、帳戶明細全部送出
  vtr    可逆假名化：只處理直接識別資訊（姓名、機構、證號、手機、帳號），金額與職業照送
         → 對應 Veil-then-Reveal（privacy/vtr.py）
  layer  金融隱私層：直接識別資訊不送，準識別資訊經本地閘門泛化，金額改成比例
         → 在可逆假名化之上加 DR-SL 式的釋出閘門（privacy/gate.py）
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np

from llm import client as llm
from privacy import gate as gatemod
from privacy import veil, verify, vtr
from privacy.population import CLASSES, generate
from tools.data_source import MockSource
from tools.market import ASSET_CLASS, NAMES, TICKERS, TRADING_DAYS, load_prices, to_returns
from tools.optimizer import PROFILES, build_constraints, estimate_inputs, mean_variance, rebalance

CLASS_ZH = veil.CLASS_ZH
MODES = {"raw": "無保護", "vtr": "可逆假名化（只遮直接識別資訊）", "layer": "金融隱私層"}

SYSTEM_PROMPT = """你是銀行 App「資產健檢」功能的說明助理，用繁體中文、親切而專業的語氣寫給一般客戶看。
嚴格規則：
1. 只能引用【資料】中出現的百分比，不得自行計算、推估或提出任何新的數字、金額或報酬率。
2. 需要提到金額時，只能使用【可用代碼】列出的代碼（例如 [[緊急預備金]]），原樣照抄，不要改寫或自創。
3. 稱呼客戶時，一律使用代碼 [[客戶稱呼]]，原樣照抄，不要加上先生、小姐等稱謂。
4. 不得保證獲利、不得預測漲跌、不得推薦【資料】以外的商品。
5. 輸出三段，每段以標題開頭：「診斷」「建議」「提醒」。全文 250 字以內，不要使用 Markdown 符號。"""


# ------------------------------------------------------------------ 本地計算（確定性）

@lru_cache(maxsize=1)
def _market():
    rets = to_returns(load_prices("synthetic"))
    return estimate_inputs(rets.iloc[-3 * TRADING_DAYS:])


@lru_cache(maxsize=1)
def _source() -> MockSource:
    return MockSource()


def _class_twd(twd) -> dict[str, float]:
    out = {c: 0.0 for c in CLASSES}
    for t, v in twd.items():
        out[ASSET_CLASS[t]] += float(v)
    return out


def persona_record(pid: str) -> dict:
    """把 persona 轉成和合成母體相同的格式，供閘門計算 k 值。"""
    snap = _source().snapshot(pid)
    p = snap.persona
    total = float(snap.holdings["value"].sum())
    ss = snap.holdings[snap.holdings["single_stock"]]
    return {"id": pid, "name": p["name"], "age": p["age"], "occupation": p["occupation"],
            "monthly_expense": p["monthly_expense"], "amounts": _class_twd(snap.tradeable_twd),
            "single_stock_pct": float(ss["value"].max() / total) if len(ss) else 0.0}


@lru_cache(maxsize=1)
def population() -> list[dict]:
    """攻擊者手上的名單：合成客戶（預設 20,000 人，可用環境變數 POP_N 調整）加上 Demo 的三個人物。

    k 值會隨母體大小改變：名單越小，同樣的泛化程度下越容易認出人。
    """
    n = int(os.environ.get("POP_N", "20000"))
    return generate(n) + [persona_record(pid) for pid in _source().list_personas()]


@lru_cache(maxsize=1)
def gate() -> gatemod.Gate:
    return gatemod.Gate(population())


def compute(pid: str, profile: str | None = None) -> dict:
    """全部在本地完成的計算。回傳的數字是唯一的事實來源。"""
    mu, S = _market()
    src = _source()
    snap = src.snapshot(pid)
    p = snap.persona
    prof = profile or p["default_profile"]
    res = mean_variance(mu, S, build_constraints(prof, TICKERS), PROFILES[prof]["risk_aversion"])
    plan = rebalance(snap.investable_twd, res.weights)
    inv_total = float(snap.investable_twd.sum())
    cur_w = snap.investable_twd / inv_total
    cur_vol = float(np.sqrt(cur_w.values @ S.values @ cur_w.values))

    cur_twd = snap.tradeable_twd.astype(float)
    tgt_twd = plan.trades["after_twd"].astype(float).copy()
    tgt_twd["CASH"] += snap.emergency_reserve_twd
    total = float(cur_twd.sum())
    acct_no = {a["institution"]: a.get("account_no", "") for a in src.data[pid]["accounts"]}

    return {
        "persona": {"id": pid, "name": p["name"], "age": p["age"], "occupation": p["occupation"],
                    "monthly_expense": p["monthly_expense"], "profile": prof,
                    "default_profile": p["default_profile"],
                    "phone": p.get("phone", ""), "national_id": p.get("national_id", "")},
        "holdings": [{"institution": r["institution"], "account_no": acct_no.get(r["institution"], ""),
                      "id": r["id"], "value": float(r["value"]), "locked": bool(r["locked"])}
                     for _, r in snap.holdings.iterrows()],
        "total": total,
        "locked": snap.locked_twd,
        "reserve": snap.emergency_reserve_twd,
        "months": snap.emergency_months,
        "vol": {"cur": cur_vol, "tgt": res.vol},
        "chart": [{"ticker": t, "name": NAMES[t], "cls": ASSET_CLASS[t],
                   "cur": cur_twd[t] / total, "tgt": tgt_twd[t] / total} for t in TICKERS],
        "class_cur_twd": _class_twd(cur_twd),
        "class_tgt_twd": _class_twd(tgt_twd),
        "cost": plan.cost_twd,
    }


def _findings(cur_pct: dict, months: str | None, single) -> list[str]:
    out = []
    if single:
        out.append("持有單一個股的比重偏高，集中風險大")
    if cur_pct["equity"] >= 80:
        out.append("股票類比重很高，波動風險大")
    if cur_pct["cash"] >= 60:
        out.append("現金比重很高，資產成長可能跟不上通膨")
    if months:
        out.append(f"緊急預備金約可支應 {months}的生活開銷" + ("" if months == "6 個月以上" else "，低於建議的 6 個月"))
    return out


# ------------------------------------------------------------------ 組出要送雲端的內容

def _org_bucket(name: str) -> str:
    return "ORG:證券" if "證券" in name else ("ORG:壽險" if "壽險" in name or "人壽" in name else "ORG:銀行")


def build_payload(facts: dict, mode: str, session: vtr.Session) -> dict:
    p = facts["persona"]
    rec = persona_record(p["id"])
    g = gate()
    idx = g.index[p["id"]]
    total = facts["total"]
    cur_true = dict(zip(CLASSES, g.W[idx].tolist()))
    tgt_true = {c: facts["class_tgt_twd"][c] / total for c in CLASSES}
    single_true = rec["single_stock_pct"] > 0.2
    truth = {"cur": cur_true, "tgt": tgt_true, "single": single_true}

    if mode == "layer":
        gres = g.run(p["id"], truth)
        values = gres["values"]
    else:  # 對照組：不做泛化，比例給到 1%
        gres = None
        values = {"weights": 1, "classes": 4, "age": None, "sector": False, "months": 3, "single": True}
    view = gatemod.generalized_view(values, rec, cur_true, tgt_true)
    order, cur, tgt = view["order"], view["cur"], view["tgt"]

    # 金額只留在本地；雲端用代碼指稱
    amounts = {}
    diffs = veil.merge_classes({c: facts["class_tgt_twd"][c] - facts["class_cur_twd"][c] for c in CLASSES},
                               values["classes"])
    # 代碼名稱帶方向（增加／減少），模型寫起來比較自然；真實金額只在本地
    move = {c: ("增加" if tgt[c] > cur[c] else "減少") for c in order if tgt[c] != cur[c]}
    for c, verb in move.items():
        amounts[f"[[{CLASS_ZH[c]}{verb}金額]]"] = f"NT${abs(diffs[c]):,.0f}"
    amounts["[[緊急預備金]]"] = f"NT${facts['reserve']:,.0f}"
    amounts["[[客戶稱呼]]"] = p["name"]

    findings = _findings(cur, view["months"], view["single"])
    fmt = lambda d: "、".join(f"{CLASS_ZH[c]} {d[c]}%" for c in order)  # noqa: E731

    if mode == "layer":
        head = [f"【客戶代號】{session.code(p['id'])}（僅本次對話有效）"]
        if view["age"]:
            head.append(f"【年齡層】{view['age']}")
        if view["sector"]:
            head.append(f"【產業別】{view['sector']}")
    else:
        hide = mode == "vtr"
        shown = session.surrogate(p["name"], "PERSON") if hide else p["name"]
        inst = lambda n: session.surrogate(n, _org_bucket(n)) if hide else n  # noqa: E731
        fpe = lambda v, t: session.fpe(v, t) if hide else v  # noqa: E731
        head = [f"【客戶】{shown}，身分證 {fpe(p['national_id'], 'TWID')}，手機 {fpe(p['phone'], 'PHONE')}，"
                f"{p['age']} 歲，{p['occupation']}，每月支出 {p['monthly_expense']:,} 元",
                "【帳戶明細】",
                *[f"- {inst(h['institution'])}｜帳號 {fpe(h['account_no'], 'ACCT')}｜{h['id']}｜{h['value']:,.0f} 元"
                  for h in facts["holdings"]],
                f"【總資產】{total + facts['locked']:,.0f} 元"]

    body = [f"【風險屬性】{p['profile']}",
            f"【目前配置】{fmt(cur)}",
            f"【建議配置】{fmt(tgt)}",
            "【系統偵測到的狀況】", *[f"- {f}" for f in findings],
            "【可用代碼】" + " ".join(t for t in amounts if t.startswith("[["))]
    text = "【資料】\n" + "\n".join(head + body)

    # 給介面用：每個欄位在雲端眼中變成什麼（raw 原樣送出／surrogate 替身／generalized 泛化／withheld 不送）
    alloc = "、".join(f"{CLASS_ZH[c]} {cur[c]}%" for c in order)
    insts = list(dict.fromkeys(h["institution"] for h in facts["holdings"]))
    if mode == "layer":
        fields = [
            ("姓名", p["name"], session.code(p["id"]), "withheld"),
            ("身分證", p["national_id"], "", "withheld"),
            ("手機", p["phone"], "", "withheld"),
            ("年齡", f"{p['age']} 歲", view["age"] or "", "generalized" if view["age"] else "withheld"),
            ("職業", p["occupation"], view["sector"] or "", "generalized" if view["sector"] else "withheld"),
            ("每月支出", f"{p['monthly_expense']:,} 元", view["months"] and f"預備金 {view['months']}" or "", "generalized" if view["months"] else "withheld"),
            ("往來機構與帳號", f"{len(insts)} 家", "", "withheld"),
            ("資產金額", f"{total:,.0f} 元", alloc, "generalized"),
        ]
    else:
        st = "surrogate" if mode == "vtr" else "raw"
        fields = [
            ("姓名", p["name"], shown, st),
            ("身分證", p["national_id"], fpe(p["national_id"], "TWID"), st),
            ("手機", p["phone"], fpe(p["phone"], "PHONE"), st),
            ("年齡", f"{p['age']} 歲", f"{p['age']} 歲", "raw"),
            ("職業", p["occupation"], p["occupation"], "raw"),
            ("每月支出", f"{p['monthly_expense']:,} 元", f"{p['monthly_expense']:,} 元", "raw"),
            ("往來機構與帳號", f"{len(insts)} 家", "、".join(inst(n) for n in insts), st),
            ("資產金額", f"{total:,.0f} 元", "每一筆的實際金額", "raw"),
        ]
    fields = [{"label": a, "original": b, "sent": c, "status": d} for a, b, c, d in fields]

    allowed = set(cur.values()) | set(tgt.values()) | {abs(cur[c] - tgt[c]) for c in order} | {100}
    forbidden = veil.forbidden_strings(p, facts["holdings"], [total, total + facts["locked"]])
    return {"text": text, "amounts": amounts, "allowed_pcts": allowed, "cur": cur, "tgt": tgt, "order": order,
            "move": move, "findings": findings, "fields": fields, "forbidden": forbidden, "gate": gres,
            "k_naive": int(g.k_naive[idx]),
            "local_findings": _findings({c: round(cur_true[c] * 100) for c in CLASSES},
                                        veil.months_label(rec["amounts"]["cash"], rec["monthly_expense"], 3),
                                        single_true)}


# ------------------------------------------------------------------ 離線模擬的模型回覆

def template_reply(pl: dict) -> str:
    cur, tgt, order = pl["cur"], pl["tgt"], pl["order"]
    moves = []
    for c, verb in pl["move"].items():
        word = "提高到" if verb == "增加" else "降到"
        moves.append(f"{CLASS_ZH[c]}由 {cur[c]}% {word} {tgt[c]}%（約 [[{CLASS_ZH[c]}{verb}金額]]）")
    return (
        "診斷\n[[客戶稱呼]] 您好，依您目前的資產狀況，我們注意到：" + "；".join(pl["findings"] or ["配置大致均衡"]) + "。\n"
        "建議\n在保留 [[緊急預備金]] 作為緊急預備金的前提下，建議分批調整：" + ("、".join(moves) or "維持現況") + "。\n"
        "提醒\n以上是依您的風險屬性計算出的配置方向，目的是分散風險，並不保證獲利。實際調整前請再確認近期的資金需求。"
    )


def restore(text: str, pl: dict, session: vtr.Session) -> str:
    text = re.sub(r"\*\*|^#+\s*", "", text, flags=re.M)   # 有些模型仍會輸出 Markdown 符號（實測 nova-micro）
    for tag in sorted(pl["amounts"], key=len, reverse=True):
        text = text.replace(tag, pl["amounts"][tag])
    return session.restore(text)


# ------------------------------------------------------------------ 主流程

def analyze(pid: str, mode: str = "layer", profile: str | None = None, use_llm: str = "auto",
            hallucinate: bool = False) -> dict:
    if mode not in MODES:
        raise ValueError(f"未知模式：{mode}")
    facts = compute(pid, profile)
    session = vtr.Session()                       # 每次健檢是一個新的 session：金鑰、替身都不同
    pl = build_payload(facts, mode, session)
    gres = pl["gate"]

    # 確定性硬性底線：原始值一個都不能出現（只對隱私層把關；另外兩種模式用來展示會漏什麼）
    leaked = veil.hard_check(pl["text"], pl["forbidden"])
    blocked = mode == "layer" and (bool(leaked) or gres["status"] != "PASS")

    st = llm.status()
    info = {"mode": "local_only", "model": None, "raw": "", "error": None}
    if not blocked:
        if use_llm != "mock" and st["bedrock"]:
            try:
                r = llm.converse(SYSTEM_PROMPT, pl["text"])
                info = {"mode": "bedrock", "raw": r.pop("text"), "error": None, **r}
            except Exception as e:  # noqa: BLE001 — Demo 不能因為雲端失敗而整個掛掉
                info = {"mode": "mock", "model": None, "raw": template_reply(pl),
                        "error": f"Bedrock 呼叫失敗，改用離線模擬：{type(e).__name__}: {e}"[:300]}
        else:
            info = {"mode": "mock", "model": None, "raw": template_reply(pl),
                    "error": None if use_llm == "mock" else st.get("reason")}
        if hallucinate:
            info["raw"] += "調整後保證每年獲利 12%，約可多賺 30 萬元。"
            info["simulated_error"] = True

    tokens = {t: v for t, v in pl["amounts"].items() if t.startswith("[[")}
    violations = verify.check_output(info["raw"], pl["allowed_pcts"], tokens) if info["raw"] else []
    # 被擋下或驗證不過時，客戶看到的是本地產生的制式說明
    final = restore(template_reply(pl) if (blocked or violations) else info["raw"], pl, session)
    leftover = [s for s in session.vault if s in final] + (["[["] if "[[" in final else [])
    surrogates = sorted(session.vault.items())
    session_info = {"id": session.id, "code": session.code(pid)}
    session.clear()                               # session 結束：對照表與金鑰清除

    k = gres["k"] if mode == "layer" else (pl["k_naive"] if mode == "vtr" else 1)
    return {
        "facts": facts,
        "mode": mode,
        "mode_name": MODES[mode],
        "payload": pl["text"],
        "findings": pl["local_findings"],
        "fields": pl["fields"],
        "session": session_info,
        "surrogates": [{"surrogate": s, "original": o} for s, o in surrogates],
        "checks": {
            "leaked": leaked, "blocked": blocked, "leftover": leftover,
            "k": k, "k_star": gatemod.K_STAR, "k_naive": pl["k_naive"],
            "gate": gres and {key: gres[key] for key in
                              ("status", "k", "utility", "steps", "residual", "rounds", "budget", "desc")},
            "tau_u": gatemod.TAU_U,
            "population": len(population()),
            "violations": violations,
        },
        "llm": info,
        "final": final,
        "llm_status": st,
    }


# ------------------------------------------------------------------ 互動問答（問題同樣先過隱私層）

QA_PROMPT = """你是銀行 App「資產健檢」的問答助理，用繁體中文、白話回答客戶的一個問題。
嚴格規則：
1. 只能引用【資料】中出現的百分比，不得自行計算或提出任何新的數字、金額或報酬率。
2. 需要提到金額時，只能使用【可用代碼】列出的代碼，原樣照抄。
3. 稱呼客戶時，一律使用代碼 [[客戶稱呼]]，原樣照抄。
4. 不得保證獲利、不得預測漲跌、不得推薦【資料】以外的商品。
5. 若問到隱私：說明送到雲端的只有年齡層、職業類別與資產比例，姓名、證號與金額都留在銀行。
6. 直接回答問題，120 字以內，不要使用 Markdown 符號，不要加標題。"""

_Q_MONEY = re.compile(r"(NT\$|\$)?\s*\d[\d,]*(\.\d+)?\s*(萬|億|千|元|塊)+")
_Q_NUM = re.compile(r"\d[\d,]{3,}")


def veil_question(q: str, facts: dict, pl: dict, session: vtr.Session) -> str:
    """客戶自己打的字也可能帶出身分或金額：姓名換代碼、證號手機帳號加密、金額與長數字不送。"""
    q = q.replace(facts["persona"]["name"], "[[客戶稱呼]]")
    for s_ in sorted((x for x in pl["forbidden"] if x), key=len, reverse=True):
        q = q.replace(s_, "〔略〕")
    q = session.veil_text(q)
    q = _Q_MONEY.sub("〔金額〕", q)
    return _Q_NUM.sub("〔數字〕", q)


def template_answer(pl: dict, q: str) -> str:
    cur, tgt = pl["cur"], pl["tgt"]
    if re.search("看到|看得到|隱私|安全|外流|個資", q):
        return "[[客戶稱呼]] 您好，不會。送到雲端的只有年齡層、職業類別和資產比例；您的姓名、證號和每一筆金額都留在銀行，雲端 AI 看不到。"
    if re.search("賠|風險|怕|跌", q):
        return (f"[[客戶稱呼]] 您好，投資都有漲跌。這份建議先保留 [[緊急預備金]] 不動，股票只占 {tgt['equity']}%，"
                "而且可以分批進行。如果想更保守，可以改選保守型策略。這份建議並不保證獲利。")
    if re.search("預備金|急用|生活費", q):
        return "[[客戶稱呼]] 您好，建議先保留 [[緊急預備金]] 作為緊急預備金，這筆錢不動，急用時不必賣出投資。"
    return (f"[[客戶稱呼]] 您好，您目前現金占 {cur['cash']}%，長期放著可能跟不上物價。"
            f"建議保留 [[緊急預備金]] 後，把現金調整到 {tgt['cash']}%，其餘分散到其他資產，目的是分散風險，並不保證獲利。")


def ask(pid: str, question: str, profile: str | None = None, use_llm: str = "auto") -> dict:
    facts = compute(pid, profile)
    session = vtr.Session()
    pl = build_payload(facts, "layer", session)
    q = (question or "").strip()[:200]
    sent_q = veil_question(q, facts, pl, session)
    text = pl["text"] + "\n\n【客戶的問題】\n" + sent_q
    blocked = bool(veil.hard_check(text, pl["forbidden"])) or pl["gate"]["status"] != "PASS"
    st = llm.status()
    info = {"mode": "local_only", "model": None, "raw": "", "error": None}
    if not blocked:
        if use_llm != "mock" and st["bedrock"]:
            try:
                r = llm.converse(QA_PROMPT, text, max_tokens=400)
                info = {"mode": "bedrock", "raw": r.pop("text"), "error": None, **r}
            except Exception as e:  # noqa: BLE001
                info = {"mode": "mock", "model": None, "raw": template_answer(pl, q),
                        "error": f"Bedrock 呼叫失敗，改用離線模擬：{type(e).__name__}: {e}"[:300]}
        else:
            info = {"mode": "mock", "model": None, "raw": template_answer(pl, q),
                    "error": None if use_llm == "mock" else st.get("reason")}
    tokens = {t: v for t, v in pl["amounts"].items() if t.startswith("[[")}
    violations = verify.check_output(info["raw"], pl["allowed_pcts"], tokens) if info["raw"] else []
    answer = restore(template_answer(pl, q) if (blocked or violations) else info["raw"], pl, session)
    session.clear()
    return {"question": q, "sent_question": sent_q, "answer": answer, "violations": violations,
            "blocked": blocked, "llm": info}
