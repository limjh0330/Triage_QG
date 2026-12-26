#!/usr/bin/env python
"""한 모델(Llama-3.1-8B)의 세 실행 — 전체 정보(test_all_info), VoA, UoT — 을 성능과 확률 변화량 중심으로 비교한다.
LLM 호출 없음. 도우미 함수와 그림 양식은 analyze_voa_models.py 것을 그대로 쓴다 (같은 폴더에 있어야 한다).

    cd Triage-QG/sample_test
    python analyze_llama_methods.py
    python analyze_llama_methods.py --out_dir /tmp/out

입력 (아래 상수를 고치면 다른 모델·실행에도 쓸 수 있다)
  VOA_RUN   run_voa_medqa.py 의 dialogues.jsonl       (케이스별 confidence_trace: 턴 0 과 채택 QA 마다의 선택지 확률)
  UOT_RUN   run_uot_medqa.py --flow medqa 의 dialogues.jsonl (dialogue_only_probs, final_probs, 턴별 omega)
  FULL_RUN  test_all_info.py --context all 의 predictions.jsonl (없는 케이스는 전체 정보 비교에서 빠진다)
  VOA_REPEAT 같은 설정의 다른 VoA 실행 (선택. 실행 간 변동 확인용)
출력 (--out_dir, 기본 results/analysis_llama_voa_uot/)
  figures/*.pdf, *.png · figdata/*.csv · tables/*.csv, tables.md, paper_tables.tex · case_level.csv

비교의 전제: 세 실행 모두 같은 판독기(sub_answer 프롬프트 + 선택지 글자 logit softmax)로 선택지 확률을 낸다.
UoT 에서 질문이 0개였던 케이스의 dialogue_only_probs 가 VoA 의 턴 0 확률과 같은지 스크립트가 확인한다.
그래서 "질문 전" 상태는 VoA 의 턴 0 확률을 세 실행 공통의 출발점으로 쓴다.

상태
  Before questions      초기 정보(context[0])만 본 판독기                          (VoA confidence_trace[0])
  UoT answer            UoT 가 실제로 낸 답. 남은 후보 Ω 안에서만 고른다              (prediction, final_probs)
  UoT dialogue          UoT 대화 전체를 Ω 제한 없이 같은 판독기로 읽은 답            (dialogue_only_probs)
  VoA                   VoA 대화가 끝난 뒤의 판독기                                 (confidence_trace[-1])
  Full information      context 전체를 본 판독기                                    (FULL_RUN, 해당 케이스만)
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_voa_models as A
from analyze_voa_models import (ANSWERED, AXIS, C_LOSS, INK, INK2, W2, auroc, boot_mean_ci, build_idf, content_tokens, ece,
                                fact_recall, load_jsonl, mcnemar_exact, ptitle, save, to_latex, to_markdown, wilson)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ROOT = HERE.parent
OUT_DIR = RESULTS / "analysis_llama_voa_uot"

MODEL_NAME = "Llama-3.1-8B"
VOA_RUN = "llama-3.1-8b/patient/voa_switch_margin_logit_mean_tf_medqa_dev_close_3_20261201_130152/dialogues.jsonl"
UOT_RUN = "llama-3.1-8b/uot/uot_medqa_dev_medqa_options_mean_tf_inclNR_llama-3.1-8b_20261205_120355/dialogues.jsonl"
FULL_RUN = "llama-3.1-8b/all_info/allinfo_medqa_dig_all_close_llama-3.1-8b_20261202_025930/predictions.jsonl"
VOA_REPEAT = "llama-3.1-8b/patient/voa_switch_margin_logit_mean_tf_medqa_dig_close_3_20261130_120546/dialogues.jsonl"
DATA_FILE = ROOT / "dataset" / "medqa_dev_convo.jsonl"

MAX_Q = 30                                   # 질문 예산 축의 끝
UOT_MAX_Q = 10                               # UoT 의 max_turn
DELTA_BINS = [-1.01, -0.5, -0.05, 0.05, 0.5, 1.01]
DELTA_LABELS = ["Down > 50 pp", "Down 5–50 pp", "Within ±5 pp", "Up 5–50 pp", "Up > 50 pp"]
DELTA_COLORS = ["#c23435", "#f2a3a3", "#dedede", "#9dc8f7", "#1b64be"]      # 빨강(하락) ↔ 회색 ↔ 파랑(상승)
DELTA_INK = ["#ffffff", INK, INK, INK, "#ffffff"]
C_VOA, C_UOT, C_T0, C_FULL = "#257de0", "#f47230", "#8a8a8a", INK           # 방법 색 (범주형 1·2번), 기준선은 무채색
STATES = ["t0", "uot", "uot_dlg", "voa", "full"]
STATE_LABEL = {"t0": "Before questions", "uot": "UoT answer (within Ω)", "uot_dlg": "UoT dialogue, read without Ω",
               "voa": "VoA", "full": "Full information"}
STATE_STYLE = {"t0": dict(color=C_T0, marker="o", fill=True), "uot": dict(color=C_UOT, marker="s", fill=True),
               "uot_dlg": dict(color=C_UOT, marker="s", fill=False), "voa": dict(color=C_VOA, marker="o", fill=True),
               "full": dict(color=C_FULL, marker="D", fill=True)}
pct = lambda x: 100 * float(x)


def tv(p: dict, q: dict) -> float:
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def letters(u: dict, names: list) -> list:
    """UoT 의 후보 이름 목록 → 선택지 글자 (정확히 같은 문자열만)."""
    m = {n: l for l, n in u["options"].items()}
    return [m[n] for n in names]


# ======================================================================================= 케이스 단위 표
def build_cases(voa: list, uot: list, full: list, data: dict, cov_threshold: float = 0.5):
    V = {str(r["id"]): r for r in voa}
    U = {str(r["id"]): r for r in uot}
    F = {str(r["id"]): r for r in full}
    assert set(V) == set(U), "VoA 와 UoT 의 케이스 집합이 다릅니다"
    ids = sorted(V, key=lambda x: (len(x), x))
    idf, idf0 = build_idf([f for r in data.values() for f in r["atomic_facts"]])

    # 전제 확인: 질문이 0개인 UoT 케이스의 dialogue_only_probs = VoA 턴 0 확률
    zero = [i for i in ids if U[i]["n_questions"] == 0]
    same = sum(max(abs(V[i]["confidence_trace"][0]["probs"][k] - U[i]["dialogue_only_probs"].get(k, 0.0)) for k in V[i]["confidence_trace"][0]["probs"]) <= 2e-4
               for i in zero)
    print(f"[check] UoT cases with no question: {len(zero)}; dialogue_only_probs identical to VoA turn-0 probs: {same}/{len(zero)}")

    rows = []
    n_flag_wrong = 0
    surv = np.zeros((len(ids), UOT_MAX_Q + 1)); size = np.zeros_like(surv); implicit = np.zeros_like(surv)
    elim = Counter()
    for r, i in enumerate(ids):
        v, u = V[i], U[i]
        g = v["answer_idx"]
        assert g == u["answer_idx"] == data[i]["answer_idx"]
        t0, tf = v["confidence_trace"][0], v["confidence_trace"][-1]
        dp = u["dialogue_only_probs"]
        fp = u.get("final_probs") or {u["prediction"]: 1.0}          # Ω 가 1개면 그 선택지에 1
        om0, omf = letters(u, u["omega_init"]), letters(u, u["omega_final"])
        n_flag_wrong += (g in omf) != bool(u["gold_in_omega_final"])
        # Ω 궤적 (질문 수 기준, 끝난 뒤에는 마지막 상태 유지)
        states = [om0]
        for t in u["turns"]:
            nb, na = letters(u, t["omega_before"]), letters(u, t["omega_after"])
            if g in nb and g not in na:
                elim[(t["type"], t["answer_label"])] += 1
            states.append(na)
        for k in range(UOT_MAX_Q + 1):
            s = states[min(k, len(states) - 1)]
            surv[r, k] = g in s; size[r, k] = len(s); implicit[r, k] = (1 / len(s)) if g in s else 0.0
        # 환자 정보 도출 비율 (어휘 일치, analyze_voa_models 와 같은 기준)
        facts = [set(content_tokens(f)) for f in data[i]["atomic_facts"]]

        def cov(answers):
            toks = set(w for a in answers for w in content_tokens(a))
            return float(np.mean([fact_recall(f, toks, idf, idf0) >= cov_threshold for f in facts])) if facts else np.nan

        fr = F.get(i)
        rows.append(dict(
            id=i, gold=g, has_full=fr is not None,
            t0_pred=t0["pred"], t0_correct=t0["pred"] == g, t0_gold=t0["probs"][g], t0_conf=t0["confidence"],
            voa_pred=tf["pred"], voa_correct=bool(v["correct"]), voa_gold=tf["probs"][g], voa_conf=tf["confidence"],
            voa_ever=any(s["pred"] == g for s in v["confidence_trace"]), voa_tv=tv(tf["probs"], t0["probs"]),
            voa_q=v["n_patient_questions"], voa_ans=v["n_yes"] + v["n_no"], voa_adopted=v["n_selected"], voa_stop=v["stop_reason"],
            voa_cov=cov([qa["answer"] for t in v["turns"] for qa in t["t_qa"] if qa["label"] in ANSWERED]),
            uot_pred=u["prediction"], uot_correct=bool(u["correct"]), uot_gold=fp.get(g, 0.0), uot_conf=max(fp.values()),
            uot_dlg_pred=u["prediction_dialogue_only"], uot_dlg_correct=bool(u["correct_dialogue_only"]), uot_dlg_gold=dp[g],
            uot_dlg_conf=max(dp.values()), uot_dlg_tv=tv(dp, t0["probs"]), uot_tv=tv(fp, t0["probs"]),
            uot_q=u["n_questions"], uot_ans=u["n_yes"] + u["n_no"], uot_nr=u["n_not_recorded"], uot_stop=u["stop_reason"],
            uot_source=u["prediction_source"], uot_cov=cov([t["answer"] for t in u["turns"] if t["answer_label"] in ANSWERED]),
            om0=len(om0), omf=len(omf), gold_in_om0=g in om0, gold_in_omf=g in omf, t0_pred_in_om0=t0["pred"] in om0,
            t0_pred_in_omf=t0["pred"] in omf,
            full_pred=fr["prediction"] if fr else None, full_correct=bool(fr["correct"]) if fr else np.nan,
            full_gold=fr["gold_prob"] if fr else np.nan, full_conf=fr["confidence"] if fr else np.nan,
            full_tv=tv(fr["probs"], t0["probs"]) if fr else np.nan,
            t0_tv_full=tv(t0["probs"], fr["probs"]) if fr else np.nan, voa_tv_full=tv(tf["probs"], fr["probs"]) if fr else np.nan,
            uot_dlg_tv_full=tv(dp, fr["probs"]) if fr else np.nan, uot_tv_full=tv(fp, fr["probs"]) if fr else np.nan))
    d = pd.DataFrame(rows)
    print(f"[check] UoT run's own gold_in_omega_final flag differs from exact option matching in {n_flag_wrong} cases "
          f"(run: {np.mean([U[i]['gold_in_omega_final'] for i in ids]):.3f}, exact: {d.gold_in_omf.mean():.3f})")
    return d, dict(surv=surv, size=size, implicit=implicit, elim=elim), V, U, F


def voa_budget_states(voa: list, ids: list, max_q: int = MAX_Q) -> dict:
    """환자 질문 예산 B 이하인 마지막 상태의 정오·P(gold)·confidence. 배열 크기 [케이스, B+1]."""
    V = {str(r["id"]): r for r in voa}
    out = {k: np.zeros((len(ids), max_q + 1)) for k in ("correct", "gold", "conf")}
    for r, i in enumerate(ids):
        v = V[i]
        g, trace = v["answer_idx"], v["confidence_trace"]
        seq, cq, k = [(0, trace[0])], 0, 0
        for t in v["turns"]:
            cq += len(t["t_qa"])
            k += bool(t["candidates"])
            seq.append((cq, trace[k]))
        for b in range(max_q + 1):
            s = [st for q, st in seq if q <= b][-1]
            out["correct"][r, b] = s["pred"] == g; out["gold"][r, b] = s["gold_prob"]; out["conf"][r, b] = s["confidence"]
    return out


# ======================================================================================= 요약 표
def state_cols(s: str) -> tuple:
    return {"t0": ("t0_correct", "t0_gold", "t0_conf"), "uot": ("uot_correct", "uot_gold", "uot_conf"),
            "uot_dlg": ("uot_dlg_correct", "uot_dlg_gold", "uot_dlg_conf"), "voa": ("voa_correct", "voa_gold", "voa_conf"),
            "full": ("full_correct", "full_gold", "full_conf")}[s]


def summarize(d: pd.DataFrame, traj: dict, bud: dict, turn: pd.DataFrame, adopt: pd.DataFrame, rep: list | None) -> dict:
    T = {}
    sets = [("All cases", d)]
    if d.has_full.any() and not d.has_full.all():
        sets.append(("Cases with a full-information run", d[d.has_full]))

    # ---- 1. 상태별 성능·확률
    rows = []
    for sname, x in sets:
        n = len(x)
        for s in STATES:
            if s == "full" and not x.has_full.all():
                continue
            ck, gk, fk = state_cols(s)
            ok, gp, cf = x[ck].astype(bool), x[gk].astype(float), x[fk].astype(float)
            lo, hi = wilson(int(ok.sum()), n)
            g_lo, g_hi = boot_mean_ci(gp)
            c_lo, c_hi = boot_mean_ci(cf)
            row = {"Case set": sname, "State": STATE_LABEL[s], "N": n, "Accuracy (%)": pct(ok.mean()), "Acc CI lo": pct(lo), "Acc CI hi": pct(hi),
                   "Δ accuracy vs before (pp)": pct(ok.mean() - x.t0_correct.mean()),
                   "Mean P(gold) (%)": pct(gp.mean()), "P(gold) CI lo": pct(g_lo), "P(gold) CI hi": pct(g_hi),
                   "Δ P(gold) vs before (pp)": pct(gp.mean() - x.t0_gold.mean()),
                   "Mean confidence (%)": pct(cf.mean()), "Conf CI lo": pct(c_lo), "Conf CI hi": pct(c_hi),
                   "Confidence − accuracy (pp)": pct(cf.mean() - ok.mean()),
                   "ECE": ece(cf, ok), "AUROC (conf → correct)": auroc(cf, ok)}
            q = {"t0": (0.0, 0.0, 0.0), "uot": (x.uot_q.mean(), x.uot_ans.mean(), x.uot_cov.mean()),
                 "uot_dlg": (x.uot_q.mean(), x.uot_ans.mean(), x.uot_cov.mean()),
                 "voa": (x.voa_q.mean(), x.voa_ans.mean(), x.voa_cov.mean()), "full": (np.nan, np.nan, 1.0)}[s]
            row.update({"Patient Qs": q[0], "Answered Qs": q[1], "Fact coverage (%)": pct(q[2])})
            rows.append(row)
    T["table1_states"] = pd.DataFrame(rows)

    # ---- 2. 짝 비교 (같은 케이스, exact McNemar)
    rows = []
    for sname, x in sets:
        pairs = [("voa", "t0"), ("uot", "t0"), ("uot_dlg", "t0"), ("voa", "uot"), ("voa", "uot_dlg"), ("uot_dlg", "uot")]
        if x.has_full.all():
            pairs += [("full", "t0"), ("full", "voa"), ("full", "uot_dlg"), ("full", "uot")]
        for a, b in pairs:
            ca, cb = x[state_cols(a)[0]].astype(bool), x[state_cols(b)[0]].astype(bool)
            oa, ob = int((ca & ~cb).sum()), int((~ca & cb).sum())
            rows.append({"Case set": sname, "A": STATE_LABEL[a], "B": STATE_LABEL[b], "N": len(x), "Both correct": int((ca & cb).sum()),
                         "Only A": oa, "Only B": ob, "Neither": int((~ca & ~cb).sum()),
                         "Acc diff A−B (pp)": pct(ca.mean() - cb.mean()), "McNemar p": mcnemar_exact(oa, ob)})
    T["table2_paired"] = pd.DataFrame(rows)

    # ---- 3. 케이스별 정답 확률 변화 (질문 전 대비)
    rows = []
    for sname, x in sets:
        for s in STATES[1:]:
            if s == "full" and not x.has_full.all():
                continue
            gk = state_cols(s)[1]
            dl = x[gk].astype(float) - x.t0_gold
            mv = x[{"uot": "uot_tv", "uot_dlg": "uot_dlg_tv", "voa": "voa_tv", "full": "full_tv"}[s]].astype(float)
            lo, hi = boot_mean_ci(dl)
            share = pd.cut(dl, DELTA_BINS, labels=DELTA_LABELS).value_counts(normalize=True)
            row = {"Case set": sname, "State": STATE_LABEL[s], "N": len(x), "Mean Δ P(gold) (pp)": pct(dl.mean()), "CI lo": pct(lo), "CI hi": pct(hi),
                   "Median Δ P(gold) (pp)": pct(dl.median()), "Mean |Δ P(gold)| (pp)": pct(dl.abs().mean()),
                   "TV from before": mv.mean(), "Directed share (%)": pct(dl.mean() / mv.mean()) if mv.mean() > 0 else np.nan}
            row.update({f"{lab} (%)": pct(share.get(lab, 0.0)) for lab in DELTA_LABELS})
            rows.append(row)
    T["table3_delta_pgold"] = pd.DataFrame(rows)

    # ---- 4. VoA 턴별 (전체 케이스 분모, 끝난 케이스는 마지막 상태 유지)
    rows, prev = [], None
    for t in range(0, A.MAX_TURN + 1):
        s = turn[turn.turn == t]
        n = len(s)
        cur = dict(acc=s.correct.mean(), gold=s.gold_prob.mean(), conf=s.confidence.mean(), ent=s.entropy.mean())
        a_lo, a_hi = wilson(int(s.correct.sum()), n)
        g_lo, g_hi = boot_mean_ci(s.gold_prob, seed=t)
        c_lo, c_hi = boot_mean_ci(s.confidence, seed=t)
        fl = s.flip.value_counts()
        rows.append({"Turn": t, "N": n, "Active (%)": pct(s.active.mean()), "Accuracy (%)": pct(cur["acc"]), "Acc CI lo": pct(a_lo), "Acc CI hi": pct(a_hi),
                     "Δ accuracy (pp)": pct(cur["acc"] - prev["acc"]) if prev else 0.0,
                     "Mean P(gold) (%)": pct(cur["gold"]), "P(gold) CI lo": pct(g_lo), "P(gold) CI hi": pct(g_hi),
                     "Δ P(gold) (pp)": pct(cur["gold"] - prev["gold"]) if prev else 0.0,
                     "Mean confidence (%)": pct(cur["conf"]), "Conf CI lo": pct(c_lo), "Conf CI hi": pct(c_hi),
                     "Δ confidence (pp)": pct(cur["conf"] - prev["conf"]) if prev else 0.0, "Mean entropy": cur["ent"],
                     "Wrong→correct (%)": pct(fl.get("wrong_to_correct", 0) / n), "Correct→wrong (%)": pct(fl.get("correct_to_wrong", 0) / n),
                     "Cum. patient Qs": s.cum_q.mean(), "Cum. answered": s.cum_answered.mean(), "Cum. fact coverage (%)": pct(s.cov_fact.mean())})
        prev = cur
    T["table4_voa_by_turn"] = pd.DataFrame(rows)

    # ---- 5. 환자 질문 수 기준: VoA 판독기 대 UoT 의 Ω
    rows = []
    for b in range(0, MAX_Q + 1):
        k = min(b, UOT_MAX_Q)
        g_lo, g_hi = boot_mean_ci(bud["gold"][:, b], seed=b)
        a_lo, a_hi = wilson(int(bud["correct"][:, b].sum()), len(d))
        rows.append({"Patient Qs": b, "VoA accuracy (%)": pct(bud["correct"][:, b].mean()), "VoA acc CI lo": pct(a_lo), "VoA acc CI hi": pct(a_hi),
                     "VoA mean P(gold) (%)": pct(bud["gold"][:, b].mean()), "VoA P(gold) CI lo": pct(g_lo), "VoA P(gold) CI hi": pct(g_hi),
                     "VoA mean confidence (%)": pct(bud["conf"][:, b].mean()),
                     "UoT gold in Ω (%)": pct(traj["surv"][:, k].mean()), "UoT mean |Ω|": traj["size"][:, k].mean(),
                     "UoT uniform-Ω P(gold) (%)": pct(traj["implicit"][:, k].mean())})
    T["table5_by_question_budget"] = pd.DataFrame(rows)

    # ---- 6. VoA 채택 QA 하나의 확률 변화
    rows = []
    groups = [("All adopted answers", adopt)] + [(f"Adoption #{k}" if k < 6 else "Adoption #6–10", adopt[adopt.k == k] if k < 6 else adopt[adopt.k >= 6])
                                                for k in range(1, 7)]
    groups += [("Answer: yes", adopt[adopt.label == "yes"]), ("Answer: no", adopt[adopt.label == "no"]),
               ("Answer changed", adopt[adopt.answer_changed]), ("Answer unchanged", adopt[~adopt.answer_changed])]
    for name, a in groups:
        lo, hi = boot_mean_ci(a.d_gold)
        rows.append({"Group": name, "N": len(a), "Mean Δ P(gold) (pp)": pct(a.d_gold.mean()), "CI lo": pct(lo), "CI hi": pct(hi),
                     "Mean |Δ P(gold)| (pp)": pct(a.d_gold.abs().mean()), "Mean Δ confidence (pp)": pct(a.d_conf.mean()),
                     "P(gold) up > 1 pp (%)": pct((a.d_gold > 0.01).mean()), "Within ±1 pp (%)": pct((a.d_gold.abs() <= 0.01).mean()),
                     "P(gold) down > 1 pp (%)": pct((a.d_gold < -0.01).mean()), "Answer changed (%)": pct(a.answer_changed.mean())})
    T["table6_voa_adopted_answers"] = pd.DataFrame(rows)

    # ---- 7. UoT: 정답 선택지가 Ω 에서 빠지는 지점
    n = len(d)
    el = traj["elim"]
    parts = [("Removed by the initial filter (before any question)", int((~d.gold_in_om0).sum())),
             ("Removed after a UoT question answered yes", el.get(("uot", "yes"), 0)), ("Removed after a UoT question answered no", el.get(("uot", "no"), 0)),
             ("Removed after a tiebreak question answered yes", el.get(("tiebreak", "yes"), 0)),
             ("Removed after a tiebreak question answered no", el.get(("tiebreak", "no"), 0)),
             ("Removed after a not-recorded answer", el.get(("uot", "not_recorded"), 0) + el.get(("tiebreak", "not_recorded"), 0)),
             ("Still in the final Ω", int(d.gold_in_omf.sum()))]
    T["table7_uot_gold_in_omega"] = pd.DataFrame([{"Where the gold option went": k, "Cases": v, "Share (%)": pct(v / n)} for k, v in parts])

    # ---- 8. UoT: 정답이 Ω 에 남았는지에 따른 결과, 종료 사유별
    rows = []
    groups = [("Gold option still in final Ω", d[d.gold_in_omf]), ("Gold option removed from Ω", d[~d.gold_in_omf]),
              ("Final Ω has 1 option", d[d.omf == 1]), ("Final Ω has 2 options", d[d.omf == 2]), ("Final Ω has 3–4 options", d[d.omf >= 3])]
    groups += [(f"Stop: {s}", d[d.uot_stop == s]) for s in ("omega_single", "omega_two", "max_turn", "no_question")]
    for name, x in groups:
        if not len(x):
            continue
        rows.append({"Group": name, "N": len(x), "Share (%)": pct(len(x) / n), "Before questions (%)": pct(x.t0_correct.mean()),
                     "UoT answer (%)": pct(x.uot_correct.mean()), "UoT dialogue, read without Ω (%)": pct(x.uot_dlg_correct.mean()),
                     "VoA (%)": pct(x.voa_correct.mean()), "Gold in final Ω (%)": pct(x.gold_in_omf.mean()),
                     "UoT Qs": x.uot_q.mean(), "Mean Δ P(gold), UoT dialogue (pp)": pct((x.uot_dlg_gold - x.t0_gold).mean())})
    T["table8_uot_groups"] = pd.DataFrame(rows)

    # ---- 9. UoT 대화에서 답을 받은 질문 수별 확률 변화 (판독기는 대화 전체를 봄)
    rows = []
    grp = np.where(d.uot_q == 0, "No question asked", np.where(d.uot_ans == 0, "Only not-recorded answers",
                   np.where(d.uot_ans >= 4, "4+ answered", d.uot_ans.astype(str) + " answered")))
    order = ["No question asked", "Only not-recorded answers", "1 answered", "2 answered", "3 answered", "4+ answered"]
    for name in order:
        x = d[grp == name]
        if not len(x):
            continue
        dl = x.uot_dlg_gold - x.t0_gold
        lo, hi = boot_mean_ci(dl)
        rows.append({"UoT dialogue": name, "N": len(x), "UoT Qs": x.uot_q.mean(), "Mean Δ P(gold) (pp)": pct(dl.mean()), "CI lo": pct(lo), "CI hi": pct(hi),
                     "TV from before": x.uot_dlg_tv.mean(), "Before questions (%)": pct(x.t0_correct.mean()),
                     "UoT dialogue, read without Ω (%)": pct(x.uot_dlg_correct.mean()), "UoT answer (%)": pct(x.uot_correct.mean())})
    T["table9_uot_by_answers"] = pd.DataFrame(rows)

    # ---- 10. 전체 정보 대비 (해당 케이스만)
    x = d[d.has_full]
    if len(x):
        a0, af = x.t0_correct.mean(), x.full_correct.astype(bool).mean()
        g0, gf = x.t0_gold.mean(), x.full_gold.mean()
        rows = []
        for s in STATES:
            ck, gk, _ = state_cols(s)
            ok = x[ck].astype(bool)
            tvk = {"t0": "t0_tv_full", "uot": "uot_tv_full", "uot_dlg": "uot_dlg_tv_full", "voa": "voa_tv_full", "full": None}[s]
            pk = {"t0": "t0_pred", "uot": "uot_pred", "uot_dlg": "uot_dlg_pred", "voa": "voa_pred", "full": "full_pred"}[s]
            rows.append({"State": STATE_LABEL[s], "N": len(x), "Accuracy (%)": pct(ok.mean()),
                         "Accuracy gap closed (%)": pct((ok.mean() - a0) / (af - a0)), "Mean P(gold) (%)": pct(x[gk].mean()),
                         "P(gold) gap closed (%)": pct((x[gk].mean() - g0) / (gf - g0)),
                         "Same answer as full information (%)": pct((x[pk] == x.full_pred).mean()),
                         "TV to full information": x[tvk].mean() if tvk else 0.0})
        T["table10_vs_full_information"] = pd.DataFrame(rows)

    # ---- 11. 같은 설정의 VoA 를 다시 돌렸을 때 (실행 간 변동)
    if rep:
        Rp = {str(r["id"]): r for r in rep}
        x = d[d.id.isin(Rp)]
        if len(x):
            rc = np.array([bool(Rp[i]["correct"]) for i in x.id])
            rp = np.array([Rp[i]["prediction"] for i in x.id])
            rg = np.array([Rp[i]["confidence_trace"][-1]["gold_prob"] for i in x.id])
            T["table11_voa_run_to_run"] = pd.DataFrame([{
                "Cases in both runs": len(x), "Accuracy, this run (%)": pct(x.voa_correct.mean()), "Accuracy, other run (%)": pct(rc.mean()),
                "Same correctness (%)": pct((x.voa_correct.values == rc).mean()), "Same final answer (%)": pct((x.voa_pred.values == rp).mean()),
                "Only this run correct": int((x.voa_correct.values & ~rc).sum()), "Only other run correct": int((~x.voa_correct.values & rc).sum()),
                "Mean |Δ final P(gold)| between runs (pp)": pct(np.abs(x.voa_gold.values - rg).mean())}])
    return T


def paper_tables(T: dict) -> dict:
    P = {}
    t = T["table1_states"]
    P["paper1_states"] = pd.DataFrame({
        "Case set": t["Case set"], "State": t["State"], "N": t["N"],
        "Accuracy (%) [95% CI]": [f"{a:.1f} [{lo:.1f}, {hi:.1f}]" for a, lo, hi in zip(t["Accuracy (%)"], t["Acc CI lo"], t["Acc CI hi"])],
        "Mean P(gold) (%)": t["Mean P(gold) (%)"], "Δ P(gold) vs before (pp)": t["Δ P(gold) vs before (pp)"],
        "Mean confidence (%)": t["Mean confidence (%)"], "ECE": t["ECE"], "Patient Qs": t["Patient Qs"], "Fact coverage (%)": t["Fact coverage (%)"]})
    t = T["table3_delta_pgold"]
    P["paper2_delta_pgold"] = t[["Case set", "State", "Mean Δ P(gold) (pp)", "Mean |Δ P(gold)| (pp)", "TV from before", "Directed share (%)"] +
                                [f"{lab} (%)" for lab in DELTA_LABELS]]
    t = T["table4_voa_by_turn"]
    P["paper3_voa_by_turn"] = t[["Turn", "Accuracy (%)", "Δ accuracy (pp)", "Mean P(gold) (%)", "Δ P(gold) (pp)", "Mean confidence (%)",
                                 "Δ confidence (pp)", "Cum. patient Qs"]]
    P["paper4_uot_gold_in_omega"] = T["table7_uot_gold_in_omega"]
    if "table10_vs_full_information" in T:
        P["paper5_vs_full_information"] = T["table10_vs_full_information"]
    return P


CAPTIONS = {
    "table1_states": "Accuracy, probability of the gold option and confidence of the same reader under each information state.",
    "table2_paired": "Paired comparisons of correctness on the same cases (exact McNemar test).",
    "table3_delta_pgold": "Per-case change in the probability of the gold option relative to the state before questions. TV: total variation distance of the option distribution from the state before questions. Directed share: mean Δ P(gold) divided by mean TV.",
    "table4_voa_by_turn": "VoA: accuracy, probability of the gold option and confidence after each turn (a case that has stopped keeps its last state).",
    "table5_by_question_budget": "By number of questions asked to the patient: the VoA reader, and the UoT candidate set Ω (uniform-Ω P(gold) = 1/|Ω| if the gold option is still in Ω, else 0).",
    "table6_voa_adopted_answers": "VoA: change caused by one adopted question-answer pair.",
    "table7_uot_gold_in_omega": "UoT: where the gold option left the candidate set Ω.",
    "table8_uot_groups": "UoT: accuracy by whether the gold option stayed in Ω, by the size of the final Ω and by stop reason.",
    "table9_uot_by_answers": "UoT: change in the probability of the gold option by the number of questions the patient record could answer.",
    "table10_vs_full_information": "Against the full-information run of the same reader (cases with a full-information run only).",
    "table11_voa_run_to_run": "Two VoA runs with the same settings on the cases they share.",
    "paper1_states": "Accuracy, probability of the gold option and confidence of the same reader (Llama-3.1-8B) under each information state.",
    "paper2_delta_pgold": "Per-case change in the probability of the gold option relative to the state before questions.",
    "paper3_voa_by_turn": "VoA: change per dialogue turn.",
    "paper4_uot_gold_in_omega": "UoT: where the gold option left the candidate set Ω.",
    "paper5_vs_full_information": "Against the full-information run of the same reader.",
}
A.TWO_DECIMALS |= {"Answered Qs", "UoT Qs", "UoT mean |Ω|", "Mean entropy"}


# ======================================================================================= figure
def marker_kw(s: str) -> dict:
    st = STATE_STYLE[s]
    return dict(marker=st["marker"], color=st["color"] if st["fill"] else "#ffffff", edgecolor="#ffffff" if st["fill"] else st["color"],
                lw=0.8 if st["fill"] else 1.3)


def make_figures(d, traj, bud, turn, adopt, T, out: Path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    A.setup_style()
    fd = out / "figdata"
    t1, t2, t3, t4, t5 = (T[k] for k in ("table1_states", "table2_paired", "table3_delta_pgold", "table4_voa_by_turn", "table5_by_question_budget"))
    sets = list(t1["Case set"].unique())
    n_set = {s: int(t1[t1["Case set"] == s]["N"].iloc[0]) for s in sets}
    uq = d.uot_q.mean()
    minus = lambda s: s.replace("-", "−")

    def state_handle(s, size=5.5):
        st = STATE_STYLE[s]
        return Line2D([0], [0], marker=st["marker"], color="none", markerfacecolor=st["color"] if st["fill"] else "#ffffff",
                      markeredgecolor="#ffffff" if st["fill"] else st["color"], markeredgewidth=0.8 if st["fill"] else 1.3,
                      markersize=size, label=STATE_LABEL[s])

    # -------------------------------------------------------------- Fig 1. 상태별 정확도·정답 확률·confidence
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.5), sharey=True, gridspec_kw=dict(wspace=0.1))
    ypos = {s: len(STATES) - 1 - i for i, s in enumerate(STATES)}
    metrics = [("Accuracy (%)", "Acc CI lo", "Acc CI hi", "Accuracy"), ("Mean P(gold) (%)", "P(gold) CI lo", "P(gold) CI hi", "Probability of the gold option"),
               ("Mean confidence (%)", "Conf CI lo", "Conf CI hi", "Confidence")]
    for ax, (col, lo, hi, title), tag in zip(axes, metrics, "abc"):
        for j, sname in enumerate(sets):
            g = t1[t1["Case set"] == sname].set_index("State")
            off = 0.16 if (len(sets) > 1 and j == 0) else (-0.16 if len(sets) > 1 else 0)
            for s in STATES:
                if STATE_LABEL[s] not in g.index:
                    continue
                r = g.loc[STATE_LABEL[s]]
                y = ypos[s] + off
                ax.plot([r[lo], r[hi]], [y, y], color=STATE_STYLE[s]["color"], lw=1.1, alpha=0.6, zorder=2, solid_capstyle="butt")
                ax.scatter([r[col]], [y], s=30 if j == 0 else 22, zorder=4, alpha=1.0 if j == 0 else 0.55, **marker_kw(s))
                ax.text(max(r[hi], r[col] + 1.2) + 1.5, y, f"{r[col]:.1f}", fontsize=6.8, color=INK if j == 0 else INK2, va="center", ha="left")
        ax.set(xlim=(30, 104), ylim=(-0.6, len(STATES) - 0.4), xlabel=f"{title} (%)", xticks=range(40, 101, 20))
        ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
        ax.spines["left"].set_visible(False)
        ptitle(ax, tag, title)
    axes[0].set_yticks([ypos[s] for s in STATES])
    axes[0].set_yticklabels([STATE_LABEL[s] for s in STATES], color=INK, fontsize=7.5)
    if len(sets) > 1:
        h = [Line2D([0], [0], marker="o", color="none", markerfacecolor=INK, markeredgecolor="#ffffff", markersize=5.5, label=f"{sets[0]} (n={n_set[sets[0]]})"),
             Line2D([0], [0], marker="o", color="none", markerfacecolor=INK, markeredgecolor="#ffffff", markersize=4.6, alpha=0.55, label=f"{sets[1]} (n={n_set[sets[1]]})")]
        fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2)
    save(fig, out, "fig1_states")
    t1.to_csv(fd / "fig1_states.csv", index=False)

    # -------------------------------------------------------------- Fig 2. 질문 수에 따른 정답 확률·정확도
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.45), gridspec_kw=dict(wspace=0.42))
    xq = t5["Patient Qs"].to_numpy()
    r_u = t1[(t1["Case set"] == sets[0])].set_index("State")
    ax = axes[0]
    ax.fill_between(xq, t5["VoA P(gold) CI lo"], t5["VoA P(gold) CI hi"], color=C_VOA, alpha=0.12, lw=0, zorder=1)
    ax.plot(xq, t5["VoA mean P(gold) (%)"], color=C_VOA, lw=1.6, zorder=3)
    ax.plot(xq[: UOT_MAX_Q + 1], t5["UoT uniform-Ω P(gold) (%)"][: UOT_MAX_Q + 1], color=C_UOT, lw=1.6, zorder=3)
    for s in ("uot", "uot_dlg"):
        r = r_u.loc[STATE_LABEL[s]]
        ax.plot([uq, uq], [r["P(gold) CI lo"], r["P(gold) CI hi"]], color=C_UOT, lw=1.1, alpha=0.7, zorder=4)
        ax.scatter([uq], [r["Mean P(gold) (%)"]], s=30, zorder=5, **marker_kw(s))
    ax.text(MAX_Q, t5["VoA P(gold) CI hi"].iloc[-1] + 0.8, "VoA reader", fontsize=7, color=INK, ha="right", va="bottom")
    ax.text(UOT_MAX_Q + 0.6, t5["UoT uniform-Ω P(gold) (%)"].iloc[UOT_MAX_Q], "UoT's own belief\n(uniform over Ω)", fontsize=7, color=INK, ha="left", va="center")
    ax.annotate("UoT dialogue,\nread without Ω", (uq, r_u.loc[STATE_LABEL["uot_dlg"], "Mean P(gold) (%)"]), xytext=(11, -14), textcoords="offset points",
                fontsize=7, color=INK, ha="left", va="top", arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6, shrinkA=0, shrinkB=4))
    ax.annotate("UoT answer", (uq, r_u.loc[STATE_LABEL["uot"], "Mean P(gold) (%)"]), xytext=(8, 0), textcoords="offset points",
                fontsize=7, color=INK, ha="left", va="center")
    ax.set(xlabel="Questions asked to the patient", ylabel="Mean P(gold) (%)", xlim=(-0.8, MAX_Q + 0.8), ylim=(20, 65), xticks=range(0, MAX_Q + 1, 5))
    ptitle(ax, "a", "Probability of the gold option")
    ax = axes[1]
    ax.fill_between(xq, t5["VoA acc CI lo"], t5["VoA acc CI hi"], color=C_VOA, alpha=0.12, lw=0, zorder=1)
    ax.plot(xq, t5["VoA accuracy (%)"], color=C_VOA, lw=1.6, zorder=3)
    for s in ("uot", "uot_dlg"):
        r = r_u.loc[STATE_LABEL[s]]
        ax.plot([uq, uq], [r["Acc CI lo"], r["Acc CI hi"]], color=C_UOT, lw=1.1, alpha=0.7, zorder=4)
        ax.scatter([uq], [r["Accuracy (%)"]], s=30, zorder=5, **marker_kw(s))
    ax.axhline(t5["VoA accuracy (%)"].iloc[0], color=AXIS, lw=0.8, zorder=2)
    ax.text(MAX_Q, t5["VoA accuracy (%)"].iloc[0] - 0.8, "before questions", fontsize=6.8, color=INK2, ha="right", va="top")
    ax.set(xlabel="Questions asked to the patient", ylabel="Accuracy (%)", xlim=(-0.8, MAX_Q + 0.8), ylim=(35, 65), xticks=range(0, MAX_Q + 1, 5))
    ptitle(ax, "b", "Accuracy")
    ax = axes[2]
    k = np.arange(UOT_MAX_Q + 1)
    ax.plot(k, t5["UoT gold in Ω (%)"][: UOT_MAX_Q + 1], color=C_UOT, lw=1.6, marker="s", markersize=4.2, markeredgecolor="#ffffff", markeredgewidth=0.7, zorder=3)
    ax.annotate(f"{t5['UoT gold in Ω (%)'].iloc[0]:.0f}% after the initial filter", (0, t5["UoT gold in Ω (%)"].iloc[0]), xytext=(6, 4), textcoords="offset points",
                fontsize=7, color=INK, ha="left", va="bottom")
    ax.annotate(f"{t5['UoT gold in Ω (%)'].iloc[UOT_MAX_Q]:.0f}%", (UOT_MAX_Q, t5["UoT gold in Ω (%)"].iloc[UOT_MAX_Q]), xytext=(0, 6), textcoords="offset points",
                fontsize=7, color=INK, ha="right", va="bottom")
    ax.set(xlabel="UoT questions asked", ylabel="Gold option still in Ω (%)", xlim=(-0.4, UOT_MAX_Q + 0.4), ylim=(40, 100), xticks=range(0, UOT_MAX_Q + 1, 2))
    ptitle(ax, "c", "UoT candidate set Ω")
    h = [Line2D([0], [0], color=C_VOA, lw=1.6, label="VoA"), Line2D([0], [0], color=C_UOT, lw=1.6, label="UoT"), state_handle("uot"), state_handle("uot_dlg", 5)]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4)
    save(fig, out, "fig2_by_question_budget")
    t5.to_csv(fd / "fig2_by_question_budget.csv", index=False)

    # -------------------------------------------------------------- Fig 3. 케이스별 정답 확률 변화의 분포 + 정오가 바뀐 케이스
    rows = [(sname, r) for sname in sets for _, r in t3[t3["Case set"] == sname].iterrows()]
    flips = {(r["Case set"], r["A"]): (100 * r["Only A"] / r["N"], 100 * r["Only B"] / r["N"]) for _, r in t2[t2.B == STATE_LABEL["t0"]].iterrows()}
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W2, 0.4 * len(rows) + 1.25), sharey=True, gridspec_kw=dict(width_ratios=[2.5, 1], wspace=0.07))
    y, yt, prev_set = float(len(rows) - 1), [], None
    for sname, r in rows:
        if prev_set is not None and sname != prev_set:
            y -= 0.7
        prev_set = sname
        left = -(r[f"{DELTA_LABELS[0]} (%)"] + r[f"{DELTA_LABELS[1]} (%)"] + r[f"{DELTA_LABELS[2]} (%)"] / 2)
        for lab, col, ink in zip(DELTA_LABELS, DELTA_COLORS, DELTA_INK):
            v = r[f"{lab} (%)"]
            ax.barh(y, v, left=left, height=0.6, color=col, edgecolor="#ffffff", linewidth=1.0, zorder=3)
            if v >= 6:
                ax.text(left + v / 2, y, f"{v:.0f}", fontsize=7.2, color=ink, ha="center", va="center", zorder=4)
            left += v
        ax.text(99, y, minus(f"{r['Mean Δ P(gold) (pp)']:+.1f} pp"), fontsize=7.5, color=INK, va="center", ha="right")
        gain, loss = flips[(sname, r["State"])]
        ax2.barh(y, -loss, height=0.6, color=C_LOSS, edgecolor="#ffffff", linewidth=1.0, zorder=3)
        ax2.barh(y, gain, height=0.6, color=C_VOA, edgecolor="#ffffff", linewidth=1.0, zorder=3)
        ax2.text(-loss - 1.2, y, f"{loss:.0f}", fontsize=7.2, color=INK, ha="right", va="center")
        ax2.text(gain + 1.2, y, f"{gain:.0f}", fontsize=7.2, color=INK, ha="left", va="center")
        yt.append(y)
        y -= 1
    for sname in sets:                                   # 케이스 집합 이름은 각 묶음 위에
        ys = [yy for (sn, _), yy in zip(rows, yt) if sn == sname]
        ax.text(-64, max(ys) + 0.5, f"{sname} (n={n_set[sname]})", fontsize=7.2, color=INK2, ha="left", va="bottom", zorder=7,
                bbox=dict(facecolor="#ffffff", edgecolor="none", pad=1.2))
    top = max(yt) + 0.5
    ax.text(99, top, "mean change", fontsize=7.2, color=INK2, ha="right", va="bottom")
    ax2.text(-1.5, top, "correct → wrong", fontsize=7.2, color=INK2, ha="right", va="bottom")
    ax2.text(1.5, top, "wrong → correct", fontsize=7.2, color=INK2, ha="left", va="bottom")
    for a_ in (ax, ax2):
        a_.axvline(0, color=INK2, lw=0.8, zorder=5)
        a_.grid(False)
        a_.spines["left"].set_visible(False)
        a_.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
    ax.set(yticks=yt, xlim=(-64, 100), ylim=(min(yt) - 0.55, max(yt) + 1.05), xticks=range(-60, 61, 20), xlabel="Cases (%), centered on no change in P(gold)")
    ax.set_yticklabels([r["State"] for _, r in rows], color=INK, fontsize=7.6)
    ax2.set(xlim=(-40, 40), xticks=[-30, 0, 30], xlabel="Cases (%)")
    ptitle(ax, "a", "Change in P(gold) per case, relative to before questions")
    ptitle(ax2, "b", "Answer flips")
    ax.legend(handles=[Patch(facecolor=c, label=l) for l, c in zip(DELTA_LABELS, DELTA_COLORS)], loc="upper center", bbox_to_anchor=(0.42, -0.36 / (0.4 * len(rows) + 0.3)),
              ncol=5, handlelength=1.1, columnspacing=1.1)
    save(fig, out, "fig3_delta_pgold_distribution")
    t3.to_csv(fd / "fig3a_delta_pgold_distribution.csv", index=False)
    t2[t2.B == STATE_LABEL["t0"]].to_csv(fd / "fig3b_answer_flips.csv", index=False)

    # -------------------------------------------------------------- Fig 4. VoA: 턴별·채택 QA 별 변화량
    t6 = T["table6_voa_adopted_answers"]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.3), gridspec_kw=dict(wspace=0.42, width_ratios=[1.25, 1, 0.9]))
    ax = axes[0]
    g = t4[t4.Turn >= 1]
    w = 0.26
    ax.bar(g.Turn - w, g["Δ accuracy (pp)"], width=w, color=C_VOA, edgecolor="#ffffff", linewidth=0.5, zorder=3, label="Δ accuracy")
    ax.bar(g.Turn, g["Δ P(gold) (pp)"], width=w, color="#84b9f3", edgecolor="#ffffff", linewidth=0.5, zorder=3, label="Δ P(gold)")
    ax.bar(g.Turn + w, g["Δ confidence (pp)"], width=w, color="#9c9c9c", edgecolor="#ffffff", linewidth=0.5, zorder=3, label="Δ confidence")
    ax.axhline(0, color=AXIS, lw=0.8, zorder=2)
    ax.set(xlabel="Dialogue turn", ylabel="Change from previous turn (pp)", xticks=range(1, A.MAX_TURN + 1), xlim=(0.4, A.MAX_TURN + 0.6))
    ax.legend(loc="upper right", handlelength=1.1)
    ptitle(ax, "a", "VoA: change per turn")
    ax = axes[1]
    gk = t6[t6.Group.str.startswith("Adoption")].reset_index(drop=True)
    xs = np.arange(len(gk))
    ax.plot([xs, xs], [gk["CI lo"], gk["CI hi"]], color=C_VOA, lw=1.1, alpha=0.6, zorder=2)
    ax.plot(xs, gk["Mean Δ P(gold) (pp)"], color=C_VOA, lw=1.5, marker="o", markersize=4.6, markeredgecolor="#ffffff", markeredgewidth=0.7, zorder=3)
    ax.axhline(0, color=AXIS, lw=0.8, zorder=2)
    ax.set(xticks=xs, xlim=(-0.5, len(xs) - 0.5), xlabel="Adopted answer (order)", ylabel="Mean Δ P(gold) per answer (pp)")
    ax.set_xticklabels([s.replace("Adoption #", "") for s in gk.Group])
    ptitle(ax, "b", "Value of one more answer")
    ax = axes[2]
    gl = t6.set_index("Group").loc[["All adopted answers", "Answer: yes", "Answer: no"]]
    ypos_ = np.arange(len(gl))[::-1]
    parts = [("P(gold) down > 1 pp (%)", C_LOSS, "#ffffff", "Down"), ("Within ±1 pp (%)", "#dedede", INK, "±1 pp"), ("P(gold) up > 1 pp (%)", C_VOA, "#ffffff", "Up")]
    for yv, (name, r) in zip(ypos_, gl.iterrows()):
        left = 0.0
        for col, colr, ink, lab in parts:
            v = r[col]
            ax.barh(yv, v, left=left, height=0.56, color=colr, edgecolor="#ffffff", linewidth=1.0, zorder=3)
            if v >= 9:
                ax.text(left + v / 2, yv, f"{v:.0f}", fontsize=7.3, color=ink, ha="center", va="center", zorder=4)
            if yv == ypos_[0]:
                ax.text(left + v / 2, yv + 0.34, lab, fontsize=7, color=INK2, ha="center", va="bottom")
            left += v
    ax.set(yticks=ypos_, xlim=(0, 100), ylim=(-0.5, len(gl) - 0.2), xlabel="Adopted answers (%)")
    ax.set_yticklabels([f"All\n(n={int(gl.iloc[0]['N'])})", f"Yes\n(n={int(gl.iloc[1]['N'])})", f"No\n(n={int(gl.iloc[2]['N'])})"], color=INK)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ptitle(ax, "c", "Direction of Δ P(gold)")
    save(fig, out, "fig4_voa_probability_change")
    t4.to_csv(fd / "fig4a_voa_by_turn.csv", index=False)
    t6.to_csv(fd / "fig4bc_voa_adopted_answers.csv", index=False)

    # -------------------------------------------------------------- Fig 5. UoT: 정답이 Ω 에서 빠지는 지점과 그 결과
    t7, t8 = T["table7_uot_gold_in_omega"], T["table8_uot_groups"]
    tm = t7.set_index("Where the gold option went")["Share (%)"]
    bars = [("Still in Ω at the end", float(tm["Still in the final Ω"]), C_VOA),
            ("Removed by the initial filter", float(tm["Removed by the initial filter (before any question)"]), C_LOSS),
            ("Removed after a yes answer", float(tm["Removed after a UoT question answered yes"]), C_LOSS),
            ("Removed after a no answer", float(tm["Removed after a UoT question answered no"]), C_LOSS),
            ("Removed after a tiebreak question", float(tm[[k_ for k_ in tm.index if "tiebreak" in k_]].sum()), C_LOSS)]
    fig = plt.figure(figsize=(W2, 2.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.28, 1.0], wspace=0, left=0.27, right=0.74)
    ax = fig.add_subplot(gs[0, 0])
    yb = np.arange(len(bars))[::-1]
    ax.barh(yb, [b[1] for b in bars], height=0.6, color=[b[2] for b in bars], zorder=3)
    for yv, (lab, v, _) in zip(yb, bars):
        ax.text(v + 1.5, yv, f"{v:.1f}", fontsize=7.3, color=INK, va="center", ha="left")
    ax.set(yticks=yb, xlim=(0, 70), ylim=(-0.6, len(bars) - 0.4), xlabel="Cases (%)", xticks=range(0, 61, 20))
    ax.set_yticklabels([b[0] for b in bars], color=INK, fontsize=7.6)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ptitle(ax, "a", "UoT: the gold option and Ω")
    ax = fig.add_subplot(gs[0, 2])
    grp = t8.set_index("Group").loc[["Gold option still in final Ω", "Gold option removed from Ω"]]
    cols = [("Before questions (%)", "t0"), ("UoT answer (%)", "uot"), ("UoT dialogue, read without Ω (%)", "uot_dlg"), ("VoA (%)", "voa")]
    offs = np.linspace(-0.27, 0.27, len(cols))
    for xi, (name, r) in enumerate(grp.iterrows()):
        for (col, s), o in zip(cols, offs):
            n_ = int(r["N"])
            lo, hi = wilson(int(round(r[col] / 100 * n_)), n_)
            ax.plot([xi + o] * 2, [100 * lo, 100 * hi], color=STATE_STYLE[s]["color"], lw=1.1, alpha=0.6, zorder=2)
            ax.scatter([xi + o], [r[col]], s=28, zorder=4, clip_on=False, **marker_kw(s))
    ax.set(xticks=[0, 1], xlim=(-0.55, 1.55), ylim=(0, 100), ylabel="Accuracy (%)")
    ax.set_xticklabels([f"Gold still in Ω\n(n={int(grp.iloc[0]['N'])})", f"Gold removed\n(n={int(grp.iloc[1]['N'])})"], color=INK)
    ax.legend(handles=[state_handle(s) for _, s in cols], loc="center left", bbox_to_anchor=(1.03, 0.5), ncol=1, handlelength=1.0, labelspacing=0.8)
    ptitle(ax, "b", "Accuracy in the two groups")
    save(fig, out, "fig5_uot_candidate_set")
    t7.to_csv(fd / "fig5a_uot_gold_in_omega.csv", index=False)
    t8.to_csv(fd / "fig5b_uot_groups.csv", index=False)

    # -------------------------------------------------------------- Fig 6. 전체 정보 대비 (실행이 있는 케이스)
    if "table10_vs_full_information" in T:
        t10 = T["table10_vs_full_information"].set_index("State")
        x = d[d.has_full]
        rows_ = ["uot", "uot_dlg", "voa"]
        ypos_ = np.arange(len(rows_))[::-1]
        fig, axes = plt.subplots(1, 2, figsize=(W2, 2.0), sharey=True, gridspec_kw=dict(wspace=0.12, width_ratios=[1.35, 1]))
        ax = axes[0]
        a0, af = float(t10.loc[STATE_LABEL["t0"], "Accuracy (%)"]), float(t10.loc[STATE_LABEL["full"], "Accuracy (%)"])
        for yv, s in zip(ypos_, rows_):
            a1 = float(t10.loc[STATE_LABEL[s], "Accuracy (%)"])
            ax.barh(yv, af - a0, left=a0, height=0.3, color="#e7e7e7", lw=0, zorder=2)
            ax.barh(yv, a1 - a0, left=a0, height=0.3, color=STATE_STYLE[s]["color"], alpha=1.0 if STATE_STYLE[s]["fill"] else 0.45, lw=0, zorder=3)
            ax.scatter([a1], [yv], s=30, zorder=6, **marker_kw(s))
            ax.text(a1 + (0.8 if a1 >= a0 else -0.8), yv + 0.22, f"{a1:.1f}", fontsize=7, color=INK, va="bottom", ha="left" if a1 >= a0 else "right")
            ax.text(af + 1.6, yv, minus(f"{t10.loc[STATE_LABEL[s], 'Accuracy gap closed (%)']:+.0f}% of the gap"), fontsize=7, color=INK2, va="center", ha="left")
        ax.axvline(a0, color=C_T0, lw=1.4, zorder=5)
        ax.axvline(af, color=INK, lw=1.6, zorder=5)
        ax.text(a0 - 1.0, len(rows_) - 0.38, f"before questions {a0:.1f}", fontsize=7, color=INK2, ha="right", va="center")
        ax.text(af + 1.0, len(rows_) - 0.38, f"full information {af:.1f}", fontsize=7, color=INK, ha="left", va="center")
        ax.set(yticks=ypos_, xlim=(20, 104), ylim=(-0.6, len(rows_) - 0.15), xlabel="Accuracy (%)", xticks=range(20, 101, 20))
        ax.set_yticklabels([STATE_LABEL[s] for s in rows_], color=INK, fontsize=7.6)
        ptitle(ax, "a", "Accuracy between no questions and full information")
        ax = axes[1]
        tvc = {"uot": "uot_tv_full", "uot_dlg": "uot_dlg_tv_full", "voa": "voa_tv_full"}
        b0 = float(x.t0_tv_full.mean())
        for yv, s in zip(ypos_, rows_):
            lo, hi = boot_mean_ci(x[tvc[s]])
            ax.plot([lo, hi], [yv, yv], color=STATE_STYLE[s]["color"], lw=1.1, alpha=0.6, zorder=2)
            ax.scatter([x[tvc[s]].mean()], [yv], s=30, zorder=6, **marker_kw(s))
            ax.text(lo - 0.015 if hi < b0 else hi + 0.015, yv, f"{x[tvc[s]].mean():.2f}", fontsize=7, color=INK, va="center", ha="right" if hi < b0 else "left")
        ax.axvline(b0, color=C_T0, lw=1.4, zorder=5)
        ax.text(b0 + 0.012, len(rows_) - 0.38, f"before questions {b0:.2f}", fontsize=7, color=INK2, ha="left", va="center")
        ax.set(xlim=(0, 0.78), xlabel="Total variation distance to the\nfull-information distribution (0 = identical)", xticks=[0, 0.2, 0.4, 0.6])
        ptitle(ax, "b", "Distance to the full-information belief")
        for ax in axes:
            ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
            ax.spines["left"].set_visible(False)
        save(fig, out, "fig6_vs_full_information")
        T["table10_vs_full_information"].to_csv(fd / "fig6_vs_full_information.csv", index=False)


# ======================================================================================= main
def main():
    ap = argparse.ArgumentParser(description="전체 정보 · VoA · UoT 비교 (성능, 확률 변화량)")
    ap.add_argument("--results_dir", default=str(RESULTS))
    ap.add_argument("--data", default=str(DATA_FILE))
    ap.add_argument("--out_dir", default=str(OUT_DIR))
    ap.add_argument("--cov_threshold", type=float, default=0.5)
    ap.add_argument("--no_figures", action="store_true")
    args = ap.parse_args()
    res, out = Path(args.results_dir), Path(args.out_dir)
    for sub in ("figures", "tables", "figdata"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    voa, uot = load_jsonl(res / VOA_RUN), load_jsonl(res / UOT_RUN)
    full = load_jsonl(res / FULL_RUN) if (res / FULL_RUN).exists() else []
    rep = load_jsonl(res / VOA_REPEAT) if VOA_REPEAT and (res / VOA_REPEAT).exists() else None
    data = {str(r["id"]): r for r in load_jsonl(Path(args.data))}
    print(f"model: {MODEL_NAME} | VoA {len(voa)} cases, UoT {len(uot)} cases, full information {len(full)} cases")

    d, traj, V, U, F = build_cases(voa, uot, full, data, args.cov_threshold)
    ids = list(d.id)
    bud = voa_budget_states(voa, ids)
    _, turn, adopt, _ = A.build_tables({"VoA": voa}, data, args.cov_threshold)
    T = summarize(d, traj, bud, turn, adopt, rep)

    d.to_csv(out / "case_level.csv", index=False)
    P = paper_tables(T)
    md, tex = [f"# {MODEL_NAME}: full information vs VoA vs UoT — tables\n", "# A. Compact tables for the paper\n"], ["% requires \\usepackage{booktabs,graphicx}\n"]
    for name, df in P.items():
        df.to_csv(out / "tables" / f"{name}.csv", index=False)
        md.append(f"## {name}\n\n{CAPTIONS[name]}\n\n{to_markdown(df)}\n")
        tex.append(to_latex(df, CAPTIONS[name], f"tab:llama_{name}") + "\n")
    (out / "tables" / "paper_tables.tex").write_text("\n".join(tex), encoding="utf-8")
    md.append("# B. Full tables\n")
    for name, df in T.items():
        df.to_csv(out / "tables" / f"{name}.csv", index=False)
        md.append(f"## {name}\n\n{CAPTIONS.get(name, '')}\n\n{to_markdown(df)}\n")
    (out / "tables" / "tables.md").write_text("\n".join(md), encoding="utf-8")
    if not args.no_figures:
        make_figures(d, traj, bud, turn, adopt, T, out)
    print(to_markdown(P["paper1_states"]))
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
