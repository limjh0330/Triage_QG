#!/usr/bin/env python
"""VoA 실행과 UoT 실행(--flow original)을 같은 케이스에서 비교한다. 성능과 확률 변화량 중심. LLM 호출 없음.
도우미와 그림 양식은 analyze_voa_models.py, analyze_llama_methods.py 것을 쓴다 (둘 다 같은 폴더에 있어야 한다).

    cd Triage-QG/sample_test
    python analyze_voa_uot_original.py
    python analyze_voa_uot_original.py --out_dir /tmp/out

입력 (아래 상수를 고치면 다른 모델·실행에도 쓸 수 있다)
  VOA_RUN    run_voa_medqa.py 의 dialogues.jsonl (케이스별 confidence_trace)
  UOT_RUN    run_uot_medqa.py --flow original 의 dialogues.jsonl (state, decided_by, 턴별 type = uot | tiebreak | guess)
  DIAG_FILE  진단을 묻는 케이스의 id 목록으로 쓰는 jsonl (없으면 전체만 본다)
출력 (--out_dir, 기본 results/analysis_gpt6luna_voa_uot/)
  figures/*.pdf, *.png · figdata/*.csv · tables/*.csv, tables.md, paper_tables.tex · case_level.csv, guess_level.csv

두 실행은 채점 방식이 다르다. 그래서 UoT 는 두 가지로 센다.
  UoT, first answer        처음 내놓은 답 하나가 정답인가 (첫 guess, 또는 guess 없이 후보가 1개 남아 결정한 답).
                           VoA 와 "질문 전" 처럼 답을 한 번만 내는 채점과 같은 조건이다.
  UoT, within 5 turns      실행이 기록한 성공(state == 1). guess 마다 정답 여부를 확인받고 틀리면 다시 묻는다.
                           선택지 4개에서 서로 다른 답을 m 번 확인받으면 우연으로도 m/4 이 맞는다.
guess 는 "Are you experiencing [disease]?" 형식이라, 답이 진단명이 아닌 케이스에서는 선택지를 가리키지 못하는 일이 많다.
그래서 케이스를 진단 케이스(DIAG_FILE)와 나머지로 나눠서 본다.

UoT original 흐름은 판독기 확률을 기록하지 않는다. 확률 변화량은 VoA 의 confidence_trace 로 보고,
UoT 는 후보 집합 Ω 에서 정답이 남아 있는지와 Ω 크기(정답이 있으면 1/|Ω|, 없으면 0)로만 본다.
"질문 전" 은 VoA 의 턴 0 판독기다 (같은 모델, 같은 초기 정보).
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_voa_models as A
from analyze_llama_methods import C_T0, C_UOT, C_VOA, DELTA_BINS, DELTA_COLORS, DELTA_INK, DELTA_LABELS, tv, voa_budget_states
from analyze_voa_models import (ANSWERED, AXIS, C_LOSS, INK, INK2, W2, auroc, boot_mean_ci, build_idf, content_tokens, ece,
                                fact_recall, load_jsonl, mcnemar_exact, ptitle, save, to_latex, to_markdown, wilson)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ROOT = HERE.parent
OUT_DIR = RESULTS / "analysis_gpt6luna_voa_uot"

MODEL_NAME = "gpt-6-luna"
VOA_RUN = "gpt-6-luna/patient/voa_switch_margin_logprob_mean_tf_medqa_dev_close_3_20261125_164847/dialogues.jsonl"
UOT_RUN = "gpt-6-luna/uot/uot_medqa_dev_convo.jsonl_original_options_mean_tf_gpt-6-luna_20261126_010527/dialogues.jsonl"
DATA_FILE = ROOT / "dataset" / "medqa_dev_convo.jsonl"
DIAG_FILE = ROOT / "dataset" / "medqa_dev_convo_dig.jsonl"

UOT_MAX_TURN = 5                 # UoT 실행의 --max_turn
MAX_Q = 30                       # VoA 질문 예산 축의 끝
MAX_ANS = 3                      # "답을 m 번까지 확인" 축의 끝 (이 실행에서 성공은 모두 3번째 답 안에 나왔다)
SUCCESS_MARK = "guessed it"      # medqa_prompts.SUCCESS_MARK
SET_ALL, SET_DIAG, SET_OTHER = "All cases", "Diagnosis cases", "Other cases"
STATES = ["t0", "uot_first", "uot", "voa"]
STATE_LABEL = {"t0": "Before questions", "uot_first": "UoT, first answer", "uot": f"UoT, within {UOT_MAX_TURN} turns", "voa": "VoA"}
STATE_STYLE = {"t0": dict(color=C_T0, marker="o", fill=True), "uot_first": dict(color=C_UOT, marker="s", fill=False),
               "uot": dict(color=C_UOT, marker="s", fill=True), "voa": dict(color=C_VOA, marker="o", fill=True)}
STATE_COL = {"t0": "t0_correct", "uot_first": "uot_first_correct", "uot": "uot_success", "voa": "voa_correct"}
END_LABELS = ["Correct on the 1st answer", "Correct on the 2nd answer", "Correct on the 3rd answer or later",
              "Wrong: one candidate left, and it was not the gold", f"No correct answer in {UOT_MAX_TURN} turns"]
END_COLORS = ["#1b64be", "#5fa2ee", "#b6d5f8", "#c23435", "#f2a3a3"]
END_INK = ["#ffffff", "#ffffff", INK, "#ffffff", INK]
GUESS_LABELS = ["Accepted as the gold answer", "Names the gold option, but rejected by the answer check", "Names another option",
                "Names none of the options"]
GUESS_COLORS = ["#1b64be", "#9dc8f7", "#b5b5b5", "#c23435"]
GUESS_INK = ["#ffffff", INK, INK, "#ffffff"]
pct = lambda x: 100 * float(x)
A.TWO_DECIMALS |= {"Questions from the record", "Answered", "Checked answers", "UoT mean |Ω|", "Mean |Ω0|", "Mean final |Ω|", "Record Qs", "Guesses",
                   "Mean entropy"}


def norm(s: str) -> str:
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def named_option(question: str, options: dict):
    """guess 문장에 이름이 그대로 들어 있는 선택지 글자 (여러 개면 이름이 가장 긴 것). 없으면 None."""
    q = norm(question)
    hit = [l for l, n in options.items() if norm(n) and norm(n) in q]
    return max(hit, key=lambda l: len(norm(options[l]))) if hit else None


# ======================================================================================= 케이스 단위 표
def build_cases(voa: list, uot: list, data: dict, diag_ids: set, cov_threshold: float = 0.5):
    V = {str(r["id"]): r for r in voa}
    U = {str(r["id"]): r for r in uot}
    assert set(V) == set(U), "VoA 와 UoT 의 케이스 집합이 다릅니다"
    ids = sorted(V, key=lambda x: (len(x), x))
    idf, idf0 = build_idf([f for r in data.values() for f in r["atomic_facts"]])
    max_rec = max(sum(t["type"] != "guess" for t in U[i]["turns"]) for i in ids)
    surv = np.zeros((len(ids), max_rec + 1)); size = np.zeros_like(surv); implicit = np.zeros_like(surv)
    rows, guesses, elim, n_flag = [], [], Counter(), 0
    for r, i in enumerate(ids):
        v, u = V[i], U[i]
        g = v["answer_idx"]
        assert g == u["answer_idx"] == data[i]["answer_idx"]
        m = {n: l for l, n in u["options"].items()}
        om0, omf = [m[n] for n in u["omega_init"]], [m[n] for n in u["omega_final"]]
        n_flag += (g in omf) != bool(u["gold_in_omega_final"])
        # Ω 궤적: 기록으로 답하는 질문(uot, tiebreak) 수 기준. guess 는 Ω 를 바꾸지 않는다
        states = [om0]
        rec_turns = [t for t in u["turns"] if t["type"] != "guess"]
        for t in rec_turns:
            nb, na = [m[n] for n in t["omega_before"]], [m[n] for n in t["omega_after"]]
            if g in nb and g not in na:
                elim[(t["type"], t["answer_label"])] += 1
            states.append(na)
        for k in range(max_rec + 1):
            s = states[min(k, len(states) - 1)]
            surv[r, k] = g in s; size[r, k] = len(s); implicit[r, k] = (1 / len(s)) if g in s else 0.0
        # guess 와 내놓은 답
        gs = [t for t in u["turns"] if t["type"] == "guess"]
        ok = [SUCCESS_MARK in t["answer"].lower() for t in gs]
        nm = [named_option(t["question"], u["options"]) for t in gs]
        seen = set()
        for k, (t, o, n_) in enumerate(zip(gs, ok, nm), 1):
            kind = "none" if n_ is None else ("gold" if n_ == g else "other")
            guesses.append(dict(id=i, diag=i in diag_ids, k=k, turn=t["turn"], names=kind, accepted=o, repeated=norm(t["question"]) in seen,
                                question=t["question"]))
            seen.add(norm(t["question"]))
        single = u["decided_by"] == "single_candidate"
        success = u["state"] == 1
        if u["decided_by"] == "guess":
            answers_used = ok.index(True) + 1
        elif single:
            answers_used = len(gs) + 1                      # 틀린 guess 뒤에 후보가 1개 남아 결정한 경우 포함
        else:
            answers_used = np.nan
        first_letter = nm[0] if gs else (m.get(u["final_answer"]) if single else None)
        if single and not success:
            end = END_LABELS[3]
        elif not success:
            end = END_LABELS[4]
        else:
            end = END_LABELS[min(int(answers_used), 3) - 1]
        t0, tf = v["confidence_trace"][0], v["confidence_trace"][-1]
        facts = [set(content_tokens(f)) for f in data[i]["atomic_facts"]]

        def cov(answers):
            toks = set(w for a in answers for w in content_tokens(a))
            return float(np.mean([fact_recall(f, toks, idf, idf0) >= cov_threshold for f in facts])) if facts else np.nan

        rows.append(dict(
            id=i, diag=i in diag_ids, gold=g,
            t0_pred=t0["pred"], t0_correct=t0["pred"] == g, t0_gold=t0["gold_prob"], t0_conf=t0["confidence"],
            t0_gold_truncated=g in t0.get("missing_options", []),
            voa_pred=tf["pred"], voa_correct=bool(v["correct"]), voa_gold=tf["gold_prob"], voa_conf=tf["confidence"],
            voa_gold_truncated=g in tf.get("missing_options", []),
            voa_ever=any(s["pred"] == g for s in v["confidence_trace"]), voa_tv=tv(tf["probs"], t0["probs"]),
            voa_q=v["n_patient_questions"], voa_ans=v["n_yes"] + v["n_no"], voa_nr=v["n_not_recorded"], voa_adopted=v["n_selected"],
            voa_turns=v["n_turns"], voa_stop=v["stop_reason"],
            voa_cov=cov([qa["answer"] for t in v["turns"] for qa in t["t_qa"] if qa["label"] in ANSWERED]),
            uot_success=success, uot_decided=u["decided_by"] or "none", uot_turn=u["turn"], uot_end=end,
            uot_first_correct=bool(success and answers_used == 1), uot_answers_used=answers_used,
            uot_first_letter=first_letter, uot_first_names_gold=first_letter == g,
            uot_any_names_gold=(g in nm) or (single and m.get(u["final_answer"]) == g),
            uot_guesses=len(gs), uot_rec_q=len(rec_turns), uot_ans=u["n_yes"] + u["n_no"], uot_nr=u["n_not_recorded"],
            uot_cov=cov([t["answer"] for t in rec_turns if t["answer_label"] in ANSWERED]),
            om0=len(om0), omf=len(omf), gold_in_om0=g in om0, gold_in_omf=g in omf, t0_pred_in_om0=t0["pred"] in om0))
    d = pd.DataFrame(rows)
    print(f"[check] UoT success from records: {d.uot_success.mean():.4f} | VoA accuracy: {d.voa_correct.mean():.4f}")
    print(f"[check] UoT run's own gold_in_omega_final flag differs from exact option matching in {n_flag} cases "
          f"(run: {np.mean([U[i]['gold_in_omega_final'] for i in ids]):.3f}, exact: {d.gold_in_omf.mean():.3f})")
    return d, pd.DataFrame(guesses), dict(surv=surv, size=size, implicit=implicit, elim=elim, max_rec=max_rec)


def case_sets(d: pd.DataFrame) -> list:
    sets = [(SET_ALL, d)]
    if d.diag.any() and not d.diag.all():
        sets += [(SET_DIAG, d[d.diag]), (SET_OTHER, d[~d.diag])]
    return sets


# ======================================================================================= 요약 표
def by_turn(turn: pd.DataFrame) -> pd.DataFrame:
    """VoA 턴별 상태. 분모는 전체 케이스, 끝난 케이스는 마지막 상태 유지."""
    rows, prev = [], None
    for t in range(0, A.MAX_TURN + 1):
        s = turn[turn.turn == t]
        n = len(s)
        cur = dict(acc=s.correct.mean(), gold=s.gold_prob.mean(), conf=s.confidence.mean())
        a_lo, a_hi = wilson(int(s.correct.sum()), n)
        g_lo, g_hi = boot_mean_ci(s.gold_prob, seed=t)
        c_lo, c_hi = boot_mean_ci(s.confidence, seed=t)
        fl = s.flip.value_counts()
        rows.append({"Turn": t, "N": n, "Active (%)": pct(s.active.mean()), "Accuracy (%)": pct(cur["acc"]), "Acc CI lo": pct(a_lo), "Acc CI hi": pct(a_hi),
                     "Δ accuracy (pp)": pct(cur["acc"] - prev["acc"]) if prev else 0.0,
                     "Mean P(gold) (%)": pct(cur["gold"]), "P(gold) CI lo": pct(g_lo), "P(gold) CI hi": pct(g_hi),
                     "Δ P(gold) (pp)": pct(cur["gold"] - prev["gold"]) if prev else 0.0,
                     "Mean confidence (%)": pct(cur["conf"]), "Conf CI lo": pct(c_lo), "Conf CI hi": pct(c_hi),
                     "Δ confidence (pp)": pct(cur["conf"] - prev["conf"]) if prev else 0.0, "Mean entropy": s.entropy.mean(),
                     "Wrong→correct (%)": pct(fl.get("wrong_to_correct", 0) / n), "Correct→wrong (%)": pct(fl.get("correct_to_wrong", 0) / n),
                     "Cum. patient Qs": s.cum_q.mean(), "Cum. answered": s.cum_answered.mean(), "Cum. fact coverage (%)": pct(s.cov_fact.mean())})
        prev = cur
    return pd.DataFrame(rows)


def summarize(d: pd.DataFrame, gdf: pd.DataFrame, traj: dict, bud: dict, turn: pd.DataFrame, adopt: pd.DataFrame) -> dict:
    T = {}
    sets = case_sets(d)
    ids = list(d.id)

    # ---- 1. 상태별 성능 (UoT 는 확률을 기록하지 않는다)
    rows = []
    for sname, x in sets:
        n = len(x)
        for s in STATES:
            ok = x[STATE_COL[s]].astype(bool)
            lo, hi = wilson(int(ok.sum()), n)
            row = {"Case set": sname, "State": STATE_LABEL[s], "N": n, "Accuracy (%)": pct(ok.mean()), "Acc CI lo": pct(lo), "Acc CI hi": pct(hi),
                   "Δ accuracy vs before (pp)": pct(ok.mean() - x.t0_correct.mean())}
            if s in ("t0", "voa"):
                gp, cf = x[f"{s}_gold"].astype(float), x[f"{s}_conf"].astype(float)
                g_lo, g_hi = boot_mean_ci(gp)
                c_lo, c_hi = boot_mean_ci(cf)
                row.update({"Mean P(gold) (%)": pct(gp.mean()), "P(gold) CI lo": pct(g_lo), "P(gold) CI hi": pct(g_hi),
                            "Δ P(gold) vs before (pp)": pct(gp.mean() - x.t0_gold.mean()),
                            "Mean confidence (%)": pct(cf.mean()), "Conf CI lo": pct(c_lo), "Conf CI hi": pct(c_hi),
                            "Confidence − accuracy (pp)": pct(cf.mean() - ok.mean()), "ECE": ece(cf, ok), "AUROC (conf → correct)": auroc(cf, ok),
                            "Gold outside top-5 (%)": pct(x[f"{s}_gold_truncated"].mean())})
            q = {"t0": (0.0, 0.0, np.nan, 0.0, 1.0),
                 "uot_first": (x.uot_rec_q.mean(), x.uot_ans.mean(), x.uot_nr.sum() / max(1, x.uot_rec_q.sum()), x.uot_cov.mean(), 1.0),
                 "uot": (x.uot_rec_q.mean(), x.uot_ans.mean(), x.uot_nr.sum() / max(1, x.uot_rec_q.sum()), x.uot_cov.mean(),
                         (x.uot_guesses + (x.uot_decided == "single_candidate")).mean()),
                 "voa": (x.voa_q.mean(), x.voa_ans.mean(), x.voa_nr.sum() / max(1, x.voa_q.sum()), x.voa_cov.mean(), 1.0)}[s]
            row.update({"Questions from the record": q[0], "Answered": q[1], "Not recorded (%)": pct(q[2]) if q[2] == q[2] else np.nan,
                        "Fact coverage (%)": pct(q[3]), "Checked answers": q[4]})
            rows.append(row)
    T["table1_states"] = pd.DataFrame(rows)

    # ---- 2. 짝 비교
    rows = []
    for sname, x in sets:
        for a, b in [("voa", "t0"), ("uot_first", "t0"), ("uot", "t0"), ("voa", "uot_first"), ("voa", "uot"), ("uot", "uot_first")]:
            ca, cb = x[STATE_COL[a]].astype(bool), x[STATE_COL[b]].astype(bool)
            oa, ob = int((ca & ~cb).sum()), int((~ca & cb).sum())
            rows.append({"Case set": sname, "A": STATE_LABEL[a], "B": STATE_LABEL[b], "N": len(x), "Both correct": int((ca & cb).sum()),
                         "Only A": oa, "Only B": ob, "Neither": int((~ca & ~cb).sum()),
                         "Acc diff A−B (pp)": pct(ca.mean() - cb.mean()), "McNemar p": mcnemar_exact(oa, ob)})
    T["table2_paired"] = pd.DataFrame(rows)

    # ---- 3. VoA: 케이스별 정답 확률 변화 (질문 전 대비)
    rows = []
    for sname, x in sets:
        dl = x.voa_gold - x.t0_gold
        lo, hi = boot_mean_ci(dl)
        share = pd.cut(dl, DELTA_BINS, labels=DELTA_LABELS).value_counts(normalize=True)
        row = {"Case set": sname, "State": STATE_LABEL["voa"], "N": len(x), "Mean Δ P(gold) (pp)": pct(dl.mean()), "CI lo": pct(lo), "CI hi": pct(hi),
               "Mean |Δ P(gold)| (pp)": pct(dl.abs().mean()), "TV from before": x.voa_tv.mean(),
               "Directed share (%)": pct(dl.mean() / x.voa_tv.mean()) if x.voa_tv.mean() > 0 else np.nan,
               "Mean Δ confidence (pp)": pct((x.voa_conf - x.t0_conf).mean()), "Ever correct (%)": pct(x.voa_ever.mean()),
               "Ever correct, final wrong (%)": pct((x.voa_ever & ~x.voa_correct).mean())}
        row.update({f"{lab} (%)": pct(share.get(lab, 0.0)) for lab in DELTA_LABELS})
        rows.append(row)
    T["table3_voa_delta_pgold"] = pd.DataFrame(rows)

    # ---- 4. VoA 턴별
    parts = []
    for sname, x in sets[:2]:
        t = by_turn(turn[turn.id.astype(str).isin(set(x.id))])
        t.insert(0, "Case set", sname)
        parts.append(t)
    T["table4_voa_by_turn"] = pd.concat(parts, ignore_index=True)

    # ---- 5. VoA: 환자 질문 수 기준
    rows = []
    for sname, x in sets[:2]:
        mask = np.isin(np.array(ids), list(x.id))
        for b in range(0, MAX_Q + 1):
            c_, g_, f_ = bud["correct"][mask, b], bud["gold"][mask, b], bud["conf"][mask, b]
            a_lo, a_hi = wilson(int(c_.sum()), len(c_))
            g_lo, g_hi = boot_mean_ci(g_, seed=b)
            c_lo, c_hi = boot_mean_ci(f_, seed=b)
            rows.append({"Case set": sname, "Patient Qs": b, "VoA accuracy (%)": pct(c_.mean()), "Acc CI lo": pct(a_lo), "Acc CI hi": pct(a_hi),
                         "VoA mean P(gold) (%)": pct(g_.mean()), "P(gold) CI lo": pct(g_lo), "P(gold) CI hi": pct(g_hi),
                         "VoA mean confidence (%)": pct(f_.mean()), "Conf CI lo": pct(c_lo), "Conf CI hi": pct(c_hi)})
    T["table5_voa_by_question_budget"] = pd.DataFrame(rows)

    # ---- 6. VoA 채택 QA 하나의 확률 변화
    rows = []
    groups = [("All adopted answers", adopt)] + [(f"Adoption #{k}" if k < 4 else "Adoption #4+", adopt[adopt.k == k] if k < 4 else adopt[adopt.k >= 4])
                                                for k in range(1, 5)]
    groups += [("Answer: yes", adopt[adopt.label == "yes"]), ("Answer: no", adopt[adopt.label == "no"]),
               ("Answer changed", adopt[adopt.answer_changed]), ("Answer unchanged", adopt[~adopt.answer_changed])]
    for name, a in groups:
        lo, hi = boot_mean_ci(a.d_gold)
        rows.append({"Group": name, "N": len(a), "Mean Δ P(gold) (pp)": pct(a.d_gold.mean()), "CI lo": pct(lo), "CI hi": pct(hi),
                     "Mean |Δ P(gold)| (pp)": pct(a.d_gold.abs().mean()), "Mean Δ confidence (pp)": pct(a.d_conf.mean()),
                     "P(gold) up > 1 pp (%)": pct((a.d_gold > 0.01).mean()), "Within ±1 pp (%)": pct((a.d_gold.abs() <= 0.01).mean()),
                     "P(gold) down > 1 pp (%)": pct((a.d_gold < -0.01).mean()), "Answer changed (%)": pct(a.answer_changed.mean())})
    T["table6_voa_adopted_answers"] = pd.DataFrame(rows)

    # ---- 7. UoT: 케이스가 어떻게 끝났나, 답을 m 번까지 확인받을 때의 누적 성공
    rows = []
    for sname, x in sets:
        share = x.uot_end.value_counts(normalize=True)
        row = {"Case set": sname, "N": len(x)}
        row.update({f"{lab} (%)": pct(share.get(lab, 0.0)) for lab in END_LABELS})
        for m in range(1, MAX_ANS + 1):
            row[f"Success within {m} answer{'s' if m > 1 else ''} (%)"] = pct((x.uot_success & (x.uot_answers_used <= m)).mean())
        row[f"Success within {UOT_MAX_TURN} turns (%)"] = pct(x.uot_success.mean())
        row.update({"Decided with one candidate left (%)": pct((x.uot_decided == "single_candidate").mean()),
                    "Accuracy of those decisions (%)": pct(x[x.uot_decided == "single_candidate"].uot_success.mean()),
                    "Guesses": x.uot_guesses.mean(), "Record Qs": x.uot_rec_q.mean()})
        rows.append(row)
    T["table7_uot_outcomes"] = pd.DataFrame(rows)

    # ---- 8. UoT: guess 가 가리킨 것
    rows = []
    for sname, x in sets:
        g = gdf[gdf.id.isin(set(x.id))]
        n = max(1, len(g))
        cat = np.where(g.accepted, GUESS_LABELS[0], np.where(g.names == "gold", GUESS_LABELS[1],
                       np.where(g.names == "other", GUESS_LABELS[2], GUESS_LABELS[3])))
        row = {"Case set": sname, "Guesses": len(g)}
        row.update({f"{lab} (%)": pct((cat == lab).sum() / n) for lab in GUESS_LABELS})
        gold = g[g.names == "gold"]
        row.update({"Gold-naming guesses rejected (%)": pct((~gold.accepted).mean()) if len(gold) else np.nan,
                    "Accepted without the gold option's wording (n)": int((g.accepted & (g.names == "none")).sum()),
                    "Accepted while naming another option (n)": int((g.accepted & (g.names == "other")).sum()),
                    "Repeated guess (%)": pct(g.repeated.mean()) if len(g) else np.nan,
                    "First answer names no option (% of cases)": pct(x.uot_first_letter.isna().mean()),
                    "First answer names the gold (% of cases)": pct(x.uot_first_names_gold.mean()),
                    "Any answer names the gold (% of cases)": pct(x.uot_any_names_gold.mean())})
        rows.append(row)
    T["table8_uot_guesses"] = pd.DataFrame(rows)

    # ---- 9. UoT: 후보 집합 Ω
    rows = []
    for sname, x in sets:
        rows.append({"Case set": sname, "N": len(x), "Mean |Ω0|": x.om0.mean(), "|Ω0| = 1 (%)": pct((x.om0 == 1).mean()), "|Ω0| = 4 (%)": pct((x.om0 == 4).mean()),
                     "Gold in Ω0 (%)": pct(x.gold_in_om0.mean()), "Mean final |Ω|": x.omf.mean(), "Final |Ω| = 1 (%)": pct((x.omf == 1).mean()),
                     "Final |Ω| = 4 (%)": pct((x.omf == 4).mean()), "Gold in final Ω (%)": pct(x.gold_in_omf.mean()),
                     "Gold removed by the initial filter (n)": int((~x.gold_in_om0).sum()),
                     "Gold removed after a question (n)": int((x.gold_in_om0 & ~x.gold_in_omf).sum()),
                     "Record Qs": x.uot_rec_q.mean(), "Not recorded (%)": pct(x.uot_nr.sum() / max(1, x.uot_rec_q.sum())),
                     "Cases where Ω never shrank (%)": pct((x.omf == x.om0).mean())})
    T["table9_uot_omega"] = pd.DataFrame(rows)

    rows = []
    for sname, x in sets[:2]:
        mask = np.isin(np.array(ids), list(x.id))
        for k in range(traj["max_rec"] + 1):
            rows.append({"Case set": sname, "Record Qs asked": k, "UoT gold in Ω (%)": pct(traj["surv"][mask, k].mean()),
                         "UoT mean |Ω|": traj["size"][mask, k].mean(), "UoT uniform-Ω P(gold) (%)": pct(traj["implicit"][mask, k].mean())})
    T["table10_uot_omega_by_question"] = pd.DataFrame(rows)

    # ---- 11. 질문 전 판독기가 맞힌 케이스와 틀린 케이스
    rows = []
    for sname, x in sets:
        for flag, lab in [(True, "Correct before questions"), (False, "Wrong before questions")]:
            s = x[x.t0_correct == flag]
            rows.append({"Case set": sname, "Group": lab, "N": len(s), "UoT, first answer (%)": pct(s.uot_first_correct.mean()),
                         f"UoT, within {UOT_MAX_TURN} turns (%)": pct(s.uot_success.mean()), "VoA (%)": pct(s.voa_correct.mean()),
                         "VoA ever correct (%)": pct(s.voa_ever.mean()), "VoA mean Δ P(gold) (pp)": pct((s.voa_gold - s.t0_gold).mean())})
    T["table11_by_initial_correctness"] = pd.DataFrame(rows)

    # ---- 12. UoT 의 시작 후보 수별
    rows = []
    for k in sorted(d.om0.unique()):
        s = d[d.om0 == k]
        rows.append({"|Ω0|": int(k), "N": len(s), "Share (%)": pct(len(s) / len(d)), "Gold in Ω0 (%)": pct(s.gold_in_om0.mean()),
                     "Before questions (%)": pct(s.t0_correct.mean()), "Reader's answer inside Ω0 (%)": pct(s.t0_pred_in_om0.mean()),
                     "UoT, first answer (%)": pct(s.uot_first_correct.mean()), f"UoT, within {UOT_MAX_TURN} turns (%)": pct(s.uot_success.mean()),
                     "VoA (%)": pct(s.voa_correct.mean())})
    T["table12_by_initial_omega_size"] = pd.DataFrame(rows)
    return T


def paper_tables(T: dict) -> dict:
    P = {}
    t = T["table1_states"]
    f1 = lambda v: "–" if v != v else f"{v:.1f}"
    P["paper1_states"] = pd.DataFrame({
        "Case set": t["Case set"], "State": t["State"], "N": t["N"],
        "Accuracy (%) [95% CI]": [f"{a:.1f} [{lo:.1f}, {hi:.1f}]" for a, lo, hi in zip(t["Accuracy (%)"], t["Acc CI lo"], t["Acc CI hi"])],
        "Δ vs before (pp)": t["Δ accuracy vs before (pp)"], "Mean P(gold) (%)": [f1(v) for v in t["Mean P(gold) (%)"]],
        "Mean confidence (%)": [f1(v) for v in t["Mean confidence (%)"]], "Questions from the record": t["Questions from the record"],
        "Checked answers": t["Checked answers"]})
    t = T["table4_voa_by_turn"]
    P["paper2_voa_by_turn"] = t[t["Case set"] == SET_ALL][["Turn", "Active (%)", "Accuracy (%)", "Δ accuracy (pp)", "Mean P(gold) (%)", "Δ P(gold) (pp)",
                                                          "Mean confidence (%)", "Δ confidence (pp)", "Cum. patient Qs"]].reset_index(drop=True)
    t = T["table3_voa_delta_pgold"]
    P["paper3_voa_delta_pgold"] = t[["Case set", "N", "Mean Δ P(gold) (pp)", "Mean Δ confidence (pp)"] + [f"{lab} (%)" for lab in DELTA_LABELS] +
                                    ["Ever correct (%)"]]
    t = T["table7_uot_outcomes"]
    P["paper4_uot_outcomes"] = t[["Case set", "N"] + [c for c in t.columns if c.startswith("Success within") and "turns" not in c] +
                                 [f"{END_LABELS[3]} (%)", f"{END_LABELS[4]} (%)"]]
    t = T["table8_uot_guesses"]
    P["paper5_uot_guesses"] = t[["Case set", "Guesses"] + [f"{lab} (%)" for lab in GUESS_LABELS] + ["First answer names no option (% of cases)"]]
    return P


CAPTIONS = {
    "table1_states": "Accuracy under each state. P(gold) and confidence exist only for the reader states (before questions, VoA); the UoT run records no probabilities. 'UoT, first answer' is scored once like the other states; 'UoT, within 5 turns' lets every guess be checked against the gold.",
    "table2_paired": "Paired comparisons of correctness on the same cases (exact McNemar test).",
    "table3_voa_delta_pgold": "VoA: per-case change in the probability of the gold option relative to the state before questions.",
    "table4_voa_by_turn": "VoA: accuracy, probability of the gold option and confidence after each turn (a case that has stopped keeps its last state).",
    "table5_voa_by_question_budget": "VoA reader by number of questions asked to the patient.",
    "table6_voa_adopted_answers": "VoA: change caused by one adopted question-answer pair.",
    "table7_uot_outcomes": "UoT: how each case ended, and cumulative success when m answers may be checked against the gold. With four options, m distinct answers succeed by chance in m/4 of cases.",
    "table8_uot_guesses": "UoT: what the guesses named. A guess names an option when the option text appears in the guess (after normalization).",
    "table9_uot_omega": "UoT: the candidate set Ω at the start and at the end.",
    "table10_uot_omega_by_question": "UoT: the candidate set Ω by number of record questions asked (uniform-Ω P(gold) = 1/|Ω| if the gold option is still in Ω, else 0).",
    "table11_by_initial_correctness": "Outcome by whether the reader was correct before any question.",
    "table12_by_initial_omega_size": "By the number of candidates UoT kept after reading the initial information (all cases).",
    "paper1_states": f"Accuracy of {MODEL_NAME} before questions, with UoT and with VoA.",
    "paper2_voa_by_turn": "VoA: change per dialogue turn (all cases).",
    "paper3_voa_delta_pgold": "VoA: per-case change in the probability of the gold option relative to the state before questions.",
    "paper4_uot_outcomes": "UoT: cumulative success when m answers may be checked against the gold, and how the failures ended.",
    "paper5_uot_guesses": "UoT: what the guesses named.",
}


# ======================================================================================= figure
def marker_kw(s: str) -> dict:
    st = STATE_STYLE[s]
    return dict(marker=st["marker"], color=st["color"] if st["fill"] else "#ffffff", edgecolor="#ffffff" if st["fill"] else st["color"],
                lw=0.8 if st["fill"] else 1.3)


def make_figures(d, gdf, traj, bud, turn, adopt, T, out: Path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    A.setup_style()
    fd = out / "figdata"
    t1, t2, t3, t4, t5, t6, t7, t8 = (T[k] for k in ("table1_states", "table2_paired", "table3_voa_delta_pgold", "table4_voa_by_turn",
                                                     "table5_voa_by_question_budget", "table6_voa_adopted_answers", "table7_uot_outcomes",
                                                     "table8_uot_guesses"))
    sets = list(t1["Case set"].unique())
    n_set = {s: int(t1[t1["Case set"] == s]["N"].iloc[0]) for s in sets}
    minus = lambda s: s.replace("-", "−")
    sub_sets = [s for s in sets if s != SET_ALL] or sets            # 진단 / 나머지 (없으면 전체)

    # -------------------------------------------------------------- Fig 1. 상태별 정확도 (케이스 집합별)
    fig, axes = plt.subplots(1, len(sets), figsize=(W2, 2.05), sharey=True, gridspec_kw=dict(wspace=0.1))
    axes = np.atleast_1d(axes)
    ypos = {s: len(STATES) - 1 - i for i, s in enumerate(STATES)}
    for ax, sname, tag in zip(axes, sets, "abc"):
        g = t1[t1["Case set"] == sname].set_index("State")
        for s in STATES:
            r = g.loc[STATE_LABEL[s]]
            ax.plot([r["Acc CI lo"], r["Acc CI hi"]], [ypos[s]] * 2, color=STATE_STYLE[s]["color"], lw=1.1, alpha=0.6, zorder=2, solid_capstyle="butt")
            ax.scatter([r["Accuracy (%)"]], [ypos[s]], s=30, zorder=4, **marker_kw(s))
            ax.text(r["Acc CI hi"] + 1.8, ypos[s], f"{r['Accuracy (%)']:.1f}", fontsize=7, color=INK, va="center", ha="left")
        ax.set(xlim=(20, 100), ylim=(-0.6, len(STATES) - 0.4), xlabel="Accuracy (%)", xticks=range(20, 101, 20))
        ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
        ax.spines["left"].set_visible(False)
        ptitle(ax, tag, f"{sname} (n={n_set[sname]:,})")
    axes[0].set_yticks([ypos[s] for s in STATES])
    axes[0].set_yticklabels([STATE_LABEL[s] for s in STATES], color=INK, fontsize=7.6)
    save(fig, out, "fig1_states")
    t1.to_csv(fd / "fig1_states.csv", index=False)

    # -------------------------------------------------------------- Fig 2. UoT: 답을 m 번까지 확인받을 때의 누적 성공
    fig, axes = plt.subplots(1, len(sub_sets), figsize=(W2, 2.4), sharey=True, gridspec_kw=dict(wspace=0.55, right=0.86))
    axes = np.atleast_1d(axes)
    ms = np.arange(1, MAX_ANS + 1)
    for ax, sname, tag in zip(axes, sub_sets, "ab"):
        r7 = t7[t7["Case set"] == sname].iloc[0]
        g1 = t1[t1["Case set"] == sname].set_index("State")
        n = n_set[sname]
        ys = np.array([r7[f"Success within {m} answer{'s' if m > 1 else ''} (%)"] for m in ms])
        ci = np.array([wilson(int(round(y / 100 * n)), n) for y in ys]) * 100
        refs = {s: float(g1.loc[STATE_LABEL[s], "Accuracy (%)"]) for s in ("t0", "voa")}
        ax.plot(ms, 25.0 * ms, color=AXIS, lw=1.0, ls=(0, (3, 2)), zorder=2)
        for s, c in (("t0", C_T0), ("voa", C_VOA)):
            ax.axhline(refs[s], color=c, lw=1.2, zorder=3)
            ax.text(MAX_ANS + 0.3, refs[s], f"{STATE_LABEL[s]}\n{refs[s]:.1f}", fontsize=6.8, color=INK, ha="left", va="center")
        ax.plot([ms, ms], [ci[:, 0], ci[:, 1]], color=C_UOT, lw=1.1, alpha=0.6, zorder=4)
        ax.plot(ms, ys, color=C_UOT, lw=1.6, marker="s", markersize=5, markeredgecolor="#ffffff", markeredgewidth=0.8, zorder=5)
        for m, y in zip(ms, ys):                              # 기준선 바로 아래에 있는 점은 값을 아래쪽에 적는다
            below = any(0 <= v - y < 9 for v in refs.values())
            ax.annotate(f"{y:.1f}", (m, y), xytext=(6, -6 if below else 6), textcoords="offset points", fontsize=7, color=INK, ha="left",
                        va="top" if below else "bottom")
        ax.set(xlim=(0.7, MAX_ANS + 0.25), ylim=(0, 100), xticks=ms, xlabel="Answers UoT may have checked (m)", yticks=range(0, 101, 25))
        ptitle(ax, tag, f"{sname} (n={n:,})")
    axes[0].set_ylabel("Cases solved (%)")
    fig.legend(handles=[Line2D([0], [0], color=C_UOT, lw=1.6, marker="s", markeredgecolor="#ffffff", markersize=5, label="UoT, cumulative success"),
                        Line2D([0], [0], color=AXIS, lw=1.0, ls=(0, (3, 2)), label="Chance: m distinct answers among four options (m/4)")],
               loc="lower center", bbox_to_anchor=(0.47, 1.0), ncol=2)
    save(fig, out, "fig2_uot_answers_checked")
    t7.to_csv(fd / "fig2_uot_answers_checked.csv", index=False)

    # -------------------------------------------------------------- Fig 3. VoA: 환자 질문 수에 따른 정확도·정답 확률·confidence
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.35), gridspec_kw=dict(wspace=0.42))
    line_sets = [(SET_ALL, C_VOA, "-")] + ([(SET_DIAG, "#84b9f3", "-")] if SET_DIAG in sets else [])
    panels = [("VoA accuracy (%)", "Acc CI lo", "Acc CI hi", "Accuracy (%)", "Accuracy", (55, 90)),
              ("VoA mean P(gold) (%)", "P(gold) CI lo", "P(gold) CI hi", "Mean P(gold) (%)", "Gold-option probability", (20, 90)),
              ("VoA mean confidence (%)", "Conf CI lo", "Conf CI hi", "Mean confidence (%)", "Confidence", (88, 100))]
    for ax, (col, lo, hi, ylab, title, ylim), tag in zip(axes, panels, "abc"):
        for sname, c, ls in line_sets:
            g = t5[t5["Case set"] == sname]
            xq = g["Patient Qs"].to_numpy()
            if sname == SET_ALL:
                ax.fill_between(xq, g[lo], g[hi], color=c, alpha=0.12, lw=0, zorder=1)
            ax.plot(xq, g[col], color=c, lw=1.6, ls=ls, zorder=3 if sname == SET_ALL else 2)
        ax.set(xlabel="Questions asked to the patient", ylabel=ylab, xlim=(-0.8, MAX_Q + 0.8), ylim=ylim, xticks=range(0, MAX_Q + 1, 5))
        ptitle(ax, tag, title)
    t10 = T["table10_uot_omega_by_question"]
    g = t10[t10["Case set"] == SET_ALL]
    axes[1].plot(g["Record Qs asked"], g["UoT uniform-Ω P(gold) (%)"], color=C_UOT, lw=1.6, marker="s", markersize=4, markeredgecolor="#ffffff",
                 markeredgewidth=0.7, zorder=4)
    axes[1].text(g["Record Qs asked"].iloc[-1] + 1.0, g["UoT uniform-Ω P(gold) (%)"].iloc[-1], "UoT's own belief\n(uniform over Ω)", fontsize=7, color=INK,
                 ha="left", va="center")
    h = [Line2D([0], [0], color=c, lw=1.6, label=f"VoA, {sname.lower()} (n={n_set[sname]:,})") for sname, c, _ in line_sets]
    h.append(Line2D([0], [0], color=C_UOT, lw=1.6, marker="s", markeredgecolor="#ffffff", markersize=4.5, label="UoT, all cases"))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=len(h))
    save(fig, out, "fig3_voa_by_question_budget")
    t5.to_csv(fd / "fig3_voa_by_question_budget.csv", index=False)
    t10.to_csv(fd / "fig3b_uot_omega_by_question.csv", index=False)

    # -------------------------------------------------------------- Fig 4. VoA: 턴별·채택 QA 별 변화량
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.3), gridspec_kw=dict(wspace=0.42, width_ratios=[1.25, 1, 0.9]))
    ax = axes[0]
    g = t4[(t4["Case set"] == SET_ALL) & (t4.Turn >= 1)]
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
    yp = np.arange(len(gl))[::-1]
    parts = [("P(gold) down > 1 pp (%)", C_LOSS, "#ffffff", "Down"), ("Within ±1 pp (%)", "#dedede", INK, "±1 pp"), ("P(gold) up > 1 pp (%)", C_VOA, "#ffffff", "Up")]
    for yv, (name, r) in zip(yp, gl.iterrows()):
        left = 0.0
        for col, colr, ink, lab in parts:
            v = r[col]
            ax.barh(yv, v, left=left, height=0.56, color=colr, edgecolor="#ffffff", linewidth=1.0, zorder=3)
            if v >= 9:
                ax.text(left + v / 2, yv, f"{v:.0f}", fontsize=7.3, color=ink, ha="center", va="center", zorder=4)
            if yv == yp[0]:
                ax.text(left + v / 2, yv + 0.34, lab, fontsize=7, color=INK2, ha="center", va="bottom")
            left += v
    ax.set(yticks=yp, xlim=(0, 100), ylim=(-0.5, len(gl) - 0.2), xlabel="Adopted answers (%)")
    ax.set_yticklabels([f"All\n(n={int(gl.iloc[0]['N']):,})", f"Yes\n(n={int(gl.iloc[1]['N']):,})", f"No\n(n={int(gl.iloc[2]['N']):,})"], color=INK)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ptitle(ax, "c", "Direction of Δ P(gold)")
    save(fig, out, "fig4_voa_probability_change")
    t4.to_csv(fd / "fig4a_voa_by_turn.csv", index=False)
    t6.to_csv(fd / "fig4bc_voa_adopted_answers.csv", index=False)

    # -------------------------------------------------------------- Fig 5. VoA 의 케이스별 정답 확률 변화, 방법별 정오 변화
    flip_set = SET_DIAG if SET_DIAG in sets else SET_ALL
    fig = plt.figure(figsize=(W2, 0.42 * len(sets) + 1.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 0.62, 0.75], wspace=0)
    ax = fig.add_subplot(gs[0, 0])
    yt = np.arange(len(sets))[::-1].astype(float)
    for y, sname in zip(yt, sets):
        r = t3[t3["Case set"] == sname].iloc[0]
        left = -(r[f"{DELTA_LABELS[0]} (%)"] + r[f"{DELTA_LABELS[1]} (%)"] + r[f"{DELTA_LABELS[2]} (%)"] / 2)
        for lab, col, ink in zip(DELTA_LABELS, DELTA_COLORS, DELTA_INK):
            v = r[f"{lab} (%)"]
            ax.barh(y, v, left=left, height=0.6, color=col, edgecolor="#ffffff", linewidth=1.0, zorder=3)
            if v >= 6:
                ax.text(left + v / 2, y, f"{v:.0f}", fontsize=7.2, color=ink, ha="center", va="center", zorder=4)
            left += v
        ax.text(99, y, minus(f"{r['Mean Δ P(gold) (pp)']:+.1f} pp"), fontsize=7.5, color=INK, va="center", ha="right")
    ax.text(99, yt.max() + 0.42, "mean change", fontsize=7.2, color=INK2, ha="right", va="bottom")
    ax.axvline(0, color=INK2, lw=0.8, zorder=5)
    ax.set(yticks=yt, xlim=(-52, 100), ylim=(yt.min() - 0.55, yt.max() + 0.8), xticks=range(-40, 61, 20), xlabel="Cases (%), centered on no change in P(gold)")
    ax.set_yticklabels([f"{s}\n(n={n_set[s]:,})" for s in sets], color=INK, fontsize=7.6)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    fig.legend(handles=[Patch(facecolor=c, label=l) for l, c in zip(DELTA_LABELS, DELTA_COLORS)], loc="upper center",
               bbox_to_anchor=(0.42, -0.08), ncol=5, handlelength=1.1, columnspacing=1.1)
    ptitle(ax, "a", "VoA: change in P(gold) per case")
    ax2 = fig.add_subplot(gs[0, 2])
    meth = ["voa", "uot", "uot_first"]
    y2 = np.arange(len(meth))[::-1].astype(float)
    p2 = t2[(t2["Case set"] == flip_set) & (t2.B == STATE_LABEL["t0"])].set_index("A")
    for y, s in zip(y2, meth):
        r = p2.loc[STATE_LABEL[s]]
        gain, loss = 100 * r["Only A"] / r["N"], 100 * r["Only B"] / r["N"]
        ax2.barh(y, -loss, height=0.6, color=C_LOSS, edgecolor="#ffffff", linewidth=1.0, zorder=3)
        ax2.barh(y, gain, height=0.6, color=C_VOA, edgecolor="#ffffff", linewidth=1.0, zorder=3)
        ax2.text(-loss - 1.2, y, f"{loss:.0f}", fontsize=7.2, color=INK, ha="right", va="center")
        ax2.text(gain + 1.2, y, f"{gain:.0f}", fontsize=7.2, color=INK, ha="left", va="center")
    ax2.text(-1.5, y2.max() + 0.42, "correct → wrong", fontsize=7.2, color=INK2, ha="right", va="bottom")
    ax2.text(1.5, y2.max() + 0.42, "wrong → correct", fontsize=7.2, color=INK2, ha="left", va="bottom")
    ax2.axvline(0, color=INK2, lw=0.8, zorder=5)
    ax2.set(yticks=y2, xlim=(-40, 40), ylim=(y2.min() - 0.55, y2.max() + 0.8), xticks=[-30, 0, 30], xlabel="Cases (%)")
    ax2.set_yticklabels([STATE_LABEL[s] for s in meth], color=INK, fontsize=7.6)
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
    ax2.grid(False)
    ax2.spines["left"].set_visible(False)
    ptitle(ax2, "b", f"Answer flips, {flip_set.lower()}")
    save(fig, out, "fig5_delta_pgold_and_flips")
    t3.to_csv(fd / "fig5a_voa_delta_pgold.csv", index=False)
    t2[t2.B == STATE_LABEL["t0"]].to_csv(fd / "fig5b_answer_flips.csv", index=False)

    # -------------------------------------------------------------- Fig 6. UoT: 케이스가 끝난 방식, guess 가 가리킨 것
    fig, axes = plt.subplots(2, 1, figsize=(W2, 3.3), gridspec_kw=dict(hspace=1.35))
    yb = np.arange(len(sub_sets))[::-1]
    for ax, tab, labels, colors, inks, title, tag, xlabel in [
            (axes[0], t7, END_LABELS, END_COLORS, END_INK, "UoT: how the cases ended", "a", "Cases (%)"),
            (axes[1], t8, GUESS_LABELS, GUESS_COLORS, GUESS_INK, "UoT: what the guesses named", "b", "Guesses (%)")]:
        for yv, sname in zip(yb, sub_sets):
            r = tab[tab["Case set"] == sname].iloc[0]
            left = 0.0
            for lab, c, ink in zip(labels, colors, inks):
                v = r[f"{lab} (%)"]
                ax.barh(yv, v, left=left, height=0.58, color=c, edgecolor="#ffffff", linewidth=1.0, zorder=3)
                if v >= 4.5:
                    ax.text(left + v / 2, yv, f"{v:.0f}", fontsize=7.3, color=ink, ha="center", va="center", zorder=4)
                left += v
        ax.set(yticks=yb, xlim=(0, 100), ylim=(-0.5, len(sub_sets) - 0.5), xlabel=xlabel)
        ax.set_yticklabels([f"{s}\n(n={n_set[s]:,})" if tab is t7 else f"{s}\n({int(tab[tab['Case set'] == s]['Guesses'].iloc[0]):,} guesses)"
                            for s in sub_sets], color=INK, fontsize=7.6)
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        hs = [Patch(facecolor=c, label=l) for l, c in zip(labels, colors)]
        ncol = 3 if tab is t7 else 2
        nrow = -(-len(hs) // ncol)                           # 범례를 가로 방향 순서로 읽히게 다시 배열한다
        order = [r_ * ncol + c_ for c_ in range(ncol) for r_ in range(nrow) if r_ * ncol + c_ < len(hs)]
        ax.legend(handles=[hs[i] for i in order], loc="upper center", bbox_to_anchor=(0.45, -0.42), ncol=ncol, handlelength=1.1, columnspacing=1.4)
        ptitle(ax, tag, title)
    save(fig, out, "fig6_uot_outcomes_and_guesses")
    t7.to_csv(fd / "fig6a_uot_outcomes.csv", index=False)
    t8.to_csv(fd / "fig6b_uot_guesses.csv", index=False)


# ======================================================================================= main
def main():
    ap = argparse.ArgumentParser(description="VoA 대 UoT(original 흐름) 비교: 성능, 확률 변화량")
    ap.add_argument("--results_dir", default=str(RESULTS))
    ap.add_argument("--data", default=str(DATA_FILE))
    ap.add_argument("--diag", default=str(DIAG_FILE), help="진단 케이스 id 를 담은 jsonl")
    ap.add_argument("--out_dir", default=str(OUT_DIR))
    ap.add_argument("--cov_threshold", type=float, default=0.5)
    ap.add_argument("--no_figures", action="store_true")
    args = ap.parse_args()
    res, out = Path(args.results_dir), Path(args.out_dir)
    for sub in ("figures", "tables", "figdata"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    voa, uot = load_jsonl(res / VOA_RUN), load_jsonl(res / UOT_RUN)
    data = {str(r["id"]): r for r in load_jsonl(Path(args.data))}
    diag_ids = {str(r["id"]) for r in load_jsonl(Path(args.diag))} if Path(args.diag).exists() else set()
    print(f"model: {MODEL_NAME} | VoA {len(voa)} cases, UoT {len(uot)} cases, diagnosis cases {len(diag_ids)}")

    d, gdf, traj = build_cases(voa, uot, data, diag_ids, args.cov_threshold)
    bud = voa_budget_states(voa, list(d.id), MAX_Q)
    _, turn, adopt, _ = A.build_tables({"VoA": voa}, data, args.cov_threshold)
    T = summarize(d, gdf, traj, bud, turn, adopt)

    d.to_csv(out / "case_level.csv", index=False)
    gdf.to_csv(out / "guess_level.csv", index=False)
    P = paper_tables(T)
    md, tex = [f"# {MODEL_NAME}: VoA vs UoT (original flow) — tables\n", "# A. Compact tables for the paper\n"], ["% requires \\usepackage{booktabs,graphicx}\n"]
    for name, df in P.items():
        df.to_csv(out / "tables" / f"{name}.csv", index=False)
        md.append(f"## {name}\n\n{CAPTIONS[name]}\n\n{to_markdown(df)}\n")
        tex.append(to_latex(df, CAPTIONS[name], f"tab:luna_{name}") + "\n")
    (out / "tables" / "paper_tables.tex").write_text("\n".join(tex), encoding="utf-8")
    md.append("# B. Full tables\n")
    for name, df in T.items():
        df.to_csv(out / "tables" / f"{name}.csv", index=False)
        md.append(f"## {name}\n\n{CAPTIONS.get(name, '')}\n\n{to_markdown(df)}\n")
    (out / "tables" / "tables.md").write_text("\n".join(md), encoding="utf-8")
    if not args.no_figures:
        make_figures(d, gdf, traj, bud, turn, adopt, T, out)
    print(to_markdown(P["paper1_states"]))
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
