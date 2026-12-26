#!/usr/bin/env python
"""MedQA test 세트에서 모델별로 전체 정보 · VoSA · UoT 실행을 비교한다. 성능과 확률 변화량 중심. LLM 호출 없음.
도우미와 그림 양식은 analyze_voa_models.py (2026-12-03 판), analyze_llama_methods.py 것을 쓴다 (둘 다 같은 폴더에 있어야 한다).

    cd Triage-QG/sample_test
    python analyze_medqa_test.py
    python analyze_medqa_test.py --out_dir /tmp/out

입력: 아래 MODELS 에 모델별 실행 폴더를 적는다 (results/ 아래 폴더 이름. uot 는 없으면 None)
  vosa  run_voa_medqa.py 의 dialogues.jsonl      (confidence_trace: 턴 0 과 채택한 질문마다의 선택지 확률)
  uot   run_uot_medqa.py --flow medqa 의 dialogues.jsonl (prob_trace: 질문마다 Ω 안에서 낼 답의 확률, dialogue_only_probs, 턴별 omega)
  full  test_all_info.py --context all 의 predictions.jsonl
출력 (--out_dir, 기본 results/analysis_medqa_test/)
  figures/*.pdf, *.png · figdata/*.csv · tables/*.csv, tables.md, paper_tables.tex · case_level.csv, accepted_question_level.csv

질문은 채택된 질문(accepted question)만 센다. 채택된 질문 = 그 응답이 대화에 들어가 판독기가 읽는 질문.
  VoSA  한 턴에 후보 질문 여러 개를 환자에게 묻고 그중 하나를 채택한다. 채택하지 않은 후보는 질문 수, not_recorded 비율,
        정보 도출 비율, 질문 수 축 어디에도 넣지 않는다 (부록 표 tableA1 만 예외로 후보를 본다).
  UoT   묻는 질문이 모두 대화에 들어가므로 모든 질문이 채택된 질문이다.

한 모델 안에서는 세 실행이 같은 판독기(sub_answer 프롬프트 + 선택지 글자 확률)를 쓴다. 그래서 "질문 전" 상태는
VoSA 의 턴 0 확률을 공통 출발점으로 쓴다. 같은 입력을 두 번 읽었을 때 확률이 얼마나 같은지는 table13 에 적는다.

상태
  Before questions              초기 정보만 본 판독기                              (VoSA confidence_trace[0])
  UoT answer (within Ω)         UoT 가 실제로 낸 답. 남은 후보 Ω 안에서만 고른다     (prediction, final_probs)
  UoT dialogue, read without Ω  UoT 대화 전체를 Ω 제한 없이 같은 판독기로 읽은 답    (dialogue_only_probs)
  VoSA                          VoSA 대화가 끝난 뒤의 판독기                        (confidence_trace[-1])
  Full information              환자 정보 전체를 본 판독기                          (full)
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_voa_models as A
from analyze_llama_methods import C_FULL, C_T0, C_UOT, DELTA_BINS, DELTA_COLORS, DELTA_INK, DELTA_LABELS, tv
from analyze_llama_methods import C_VOA as C_VOSA
from analyze_voa_models import (ANSWERED, AXIS, C_LOSS, INK, INK2, W2, auroc, boot_gap_closed, boot_mean_ci, build_idf, content_tokens, ece,
                                fact_recall, load_jsonl, mcnemar_exact, ptitle, save, to_latex, to_markdown, wilson)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ROOT = HERE.parent
OUT_DIR = RESULTS / "analysis_medqa_test"
DATA_FILE = ROOT / "dataset" / "medqa_test_convo.jsonl"
DATA_NAME = "MedQA test"

MODELS = {
    "gpt-6-luna": dict(vosa="gpt-6-luna/patient/voa_switch_margin_logprob_mean_tf_medqa_test_close_3_inclNR_20261209_133316",
                       uot="gpt-6-luna/uot/uot_medqa_test_medqa_options_mean_tf_inclNR_gpt-6-luna_20261208_153152",
                       full="gpt-6-luna/all_info/allinfo_medqa_test_all_close_gpt-6-luna_20261208_150943", reader="top-5 logprob (API)"),
    "Llama-3.1-8B": dict(vosa="llama-3.1-8b/patient/voa_switch_margin_logit_mean_tf_medqa_test_close_3_inclNR_20261207_131523",
                         uot="llama-3.1-8b/uot/uot_medqa_test_medqa_options_mean_tf_inclNR_llama-3.1-8b_20261208_110249",
                         full="llama-3.1-8b/all_info/allinfo_medqa_test_all_close_llama-3.1-8b_20261209_121358", reader="full logit (local)"),
    "Qwen2.5-7B": dict(vosa="qwen2.5-7b/patient/voa_switch_margin_logit_mean_tf_medqa_test_close_3_inclNR_20261207_231841", uot=None,
                       full="qwen2.5-7b/all_info/allinfo_medqa_test_all_close_qwen2.5-7b_20261209_121546", reader="full logit (local)"),
}

MAX_K = 10                       # 채택된 질문 수 축의 끝 (VoSA 와 UoT 의 max_turn)
STATES = ["t0", "uot", "uot_dlg", "vosa", "full"]
STATE_LABEL = {"t0": "Before questions", "uot": "UoT answer (within Ω)", "uot_dlg": "UoT dialogue, read without Ω",
               "vosa": "VoSA", "full": "Full information"}
STATE_STYLE = {"t0": dict(color=C_T0, marker="o", fill=True), "uot": dict(color=C_UOT, marker="s", fill=True),
               "uot_dlg": dict(color=C_UOT, marker="s", fill=False), "vosa": dict(color=C_VOSA, marker="o", fill=True),
               "full": dict(color=C_FULL, marker="D", fill=True)}
ANSWER_TYPES = ["yes", "no", "not_recorded"]
TYPE_LABEL = {"yes": "Yes", "no": "No", "not_recorded": "Not recorded"}
TYPE_COLOR = {"yes": "#00b894", "no": "#f2a600", "not_recorded": "#8a8a8a"}     # 범주형 3·4번 + 무채색(정보 없음)
GROUPS = [("Information-sensitive", False, True, "wrong before questions, correct with full information"),
          ("Robust", True, True, "correct before questions and with full information"),
          ("Misled by full information", True, False, "correct before questions, wrong with full information"),
          ("Unsolved", False, False, "wrong before questions and with full information")]
SAME_K = [1, 2, 3, 5, 10]        # 논문용 표에 넣는 질문 수
pct = lambda x: 100 * float(x)
A.TWO_DECIMALS |= {"Accepted Qs", "Answered among accepted", "UoT mean |Ω|", "Accepted questions per case", "Cum. answered among accepted",
                   "Candidate Qs asked (reference)"}


def state_cols(s: str) -> tuple:
    return f"{s}_correct", f"{s}_gold", f"{s}_conf"


def marker_kw(s: str) -> dict:
    st = STATE_STYLE[s]
    return dict(marker=st["marker"], color=st["color"] if st["fill"] else "#ffffff", edgecolor="#ffffff" if st["fill"] else st["color"],
                lw=0.8 if st["fill"] else 1.3)


def model_states(d: pd.DataFrame) -> list:
    return [s for s in STATES if not (s in ("uot", "uot_dlg") and not d.has_uot.any())]


# ======================================================================================= 케이스 단위 표
def build_cases(model: str, vosa: list, uot: list | None, full: list, data: dict, idf, idf0, cov_threshold: float = 0.5):
    """반환: 케이스 표, VoSA 궤적(채택된 질문 k 개 뒤의 상태), UoT 궤적(질문 k 개 뒤의 상태), 판독기 반복성 표, 채택된 질문 표."""
    V = {str(r["id"]): r for r in vosa}
    U = {str(r["id"]): r for r in uot} if uot else {}
    F = {str(r["id"]): r for r in full}
    assert set(V) == set(data), f"{model}: VoSA 케이스 집합이 데이터와 다릅니다"
    assert not U or set(U) == set(V), f"{model}: UoT 케이스 집합이 VoSA 와 다릅니다"
    assert set(F) == set(V), f"{model}: 전체 정보 케이스 집합이 VoSA 와 다릅니다"
    ids = sorted(V, key=lambda x: (len(x), x))
    n = len(ids)
    keys = ("correct", "gold", "conf", "active", "cov", "answered", "agree_full", "tv_full")
    vt = {k: np.zeros((n, MAX_K + 1)) for k in keys}
    ut = None
    if U:
        ut = {k: np.zeros((n, MAX_K + 1)) for k in ("surv", "size", "correct", "gold", "conf", "active")}
        ut["elim"] = Counter()
    rows, n_flag, rep, acc_rows = [], 0, [], []
    for r, i in enumerate(ids):
        v, fr = V[i], F[i]
        g = v["answer_idx"]
        assert g == data[i]["answer_idx"] == fr["answer_idx"]
        trace = v["confidence_trace"]
        t0, tf = trace[0], trace[-1]
        facts = [set(content_tokens(f)) for f in data[i]["atomic_facts"]]

        def cov(answers):
            toks = set(w for a in answers for w in content_tokens(a))
            return float(np.mean([fact_recall(f, toks, idf, idf0) >= cov_threshold for f in facts])) if facts else np.nan

        # ---- 채택된 질문: 턴마다 채택 후보(candidates) 중 selected 인 것. 그 응답을 더한 뒤의 판독기 상태가 trace[k]
        accepted = []
        for t in v["turns"]:
            if not t["candidates"]:
                continue
            labs = [c["label"] for c in t["candidates"]]
            sel = next(c for c in t["candidates"] if c.get("selected"))
            k = len(accepted) + 1
            prev, cur = trace[k - 1], trace[k]
            has_ans, has_nr = any(l in ANSWERED for l in labs), any(l == "not_recorded" for l in labs)
            accepted.append(sel)
            acc_rows.append(dict(
                model=model, id=i, turn=t["turn"], k=k, label=sel["label"], carried=bool(sel.get("carried")), question=sel["question"],
                candidates_available="both" if has_ans and has_nr else ("answered only" if has_ans else "not recorded only"),
                d_gold=cur["probs"][g] - prev["probs"][g], d_conf=cur["confidence"] - prev["confidence"], tv=tv(cur["probs"], prev["probs"]),
                answer_changed=cur["pred"] != prev["pred"],
                wrong_to_correct=prev["pred"] != g and cur["pred"] == g, correct_to_wrong=prev["pred"] == g and cur["pred"] != g))
        assert len(accepted) == v["n_selected"] == len(trace) - 1, f"{model} {i}: 채택 수와 confidence_trace 길이가 맞지 않습니다"
        ans_acc = [c["answer"] for c in accepted if c["label"] in ANSWERED]
        n_nr = sum(c["label"] == "not_recorded" for c in accepted)
        for k in range(MAX_K + 1):                                   # 끝난 케이스는 마지막 상태 유지
            kk = min(k, len(accepted))
            s = trace[kk]
            part = accepted[:kk]
            vt["correct"][r, k] = s["pred"] == g; vt["gold"][r, k] = s["probs"][g]; vt["conf"][r, k] = s["confidence"]
            vt["active"][r, k] = k <= len(accepted)
            vt["cov"][r, k] = cov([c["answer"] for c in part if c["label"] in ANSWERED])
            vt["answered"][r, k] = sum(c["label"] in ANSWERED for c in part)
            vt["agree_full"][r, k] = s["pred"] == fr["prediction"]; vt["tv_full"][r, k] = tv(s["probs"], fr["probs"])

        row = dict(
            model=model, id=i, gold=g, has_uot=bool(U),
            t0_pred=t0["pred"], t0_correct=t0["pred"] == g, t0_gold=t0["probs"][g], t0_conf=t0["confidence"],
            vosa_pred=tf["pred"], vosa_correct=bool(v["correct"]), vosa_gold=tf["probs"][g], vosa_conf=tf["confidence"],
            vosa_ever=any(s["pred"] == g for s in trace), vosa_tv=tv(tf["probs"], t0["probs"]),
            vosa_q=len(accepted), vosa_ans=len(ans_acc), vosa_nr=n_nr, vosa_cov=cov(ans_acc), vosa_stop=v["stop_reason"],
            vosa_candidates_asked=v["n_patient_questions"],          # 참고용: 채택하지 않은 후보까지 포함해 환자에게 물은 질문 수
            full_pred=fr["prediction"], full_correct=bool(fr["correct"]), full_gold=fr["gold_prob"], full_conf=fr["confidence"],
            full_tv=tv(fr["probs"], t0["probs"]), t0_tv_full=tv(t0["probs"], fr["probs"]), vosa_tv_full=tv(tf["probs"], fr["probs"]))
        if U:
            u = U[i]
            assert g == u["answer_idx"]
            m = {nm: l for l, nm in u["options"].items()}
            om0, omf = [m[x] for x in u["omega_init"]], [m[x] for x in u["omega_final"]]
            n_flag += (g in omf) != bool(u["gold_in_omega_final"])
            dp = u["dialogue_only_probs"]
            fp = u.get("final_probs") or {u["prediction"]: 1.0}            # Ω 가 1개로 결정된 경우는 그 답에 1
            states = [om0]
            for t in u["turns"]:
                nb, na = [m[x] for x in t["omega_before"]], [m[x] for x in t["omega_after"]]
                if g in nb and g not in na:
                    ut["elim"][(t["type"], t["answer_label"])] += 1
                states.append(na)
            pt = u["prob_trace"]
            for k in range(MAX_K + 1):
                s = states[min(k, len(states) - 1)]
                p = pt[min(k, len(pt) - 1)]
                pr = p.get("probs") or {p["pred"]: 1.0}
                ut["surv"][r, k] = g in s; ut["size"][r, k] = len(s); ut["active"][r, k] = k <= u["n_questions"]
                ut["correct"][r, k] = p["pred"] == g; ut["gold"][r, k] = pr.get(g, 0.0); ut["conf"][r, k] = max(pr.values())
            if len(pt[0]["letters"]) == len(u["options"]):                 # 같은 입력(질문 전, 선택지 전체)을 두 실행이 각각 읽은 값
                p0 = pt[0].get("probs") or {pt[0]["pred"]: 1.0}
                rep.append(dict(model=model, id=i, same_answer=pt[0]["pred"] == t0["pred"], tv=tv(p0, t0["probs"]),
                                d_gold=abs(p0.get(g, 0.0) - t0["probs"][g])))
            row.update(dict(
                uot_pred=u["prediction"], uot_correct=bool(u["correct"]), uot_gold=fp.get(g, 0.0), uot_conf=max(fp.values()),
                uot_dlg_pred=u["prediction_dialogue_only"], uot_dlg_correct=bool(u["correct_dialogue_only"]), uot_dlg_gold=dp[g],
                uot_dlg_conf=max(dp.values()), uot_dlg_tv=tv(dp, t0["probs"]), uot_tv=tv(fp, t0["probs"]),
                uot_q=u["n_questions"], uot_ans=u["n_yes"] + u["n_no"], uot_nr=u["n_not_recorded"], uot_stop=u["stop_reason"],
                uot_source=u["prediction_source"], uot_cov=cov([t["answer"] for t in u["turns"] if t["answer_label"] in ANSWERED]),
                om0=len(om0), omf=len(omf), gold_in_om0=g in om0, gold_in_omf=g in omf, t0_pred_in_omf=t0["pred"] in omf,
                uot_dlg_tv_full=tv(dp, fr["probs"]), uot_tv_full=tv(fp, fr["probs"])))
        rows.append(row)
    d = pd.DataFrame(rows)
    msg = (f"[check] {model}: before {d.t0_correct.mean():.4f} | VoSA {d.vosa_correct.mean():.4f} with {d.vosa_q.mean():.2f} accepted questions "
           f"({d.vosa_candidates_asked.mean():.2f} candidates asked) | full information {d.full_correct.mean():.4f}")
    if U:
        msg += (f" | UoT {d.uot_correct.mean():.4f} (dialogue only {d.uot_dlg_correct.mean():.4f}) with {d.uot_q.mean():.2f} questions | "
                f"gold_in_omega_final flag differs from exact option matching in {n_flag} cases")
    print(msg)
    return d, vt, ut, pd.DataFrame(rep), pd.DataFrame(acc_rows)


# ======================================================================================= 요약 표
def summarize(cases: dict, vts: dict, uts: dict, acc: pd.DataFrame, rep: pd.DataFrame) -> dict:
    T = {}
    models = list(cases)

    # ---- 1. 모델 × 상태별 성능·확률 (질문 수는 채택된 질문만)
    rows = []
    for mname in models:
        x = cases[mname]
        n = len(x)
        for s in model_states(x):
            ck, gk, fk = state_cols(s)
            ok, gp, cf = x[ck].astype(bool), x[gk].astype(float), x[fk].astype(float)
            lo, hi = wilson(int(ok.sum()), n)
            g_lo, g_hi = boot_mean_ci(gp)
            c_lo, c_hi = boot_mean_ci(cf)
            a0, af = x.t0_correct.mean(), x.full_correct.mean()
            g0, gf = x.t0_gold.mean(), x.full_gold.mean()
            gc_lo, gc_hi = boot_gap_closed(x.t0_correct, ok, x.full_correct) if s not in ("t0", "full") else (np.nan, np.nan)
            q = {"t0": (0.0, 0.0, np.nan, 0.0), "vosa": (x.vosa_q.mean(), x.vosa_ans.mean(), x.vosa_nr.sum() / max(1, x.vosa_q.sum()), x.vosa_cov.mean()),
                 "full": (np.nan, np.nan, np.nan, 1.0)}
            if x.has_uot.any():
                q["uot"] = q["uot_dlg"] = (x.uot_q.mean(), x.uot_ans.mean(), x.uot_nr.sum() / max(1, x.uot_q.sum()), x.uot_cov.mean())
            rows.append({"Model": mname, "State": STATE_LABEL[s], "N": n, "Accuracy (%)": pct(ok.mean()), "Acc CI lo": pct(lo), "Acc CI hi": pct(hi),
                         "Δ accuracy vs before (pp)": pct(ok.mean() - a0), "Accuracy gap closed (%)": pct((ok.mean() - a0) / (af - a0)),
                         "Gap CI lo": pct(gc_lo) if gc_lo == gc_lo else np.nan, "Gap CI hi": pct(gc_hi) if gc_hi == gc_hi else np.nan,
                         "Mean P(gold) (%)": pct(gp.mean()), "P(gold) CI lo": pct(g_lo), "P(gold) CI hi": pct(g_hi),
                         "Δ P(gold) vs before (pp)": pct(gp.mean() - g0), "P(gold) gap closed (%)": pct((gp.mean() - g0) / (gf - g0)),
                         "Mean confidence (%)": pct(cf.mean()), "Conf CI lo": pct(c_lo), "Conf CI hi": pct(c_hi),
                         "Confidence − accuracy (pp)": pct(cf.mean() - ok.mean()), "ECE": ece(cf, ok), "AUROC (conf → correct)": auroc(cf, ok),
                         "Accepted Qs": q[s][0], "Answered among accepted": q[s][1],
                         "Not recorded among accepted (%)": pct(q[s][2]) if q[s][2] == q[s][2] else np.nan, "Fact coverage (%)": pct(q[s][3]),
                         "Candidate Qs asked (reference)": x.vosa_candidates_asked.mean() if s == "vosa" else np.nan})
    T["table1_states"] = pd.DataFrame(rows)

    # ---- 2. 짝 비교
    rows = []
    for mname in models:
        x = cases[mname]
        pairs = [("vosa", "t0"), ("full", "t0"), ("full", "vosa")]
        if x.has_uot.any():
            pairs = [("vosa", "t0"), ("uot", "t0"), ("uot_dlg", "t0"), ("vosa", "uot"), ("vosa", "uot_dlg"), ("uot_dlg", "uot"),
                     ("full", "t0"), ("full", "vosa"), ("full", "uot_dlg"), ("full", "uot")]
        for a, b in pairs:
            ca, cb = x[state_cols(a)[0]].astype(bool), x[state_cols(b)[0]].astype(bool)
            oa, ob = int((ca & ~cb).sum()), int((~ca & cb).sum())
            rows.append({"Model": mname, "A": STATE_LABEL[a], "B": STATE_LABEL[b], "N": len(x), "Both correct": int((ca & cb).sum()),
                         "Only A": oa, "Only B": ob, "Neither": int((~ca & ~cb).sum()),
                         "Acc diff A−B (pp)": pct(ca.mean() - cb.mean()), "McNemar p": mcnemar_exact(oa, ob)})
    T["table2_paired"] = pd.DataFrame(rows)

    # ---- 3. 케이스별 정답 확률 변화 (질문 전 대비)
    rows = []
    for mname in models:
        x = cases[mname]
        for s in model_states(x)[1:]:
            gk = state_cols(s)[1]
            dl = x[gk].astype(float) - x.t0_gold
            mv = x[f"{s}_tv"].astype(float)
            lo, hi = boot_mean_ci(dl)
            share = pd.cut(dl, DELTA_BINS, labels=DELTA_LABELS).value_counts(normalize=True)
            row = {"Model": mname, "State": STATE_LABEL[s], "N": len(x), "Mean Δ P(gold) (pp)": pct(dl.mean()), "CI lo": pct(lo), "CI hi": pct(hi),
                   "Median Δ P(gold) (pp)": pct(dl.median()), "Mean |Δ P(gold)| (pp)": pct(dl.abs().mean()),
                   "TV from before": mv.mean(), "Directed share (%)": pct(dl.mean() / mv.mean()) if mv.mean() > 0 else np.nan}
            row.update({f"{lab} (%)": pct(share.get(lab, 0.0)) for lab in DELTA_LABELS})
            rows.append(row)
    T["table3_delta_pgold"] = pd.DataFrame(rows)

    # ---- 4. VoSA: 채택된 질문 k 개 뒤의 판독기 (끝난 케이스는 마지막 상태 유지)
    rows = []
    for mname in models:
        vt = vts[mname]
        nn = vt["correct"].shape[0]
        for k in range(MAX_K + 1):
            a_lo, a_hi = wilson(int(vt["correct"][:, k].sum()), nn)
            g_lo, g_hi = boot_mean_ci(vt["gold"][:, k], n_boot=1000, seed=k)
            c_lo, c_hi = boot_mean_ci(vt["conf"][:, k], n_boot=1000, seed=k)
            pk = max(k - 1, 0)
            rows.append({"Model": mname, "Accepted questions": k, "Active (%)": pct(vt["active"][:, k].mean()),
                         "Accuracy (%)": pct(vt["correct"][:, k].mean()), "Acc CI lo": pct(a_lo), "Acc CI hi": pct(a_hi),
                         "Δ accuracy (pp)": pct(vt["correct"][:, k].mean() - vt["correct"][:, pk].mean()),
                         "Mean P(gold) (%)": pct(vt["gold"][:, k].mean()), "P(gold) CI lo": pct(g_lo), "P(gold) CI hi": pct(g_hi),
                         "Δ P(gold) (pp)": pct(vt["gold"][:, k].mean() - vt["gold"][:, pk].mean()),
                         "Mean confidence (%)": pct(vt["conf"][:, k].mean()), "Conf CI lo": pct(c_lo), "Conf CI hi": pct(c_hi),
                         "Δ confidence (pp)": pct(vt["conf"][:, k].mean() - vt["conf"][:, pk].mean()),
                         "Cum. answered among accepted": vt["answered"][:, k].mean(), "Cum. fact coverage (%)": pct(np.nanmean(vt["cov"][:, k])),
                         "Same answer as full information (%)": pct(vt["agree_full"][:, k].mean()), "TV to full information": vt["tv_full"][:, k].mean()})
    T["table4_vosa_by_accepted_question"] = pd.DataFrame(rows)

    # ---- 5. UoT: 질문 k 개 뒤에 멈췄다면 낼 답 (Ω 안에서 고름, 끝난 케이스는 마지막 상태 유지)
    rows = []
    for mname in models:
        ut = uts[mname]
        if ut is None:
            continue
        nn = ut["correct"].shape[0]
        for k in range(MAX_K + 1):
            a_lo, a_hi = wilson(int(ut["correct"][:, k].sum()), nn)
            g_lo, g_hi = boot_mean_ci(ut["gold"][:, k], n_boot=1000, seed=k)
            rows.append({"Model": mname, "Accepted questions": k, "Active (%)": pct(ut["active"][:, k].mean()),
                         "Accuracy (%)": pct(ut["correct"][:, k].mean()), "Acc CI lo": pct(a_lo), "Acc CI hi": pct(a_hi),
                         "Mean P(gold) (%)": pct(ut["gold"][:, k].mean()), "P(gold) CI lo": pct(g_lo), "P(gold) CI hi": pct(g_hi),
                         "Mean confidence (%)": pct(ut["conf"][:, k].mean()), "Gold in Ω (%)": pct(ut["surv"][:, k].mean()),
                         "UoT mean |Ω|": ut["size"][:, k].mean()})
    T["table5_uot_by_question"] = pd.DataFrame(rows)

    # ---- 6. 같은 수의 채택된 질문 뒤: VoSA 대 UoT (같은 케이스, 끝난 케이스는 마지막 상태 유지)
    rows = []
    for mname in models:
        vt, ut = vts[mname], uts[mname]
        if ut is None:
            continue
        for k in range(MAX_K + 1):
            cv, cu = vt["correct"][:, k].astype(bool), ut["correct"][:, k].astype(bool)
            ov, ou = int((cv & ~cu).sum()), int((~cv & cu).sum())
            rows.append({"Model": mname, "Accepted questions": k, "VoSA accuracy (%)": pct(cv.mean()), "UoT answer accuracy (%)": pct(cu.mean()),
                         "Difference (pp)": pct(cv.mean() - cu.mean()), "Only VoSA correct": ov, "Only UoT correct": ou, "McNemar p": mcnemar_exact(ov, ou),
                         "VoSA mean P(gold) (%)": pct(vt["gold"][:, k].mean()), "UoT mean P(gold) (%)": pct(ut["gold"][:, k].mean()),
                         "VoSA still asking (%)": pct(vt["active"][:, k].mean()), "UoT still asking (%)": pct(ut["active"][:, k].mean())})
    T["table6_same_number_of_questions"] = pd.DataFrame(rows)

    # ---- 7. VoSA 가 채택한 질문 하나의 확률 변화 (순서별, 응답 종류별)
    rows = []
    for mname in models:
        a = acc[acc.model == mname]
        n_case = len(cases[mname])
        groups = [("All accepted questions", a)] + [(f"Accepted question #{k}", a[a.k == k]) for k in (1, 2, 3)]
        groups += [("Accepted question #4–5", a[a.k.between(4, 5)]), ("Accepted question #6–10", a[a.k >= 6])]
        groups += [(f"Answer: {TYPE_LABEL[l].lower()}", a[a.label == l]) for l in ANSWER_TYPES]
        for name, g in groups:
            if not len(g):
                continue
            lo, hi = boot_mean_ci(g.d_gold)
            rows.append({"Model": mname, "Group": name, "N": len(g), "Accepted questions per case": len(g) / n_case,
                         "Mean Δ P(gold) (pp)": pct(g.d_gold.mean()), "CI lo": pct(lo), "CI hi": pct(hi),
                         "Contribution to total Δ P(gold) (pp per case)": pct(g.d_gold.sum() / n_case),
                         "Mean |Δ P(gold)| (pp)": pct(g.d_gold.abs().mean()), "Mean TV moved": g.tv.mean(), "Mean Δ confidence (pp)": pct(g.d_conf.mean()),
                         "P(gold) up > 1 pp (%)": pct((g.d_gold > 0.01).mean()), "Within ±1 pp (%)": pct((g.d_gold.abs() <= 0.01).mean()),
                         "P(gold) down > 1 pp (%)": pct((g.d_gold < -0.01).mean()), "Answer changed (%)": pct(g.answer_changed.mean()),
                         "Wrong→correct (%)": pct(g.wrong_to_correct.mean()), "Correct→wrong (%)": pct(g.correct_to_wrong.mean())})
    T["table7_vosa_accepted_questions"] = pd.DataFrame(rows)

    # ---- 8. VoSA 종료 사유별
    rows = []
    for mname in models:
        x = cases[mname]
        for stop in ("doctor_sufficient", "no_question", "max_turn"):
            g = x[x.vosa_stop == stop]
            if not len(g):
                continue
            rows.append({"Model": mname, "Stop reason": stop, "N": len(g), "Share (%)": pct(len(g) / len(x)), "Accepted Qs": g.vosa_q.mean(),
                         "Not recorded among accepted (%)": pct(g.vosa_nr.sum() / max(1, g.vosa_q.sum())), "Before questions (%)": pct(g.t0_correct.mean()),
                         "VoSA (%)": pct(g.vosa_correct.mean()), "Full information (%)": pct(g.full_correct.mean()),
                         "VoSA mean Δ P(gold) (pp)": pct((g.vosa_gold - g.t0_gold).mean())})
    T["table8_vosa_by_stop_reason"] = pd.DataFrame(rows)

    # ---- 9. UoT: 정답 선택지가 Ω 에서 빠진 지점
    rows = []
    for mname in models:
        x, ut = cases[mname], uts[mname]
        if ut is None:
            continue
        n, el = len(x), ut["elim"]
        parts = [("Removed by the initial filter (before any question)", int((~x.gold_in_om0).sum())),
                 ("Removed after a UoT question answered yes", el.get(("uot", "yes"), 0)), ("Removed after a UoT question answered no", el.get(("uot", "no"), 0)),
                 ("Removed after a tiebreak question", sum(v for (ty, _), v in el.items() if ty == "tiebreak")),
                 ("Still in the final Ω", int(x.gold_in_omf.sum()))]
        rows += [{"Model": mname, "Where the gold option went": k, "Cases": v, "Share (%)": pct(v / n)} for k, v in parts]
    T["table9_uot_gold_in_omega"] = pd.DataFrame(rows)

    # ---- 10. UoT: 정답이 Ω 에 남았는지, 최종 Ω 크기, 종료 사유별
    rows = []
    for mname in models:
        x = cases[mname]
        if not x.has_uot.any():
            continue
        groups = [("Gold option still in final Ω", x[x.gold_in_omf]), ("Gold option removed from Ω", x[~x.gold_in_omf]),
                  ("Final Ω has 1 option", x[x.omf == 1]), ("Final Ω has 2 options", x[x.omf == 2]), ("Final Ω has 3–4 options", x[x.omf >= 3])]
        groups += [(f"Stop: {s}", x[x.uot_stop == s]) for s in ("omega_single", "omega_two", "max_turn", "no_question")]
        for name, g in groups:
            if not len(g):
                continue
            rows.append({"Model": mname, "Group": name, "N": len(g), "Share (%)": pct(len(g) / len(x)), "Before questions (%)": pct(g.t0_correct.mean()),
                         "UoT answer (%)": pct(g.uot_correct.mean()), "UoT dialogue, read without Ω (%)": pct(g.uot_dlg_correct.mean()),
                         "VoSA (%)": pct(g.vosa_correct.mean()), "Full information (%)": pct(g.full_correct.mean()),
                         "Gold in final Ω (%)": pct(g.gold_in_omf.mean()), "Accepted Qs": g.uot_q.mean(),
                         "Mean Δ P(gold), UoT dialogue (pp)": pct((g.uot_dlg_gold - g.t0_gold).mean())})
    T["table10_uot_groups"] = pd.DataFrame(rows)

    # ---- 11. 전체 정보 대비
    rows = []
    for mname in models:
        x = cases[mname]
        a0, af, g0, gf = x.t0_correct.mean(), x.full_correct.mean(), x.t0_gold.mean(), x.full_gold.mean()
        for s in model_states(x):
            ck, gk, _ = state_cols(s)
            ok = x[ck].astype(bool)
            lo, hi = boot_gap_closed(x.t0_correct, ok, x.full_correct) if s not in ("t0", "full") else (np.nan, np.nan)
            rows.append({"Model": mname, "State": STATE_LABEL[s], "N": len(x), "Accuracy (%)": pct(ok.mean()),
                         "Accuracy gap closed (%)": pct((ok.mean() - a0) / (af - a0)), "Gap CI lo": pct(lo) if lo == lo else np.nan,
                         "Gap CI hi": pct(hi) if hi == hi else np.nan, "Mean P(gold) (%)": pct(x[gk].mean()),
                         "P(gold) gap closed (%)": pct((x[gk].mean() - g0) / (gf - g0)),
                         "Same answer as full information (%)": pct((x[f"{s}_pred"] == x.full_pred).mean()),
                         "TV to full information": x[f"{s}_tv_full"].mean() if s != "full" else 0.0})
    T["table11_vs_full_information"] = pd.DataFrame(rows)

    # ---- 12. 질문 전·전체 정보의 정오로 나눈 케이스 묶음
    rows = []
    for mname in models:
        x = cases[mname]
        for name, c0, cf_, desc in GROUPS:
            g = x[(x.t0_correct == c0) & (x.full_correct == cf_)]
            row = {"Model": mname, "Case group": name, "Definition": desc, "N": len(g), "Share (%)": pct(len(g) / len(x)),
                   "VoSA correct (%)": pct(g.vosa_correct.mean()), "VoSA ever correct (%)": pct(g.vosa_ever.mean()),
                   "VoSA mean Δ P(gold) (pp)": pct((g.vosa_gold - g.t0_gold).mean()), "VoSA accepted Qs": g.vosa_q.mean()}
            if x.has_uot.any():
                row.update({"UoT answer correct (%)": pct(g.uot_correct.mean()), "UoT dialogue correct (%)": pct(g.uot_dlg_correct.mean())})
            rows.append(row)
    T["table12_case_groups"] = pd.DataFrame(rows)

    # ---- 13. 같은 입력을 두 번 읽었을 때 (질문 전, 선택지 전체: VoSA 턴 0 대 UoT 턴 0)
    rows = []
    for mname in models:
        r = rep[rep.model == mname] if len(rep) else rep
        if not len(r):
            continue
        rows.append({"Model": mname, "Reader": MODELS.get(mname, {}).get("reader", ""), "Cases read twice": len(r), "Same answer (%)": pct(r.same_answer.mean()),
                     "Mean TV between the two reads": r.tv.mean(), "Mean |Δ P(gold)| (pp)": pct(r.d_gold.mean()), "TV > 0.1 (%)": pct((r.tv > 0.1).mean())})
    T["table13_reader_repeatability"] = pd.DataFrame(rows)

    # ---- 부록. VoSA: 그 턴의 후보에 어떤 응답이 있었는지에 따라 무엇을 채택했나 (채택하지 않은 후보를 보는 유일한 표)
    rows = []
    for mname in models:
        a = acc[acc.model == mname]
        for av in ("both", "answered only", "not recorded only"):
            g = a[a.candidates_available == av]
            if not len(g):
                continue
            nr, an = g[g.label == "not_recorded"], g[g.label != "not_recorded"]
            rows.append({"Model": mname, "Candidates in the turn": av, "Turns": len(g), "Share of turns (%)": pct(len(g) / len(a)),
                         "Accepted a not-recorded answer (%)": pct(len(nr) / len(g)),
                         "Mean Δ P(gold) when an answered one was accepted (pp)": pct(an.d_gold.mean()) if len(an) else np.nan,
                         "Mean Δ P(gold) when a not-recorded one was accepted (pp)": pct(nr.d_gold.mean()) if len(nr) else np.nan})
    T["tableA1_vosa_candidates_available"] = pd.DataFrame(rows)
    return T


def paper_tables(T: dict) -> dict:
    P = {}
    t = T["table1_states"]
    f0 = lambda v: "–" if v != v else f"{v:.0f}"
    P["paper1_main"] = pd.DataFrame({
        "Model": t["Model"], "State": t["State"],
        "Accuracy (%) [95% CI]": [f"{a:.1f} [{lo:.1f}, {hi:.1f}]" for a, lo, hi in zip(t["Accuracy (%)"], t["Acc CI lo"], t["Acc CI hi"])],
        "Gap closed (%) [95% CI]": ["–" if s in (STATE_LABEL["t0"], STATE_LABEL["full"]) else f"{g:.0f} [{f0(lo)}, {f0(hi)}]"
                                    for s, g, lo, hi in zip(t["State"], t["Accuracy gap closed (%)"], t["Gap CI lo"], t["Gap CI hi"])],
        "Mean P(gold) (%)": t["Mean P(gold) (%)"], "Mean confidence (%)": t["Mean confidence (%)"], "ECE": t["ECE"],
        "Accepted Qs": t["Accepted Qs"], "Not recorded among accepted (%)": t["Not recorded among accepted (%)"]})
    t = T["table3_delta_pgold"]
    P["paper2_delta_pgold"] = t[["Model", "State", "Mean Δ P(gold) (pp)", "Mean |Δ P(gold)| (pp)", "TV from before", "Directed share (%)"] +
                                [f"{lab} (%)" for lab in DELTA_LABELS]]
    t = T["table7_vosa_accepted_questions"]
    P["paper3_vosa_answer_types"] = t[t.Group.str.startswith("Answer:") | (t.Group == "All accepted questions")][
        ["Model", "Group", "N", "Accepted questions per case", "Mean Δ P(gold) (pp)", "Contribution to total Δ P(gold) (pp per case)", "Mean TV moved",
         "Answer changed (%)", "Wrong→correct (%)", "Correct→wrong (%)"]].reset_index(drop=True)
    P["paper4_uot_gold_in_omega"] = T["table9_uot_gold_in_omega"]
    t = T["table12_case_groups"]
    P["paper5_case_groups"] = t[[c for c in ["Model", "Case group", "N", "Share (%)", "UoT answer correct (%)", "UoT dialogue correct (%)", "VoSA correct (%)",
                                             "VoSA ever correct (%)"] if c in t.columns]]
    t = T["table6_same_number_of_questions"]
    if len(t):
        P["paper6_same_number_of_questions"] = t[t["Accepted questions"].isin(SAME_K)][
            ["Model", "Accepted questions", "VoSA accuracy (%)", "UoT answer accuracy (%)", "Difference (pp)", "McNemar p"]].reset_index(drop=True)
    return P


CAPTIONS = {
    "table1_states": f"{DATA_NAME}: accuracy, probability of the gold option and confidence of each model's reader under each information state. Gap closed = (state − before questions) / (full information − before questions). Questions are accepted questions only: for VoSA the one question accepted per turn, for UoT every question it asked. 'Candidate Qs asked' is given for reference only.",
    "table2_paired": "Paired comparisons of correctness on the same cases (exact McNemar test).",
    "table3_delta_pgold": "Per-case change in the probability of the gold option relative to the state before questions. TV: total variation distance of the option distribution from the state before questions. Directed share: mean Δ P(gold) divided by mean TV.",
    "table4_vosa_by_accepted_question": "VoSA: state of the reader after k accepted questions (a case that has stopped keeps its last state). Fact coverage uses the answered accepted questions only.",
    "table5_uot_by_question": "UoT: the answer it would give if it stopped after k questions (chosen within the candidate set Ω), and the candidate set. Every UoT question is an accepted question.",
    "table6_same_number_of_questions": "VoSA and UoT after the same number of accepted questions, on the same cases (a case that has stopped keeps its last state; exact McNemar test).",
    "table7_vosa_accepted_questions": "VoSA: change caused by one accepted question, by order and by the patient's answer. Contribution = sum of Δ P(gold) over the group divided by the number of cases; the contributions of the three answer types add up to the total change.",
    "table8_vosa_by_stop_reason": "VoSA: accuracy and accepted questions by stop reason.",
    "table9_uot_gold_in_omega": "UoT: where the gold option left the candidate set Ω.",
    "table10_uot_groups": "UoT: accuracy by whether the gold option stayed in Ω, by the size of the final Ω and by stop reason.",
    "table11_vs_full_information": "Against the full-information run of the same reader.",
    "table12_case_groups": "Cases grouped by whether the reader is correct before questions and with full information.",
    "table13_reader_repeatability": "The same input (initial information, all options) read in two separate runs: VoSA turn 0 and UoT turn 0.",
    "tableA1_vosa_candidates_available": "Appendix. VoSA: which kind of answer was accepted, by the kinds of answers among the candidates of the turn. This is the only table that looks at candidates that were not accepted.",
    "paper1_main": f"{DATA_NAME}: the same reader under five information states. Questions are accepted questions.",
    "paper2_delta_pgold": "Per-case change in the probability of the gold option relative to the state before questions.",
    "paper3_vosa_answer_types": "VoSA: effect of one accepted question by the patient's answer type.",
    "paper4_uot_gold_in_omega": "UoT: where the gold option left the candidate set Ω.",
    "paper5_case_groups": "Accuracy within case groups defined by the reader before questions and with full information.",
    "paper6_same_number_of_questions": "Accuracy of VoSA and UoT after the same number of accepted questions.",
}


# ======================================================================================= figure
def make_figures(cases, vts, uts, T, out: Path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    A.setup_style()
    fd = out / "figdata"
    models = list(cases)
    t1, t2, t3, t4, t5, t7 = (T[k] for k in ("table1_states", "table2_paired", "table3_delta_pgold", "table4_vosa_by_accepted_question",
                                             "table5_uot_by_question", "table7_vosa_accepted_questions"))
    n_case = {m: len(cases[m]) for m in models}
    minus = lambda s: s.replace("-", "−")
    methods = ["uot", "uot_dlg", "vosa"]

    def state_handle(s, size=5.5):
        st = STATE_STYLE[s]
        return Line2D([0], [0], marker=st["marker"], color="none", markerfacecolor=st["color"] if st["fill"] else "#ffffff",
                      markeredgecolor="#ffffff" if st["fill"] else st["color"], markeredgewidth=0.8 if st["fill"] else 1.3,
                      markersize=size, label=STATE_LABEL[s])

    # -------------------------------------------------------------- Fig 1. 질문 전과 전체 정보 사이에서의 위치
    fig, axes = plt.subplots(2, 1, figsize=(W2, 3.9), gridspec_kw=dict(hspace=0.62))
    ypos = {m: len(models) - 1 - i for i, m in enumerate(models)}
    for ax, (col, title, gapcol), tag in zip(axes, [("Accuracy (%)", "Accuracy", "Accuracy gap closed (%)"),
                                                     ("Mean P(gold) (%)", "Probability of the gold option", "P(gold) gap closed (%)")], "ab"):
        xs_all = []
        for m in models:
            g = t1[t1.Model == m].set_index("State")
            y = ypos[m]
            v0, vf = float(g.loc[STATE_LABEL["t0"], col]), float(g.loc[STATE_LABEL["full"], col])
            ax.plot([v0, vf], [y, y], color="#e0e0e0", lw=5, solid_capstyle="butt", zorder=1)
            ax.plot([v0, v0], [y - 0.2, y + 0.2], color=C_T0, lw=1.8, zorder=3)
            ax.plot([vf, vf], [y - 0.2, y + 0.2], color=C_FULL, lw=1.8, zorder=3)
            ax.text(v0 - 0.7, y - 0.22, f"{v0:.1f}", fontsize=7, color=INK2, ha="right", va="top")
            ax.text(vf + 0.7, y - 0.22, f"{vf:.1f}", fontsize=7, color=INK, ha="left", va="top")
            xs_all += [v0, vf]
            for s in methods:
                if STATE_LABEL[s] not in g.index:
                    continue
                v = float(g.loc[STATE_LABEL[s], col])
                xs_all.append(v)
                ax.scatter([v], [y], s=34, zorder=5, **marker_kw(s))
                above = s != "uot"                                     # 가까이 붙는 두 UoT 값은 위아래로 나눠 적는다
                ax.text(v, y + (0.2 if above else -0.22), f"{v:.1f}", fontsize=7, color=INK, ha="center", va="bottom" if above else "top")
            gv = float(g.loc[STATE_LABEL["vosa"], gapcol])
            ax.text(1.005, y, f"VoSA closes {gv:.0f}%\nof the gap", fontsize=6.8, color=INK2, ha="left", va="center", transform=ax.get_yaxis_transform())
        ax.set(yticks=[ypos[m] for m in models], ylim=(-0.65, len(models) - 0.35), xlim=(min(xs_all) - 5, max(xs_all) + 5), xlabel=f"{title} (%)")
        ax.set_yticklabels(models, color=INK, fontsize=7.8)
        ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
        ax.spines["left"].set_visible(False)
        ptitle(ax, tag, title)
    h = [Line2D([0], [0], color=C_T0, lw=1.8, label=STATE_LABEL["t0"])] + [state_handle(s) for s in methods] + \
        [Line2D([0], [0], color=C_FULL, lw=1.8, label=STATE_LABEL["full"])]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.95), ncol=5, columnspacing=1.2, handlelength=1.2)
    save(fig, out, "fig1_between_bounds")
    t1.to_csv(fd / "fig1_between_bounds.csv", index=False)

    # -------------------------------------------------------------- Fig 2. 채택된 질문 수에 따른 정확도·정답 확률·confidence (모델별)
    fig, axes = plt.subplots(3, len(models), figsize=(W2, 5.6), sharex=True, gridspec_kw=dict(wspace=0.36, hspace=0.2))
    axes = axes.reshape(3, len(models))
    rows_ = [("Accuracy (%)", "Acc CI lo", "Acc CI hi", "t0_correct", "full_correct", "uot_dlg_correct"),
             ("Mean P(gold) (%)", "P(gold) CI lo", "P(gold) CI hi", "t0_gold", "full_gold", "uot_dlg_gold"),
             ("Mean confidence (%)", "Conf CI lo", "Conf CI hi", "t0_conf", "full_conf", "uot_dlg_conf")]
    for j, m in enumerate(models):
        x, g4 = cases[m], t4[t4.Model == m]
        g5 = t5[t5.Model == m] if len(t5) else t5
        for i, (col, lo, hi, c0, cf_, cd) in enumerate(rows_):
            ax = axes[i, j]
            v0, vf = pct(x[c0].mean()), pct(x[cf_].mean())
            ax.axhline(v0, color=C_T0, lw=1.1, zorder=2)
            ax.axhline(vf, color=C_FULL, lw=1.1, ls=(0, (4, 2)), zorder=2)
            xq = g4["Accepted questions"].to_numpy()
            ax.fill_between(xq, g4[lo], g4[hi], color=C_VOSA, alpha=0.12, lw=0, zorder=1)
            ax.plot(xq, g4[col], color=C_VOSA, lw=1.6, marker="o", markersize=3.4, markeredgecolor="#ffffff", markeredgewidth=0.5, zorder=4)
            vals = [v0, vf, g4[lo].min(), g4[hi].max()]
            if len(g5):
                ax.plot(g5["Accepted questions"], g5[col], color=C_UOT, lw=1.5, marker="s", markersize=3.2, markeredgecolor="#ffffff", markeredgewidth=0.5, zorder=5)
                vd = pct(x[cd].mean())
                ax.scatter([x.uot_q.mean()], [vd], s=30, zorder=6, **marker_kw("uot_dlg"))
                vals += [g5[col].min(), g5[col].max(), vd]
            pad = 0.08 * (max(vals) - min(vals) + 1e-9)
            ax.set(xlim=(-0.4, MAX_K + 0.4), ylim=(min(vals) - pad, max(vals) + pad), xticks=range(0, MAX_K + 1, 2))
            if j == 0:
                ax.set_ylabel(col)
            if i == 0:
                ptitle(ax, "abc"[j], f"{m} (n={n_case[m]:,})")
            if i == 2:
                ax.set_xlabel("Accepted questions")
    h = [Line2D([0], [0], color=C_T0, lw=1.1, label=STATE_LABEL["t0"]),
         Line2D([0], [0], color=C_VOSA, lw=1.6, marker="o", markersize=4, markeredgecolor="#ffffff", label="VoSA"),
         Line2D([0], [0], color=C_UOT, lw=1.5, marker="s", markersize=4, markeredgecolor="#ffffff", label="UoT answer if it stopped here (within Ω)"),
         state_handle("uot_dlg", 5), Line2D([0], [0], color=C_FULL, lw=1.1, ls=(0, (4, 2)), label=STATE_LABEL["full"])]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.93), ncol=3, columnspacing=1.4)
    save(fig, out, "fig2_by_accepted_questions")
    t4.to_csv(fd / "fig2_vosa_by_accepted_question.csv", index=False)
    t5.to_csv(fd / "fig2_uot_by_question.csv", index=False)

    # -------------------------------------------------------------- Fig 3. 케이스별 정답 확률 변화의 분포 + 정오가 바뀐 케이스
    rows = [(m, r) for m in models for _, r in t3[t3.Model == m].iterrows()]
    flips = {(r["Model"], r["A"]): (100 * r["Only A"] / r["N"], 100 * r["Only B"] / r["N"]) for _, r in t2[t2.B == STATE_LABEL["t0"]].iterrows()}
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W2, 0.4 * len(rows) + 1.45), sharey=True, gridspec_kw=dict(width_ratios=[2.5, 1], wspace=0.07))
    y, yt, prev = float(len(rows) - 1), [], None
    for m, r in rows:
        if prev is not None and m != prev:
            y -= 0.75
        prev = m
        left = -(r[f"{DELTA_LABELS[0]} (%)"] + r[f"{DELTA_LABELS[1]} (%)"] + r[f"{DELTA_LABELS[2]} (%)"] / 2)
        for lab, col, ink in zip(DELTA_LABELS, DELTA_COLORS, DELTA_INK):
            v = r[f"{lab} (%)"]
            ax.barh(y, v, left=left, height=0.6, color=col, edgecolor="#ffffff", linewidth=1.0, zorder=3)
            if v >= 6:
                ax.text(left + v / 2, y, f"{v:.0f}", fontsize=7.2, color=ink, ha="center", va="center", zorder=4)
            left += v
        ax.text(99, y, minus(f"{r['Mean Δ P(gold) (pp)']:+.1f} pp"), fontsize=7.5, color=INK, va="center", ha="right")
        gain, loss = flips[(m, r["State"])]
        ax2.barh(y, -loss, height=0.6, color=C_LOSS, edgecolor="#ffffff", linewidth=1.0, zorder=3)
        ax2.barh(y, gain, height=0.6, color=C_VOSA, edgecolor="#ffffff", linewidth=1.0, zorder=3)
        ax2.text(-loss - 1.2, y, f"{loss:.0f}", fontsize=7.2, color=INK, ha="right", va="center")
        ax2.text(gain + 1.2, y, f"{gain:.0f}", fontsize=7.2, color=INK, ha="left", va="center")
        yt.append(y)
        y -= 1
    for m in models:
        ys = [yy for (mm, _), yy in zip(rows, yt) if mm == m]
        ax.text(-68, max(ys) + 0.5, f"{m} (n={n_case[m]:,})", fontsize=7.2, color=INK2, ha="left", va="bottom", zorder=7,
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
    ax.set(yticks=yt, xlim=(-68, 100), ylim=(min(yt) - 0.55, max(yt) + 1.05), xticks=range(-60, 61, 20), xlabel="Cases (%), centered on no change in P(gold)")
    ax.set_yticklabels([r["State"] for _, r in rows], color=INK, fontsize=7.6)
    ax2.set(xlim=(-42, 42), xticks=[-30, 0, 30], xlabel="Cases (%)")
    ptitle(ax, "a", "Change in P(gold) per case, relative to before questions")
    ptitle(ax2, "b", "Answer flips")
    ax.legend(handles=[Patch(facecolor=c, label=l) for l, c in zip(DELTA_LABELS, DELTA_COLORS)], loc="upper center",
              bbox_to_anchor=(0.42, -0.36 / (0.4 * len(rows) + 0.5)), ncol=5, handlelength=1.1, columnspacing=1.1)
    save(fig, out, "fig3_delta_pgold_distribution")
    t3.to_csv(fd / "fig3a_delta_pgold_distribution.csv", index=False)
    t2[t2.B == STATE_LABEL["t0"]].to_csv(fd / "fig3b_answer_flips.csv", index=False)

    # -------------------------------------------------------------- Fig 4. VoSA: 채택된 질문의 응답 종류별 변화량
    ta = t7[t7.Group.str.startswith("Answer:")].copy()
    ta["type"] = ta.Group.map({f"Answer: {TYPE_LABEL[l].lower()}": l for l in ANSWER_TYPES})
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.5), sharey=True, gridspec_kw=dict(wspace=0.12, width_ratios=[1, 1, 1.15]))
    yp = {m: len(models) - 1 - i for i, m in enumerate(models)}
    offs = {"yes": 0.24, "no": 0.0, "not_recorded": -0.24}
    for m in models:
        g = ta[ta.Model == m].set_index("type")
        for l in ANSWER_TYPES:
            if l not in g.index:
                continue
            r = g.loc[l]
            y = yp[m] + offs[l]
            axes[0].plot([r["CI lo"], r["CI hi"]], [y, y], color=TYPE_COLOR[l], lw=1.2, alpha=0.7, zorder=2)
            axes[0].scatter([r["Mean Δ P(gold) (pp)"]], [y], s=28, color=TYPE_COLOR[l], edgecolor="#ffffff", lw=0.8, zorder=4)
            axes[0].text(max(r["CI hi"], r["Mean Δ P(gold) (pp)"]) + 0.5, y, minus(f"{r['Mean Δ P(gold) (pp)']:+.1f}"), fontsize=6.8, color=INK, va="center", ha="left")
            lo, hi = wilson(int(round(r["Answer changed (%)"] / 100 * r["N"])), int(r["N"]))
            axes[1].plot([100 * lo, 100 * hi], [y, y], color=TYPE_COLOR[l], lw=1.2, alpha=0.7, zorder=2)
            axes[1].scatter([r["Answer changed (%)"]], [y], s=28, color=TYPE_COLOR[l], edgecolor="#ffffff", lw=0.8, zorder=4)
            axes[1].text(100 * hi + 0.8, y, f"{r['Answer changed (%)']:.0f}", fontsize=6.8, color=INK, va="center", ha="left")
        pos = neg = 0.0                                          # 응답 종류별 기여를 0 에서 양쪽으로 쌓는다
        for l in ANSWER_TYPES:
            if l not in g.index:
                continue
            c = float(g.loc[l, "Contribution to total Δ P(gold) (pp per case)"])
            left = pos if c >= 0 else neg + c
            axes[2].barh(yp[m], abs(c), left=left, height=0.5, color=TYPE_COLOR[l], edgecolor="#ffffff", linewidth=1.0, zorder=3)
            if abs(c) >= 1.5:
                axes[2].text(left + abs(c) / 2, yp[m], minus(f"{c:+.1f}"), fontsize=6.8, color="#ffffff" if l != "no" else INK, ha="center", va="center", zorder=4)
            pos, neg = (pos + c, neg) if c >= 0 else (pos, neg + c)
        net = float(t7[(t7.Model == m) & (t7.Group == "All accepted questions")]["Contribution to total Δ P(gold) (pp per case)"].iloc[0])
        axes[2].text(pos + 0.6, yp[m], minus(f"net {net:+.1f}"), fontsize=7, color=INK, va="center", ha="left")
    axes[0].axvline(0, color=AXIS, lw=0.8, zorder=1)
    axes[2].axvline(0, color=INK2, lw=0.8, zorder=5)
    axes[0].set(yticks=[yp[m] for m in models], ylim=(-0.6, len(models) - 0.4), xlabel="Mean Δ P(gold) per\naccepted question (pp)")
    axes[0].set_yticklabels(models, color=INK, fontsize=7.8)
    axes[1].set(xlabel="Accepted questions that changed\nthe reader's answer (%)", xlim=(0, None))
    axes[2].set(xlabel="Contribution to the total Δ P(gold)\n(pp per case)")
    lo2, hi2 = axes[2].get_xlim()
    axes[2].set_xlim(lo2 - 0.5, hi2 + 0.32 * (hi2 - lo2))
    lo0, hi0 = axes[0].get_xlim()
    axes[0].set_xlim(lo0, hi0 + 0.16 * (hi0 - lo0))
    for ax, tag, title in zip(axes, "abc", ["Effect of one question", "How often the answer flips", "Where the change comes from"]):
        ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
        ax.spines["left"].set_visible(False)
        ptitle(ax, tag, title)
    fig.legend(handles=[Patch(facecolor=TYPE_COLOR[l], label=f"Patient answer: {TYPE_LABEL[l].lower()}") for l in ANSWER_TYPES],
               loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3)
    save(fig, out, "fig4_vosa_answer_types")
    ta.drop(columns="type").to_csv(fd / "fig4_vosa_answer_types.csv", index=False)

    # -------------------------------------------------------------- Fig 5. UoT: 후보 집합 Ω
    uot_models = [m for m in models if uts[m] is not None]
    if uot_models:
        t10 = T["table10_uot_groups"]
        fig, axes = plt.subplots(1, 1 + len(uot_models), figsize=(W2, 2.35), gridspec_kw=dict(wspace=0.5, width_ratios=[1.15] + [1] * len(uot_models)))
        ax = axes[0]
        styles = [dict(marker="s", mfc=C_UOT, mec="#ffffff", ls="-"), dict(marker="o", mfc="#ffffff", mec=C_UOT, ls=(0, (4, 2)))]
        for m, st in zip(uot_models, styles):
            g = t5[t5.Model == m]
            ax.plot(g["Accepted questions"], g["Gold in Ω (%)"], color=C_UOT, lw=1.5, ls=st["ls"], marker=st["marker"], markersize=4.2, markerfacecolor=st["mfc"],
                    markeredgecolor=st["mec"], markeredgewidth=0.9, zorder=3)
            ax.annotate(f"{m}\n{g['Gold in Ω (%)'].iloc[0]:.0f}% → {g['Gold in Ω (%)'].iloc[-1]:.0f}%", (MAX_K, g["Gold in Ω (%)"].iloc[-1]),
                        xytext=(0, 7), textcoords="offset points", fontsize=7, color=INK, ha="right", va="bottom")
        ax.set(xlabel="UoT questions asked", ylabel="Gold option still in Ω (%)", xlim=(-0.4, MAX_K + 0.4), ylim=(40, 104), xticks=range(0, MAX_K + 1, 2))
        ptitle(ax, "a", "Gold option in the candidate set")
        cols = [("Before questions (%)", "t0"), ("UoT answer (%)", "uot"), ("UoT dialogue, read without Ω (%)", "uot_dlg"), ("VoSA (%)", "vosa")]
        offs2 = np.linspace(-0.27, 0.27, len(cols))
        for ax, m, tag in zip(axes[1:], uot_models, "bcd"):
            grp = t10[t10.Model == m].set_index("Group").loc[["Gold option still in final Ω", "Gold option removed from Ω"]]
            for xi, (name, r) in enumerate(grp.iterrows()):
                for (col, s), o in zip(cols, offs2):
                    n_ = int(r["N"])
                    lo, hi = wilson(int(round(r[col] / 100 * n_)), n_)
                    ax.plot([xi + o] * 2, [100 * lo, 100 * hi], color=STATE_STYLE[s]["color"], lw=1.1, alpha=0.6, zorder=2)
                    ax.scatter([xi + o], [r[col]], s=28, zorder=4, clip_on=False, **marker_kw(s))
            ax.set(xticks=[0, 1], xlim=(-0.55, 1.55), ylim=(0, 100), ylabel="Accuracy (%)")
            ax.set_xticklabels([f"Gold kept\n(n={int(grp.iloc[0]['N']):,})", f"Gold removed\n(n={int(grp.iloc[1]['N']):,})"], color=INK)
            ptitle(ax, tag, m)
        fig.legend(handles=[state_handle(s) for _, s in cols], loc="lower center", bbox_to_anchor=(0.62, 0.99), ncol=4, columnspacing=1.2, handlelength=1.0)
        save(fig, out, "fig5_uot_candidate_set")
        t5.to_csv(fd / "fig5a_uot_by_question.csv", index=False)
        t10.to_csv(fd / "fig5bc_uot_groups.csv", index=False)

    # -------------------------------------------------------------- Fig 6. 케이스 묶음별: 전체 정보가 고치는 케이스를 얼마나 고쳤나
    t12 = T["table12_case_groups"]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.2), sharey=True, gridspec_kw=dict(wspace=0.1))
    cmap = [("UoT answer correct (%)", "uot"), ("UoT dialogue correct (%)", "uot_dlg"), ("VoSA correct (%)", "vosa")]
    offs3 = {"uot": 0.24, "uot_dlg": 0.0, "vosa": -0.24}
    for ax, (gname, sub), tag in zip(axes, [("Information-sensitive", "wrong before questions, correct with full information"),
                                            ("Robust", "correct before questions and with full information")], "ab"):
        for m in models:
            r = t12[(t12.Model == m) & (t12["Case group"] == gname)].iloc[0]
            n_ = int(r["N"])
            shown = [(col, s) for col, s in cmap if col in t12.columns and r[col] == r[col]]
            for col, s in shown:
                y = yp[m] + (offs3[s] if len(shown) > 1 else 0.0)
                lo, hi = wilson(int(round(r[col] / 100 * n_)), n_)
                ax.plot([100 * lo, 100 * hi], [y, y], color=STATE_STYLE[s]["color"], lw=1.1, alpha=0.6, zorder=2)
                ax.scatter([r[col]], [y], s=28, zorder=4, **marker_kw(s))
                ax.text(100 * hi + 1.5, y, f"{r[col]:.0f}", fontsize=6.8, color=INK, va="center", ha="left")
            ax.text(1, yp[m] + 0.38, f"n={n_:,}", fontsize=6.8, color=INK2, ha="left", va="center")
        ax.set(xlim=(0, 108), ylim=(-0.6, len(models) - 0.35), xlabel="Cases answered correctly (%)", xticks=range(0, 101, 25))
        ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
        ax.spines["left"].set_visible(False)
        ax.annotate(f"({tag})", xy=(0, 1), xycoords="axes fraction", xytext=(0, 16), textcoords="offset points", fontsize=8.5, fontweight="bold",
                    color=INK, ha="left", va="bottom")
        ax.annotate(f"{gname} cases", xy=(0, 1), xycoords="axes fraction", xytext=(15, 16), textcoords="offset points", fontsize=8.5, color=INK,
                    ha="left", va="bottom")
        ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", fontsize=7, color=INK2, ha="left", va="bottom")
    axes[0].set_yticks([yp[m] for m in models])
    axes[0].set_yticklabels(models, color=INK, fontsize=7.8)
    fig.legend(handles=[state_handle(s) for _, s in cmap], loc="lower center", bbox_to_anchor=(0.5, 1.1), ncol=3)
    save(fig, out, "fig6_case_groups")
    t12.to_csv(fd / "fig6_case_groups.csv", index=False)


# ======================================================================================= main
def main():
    ap = argparse.ArgumentParser(description=f"{DATA_NAME}: 전체 정보 · VoSA · UoT 비교 (성능, 확률 변화량). 질문은 채택된 질문만 센다")
    ap.add_argument("--results_dir", default=str(RESULTS))
    ap.add_argument("--data", default=str(DATA_FILE))
    ap.add_argument("--out_dir", default=str(OUT_DIR))
    ap.add_argument("--cov_threshold", type=float, default=0.5)
    ap.add_argument("--no_figures", action="store_true")
    args = ap.parse_args()
    res, out = Path(args.results_dir), Path(args.out_dir)
    for sub in ("figures", "tables", "figdata"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    data = {str(r["id"]): r for r in load_jsonl(Path(args.data))}
    idf, idf0 = build_idf([f for r in data.values() for f in r["atomic_facts"]])
    print(f"data: {DATA_NAME}, {len(data)} cases")
    cases, vts, uts, reps, accs = {}, {}, {}, [], []
    for mname, cfg in MODELS.items():
        vosa = load_jsonl(res / cfg["vosa"] / "dialogues.jsonl")
        uot = load_jsonl(res / cfg["uot"] / "dialogues.jsonl") if cfg.get("uot") else None
        full = load_jsonl(res / cfg["full"] / "predictions.jsonl")
        d, vt, ut, rp, ac = build_cases(mname, vosa, uot, full, data, idf, idf0, args.cov_threshold)
        cases[mname], vts[mname], uts[mname] = d, vt, ut
        reps.append(rp)
        accs.append(ac)
    rep = pd.concat([r for r in reps if len(r)], ignore_index=True) if any(len(r) for r in reps) else pd.DataFrame()
    acc = pd.concat(accs, ignore_index=True)
    T = summarize(cases, vts, uts, acc, rep)

    pd.concat(cases.values(), ignore_index=True).to_csv(out / "case_level.csv", index=False)
    acc.to_csv(out / "accepted_question_level.csv", index=False)
    P = paper_tables(T)
    md, tex = [f"# {DATA_NAME}: full information vs VoSA vs UoT — tables\n", "Questions are accepted questions only (see table1 caption).\n",
               "# A. Compact tables for the paper\n"], ["% requires \\usepackage{booktabs,graphicx}\n"]
    for name, df in P.items():
        df.to_csv(out / "tables" / f"{name}.csv", index=False)
        md.append(f"## {name}\n\n{CAPTIONS[name]}\n\n{to_markdown(df)}\n")
        tex.append(to_latex(df, CAPTIONS[name], f"tab:test_{name}") + "\n")
    (out / "tables" / "paper_tables.tex").write_text("\n".join(tex), encoding="utf-8")
    md.append("# B. Full tables\n")
    for name, df in T.items():
        df.to_csv(out / "tables" / f"{name}.csv", index=False)
        md.append(f"## {name}\n\n{CAPTIONS.get(name, '')}\n\n{to_markdown(df)}\n")
    (out / "tables" / "tables.md").write_text("\n".join(md), encoding="utf-8")
    if not args.no_figures:
        make_figures(cases, vts, uts, T, out)
    print(to_markdown(P["paper1_main"]))
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
