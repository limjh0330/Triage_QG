#!/usr/bin/env python
"""한 모델로 돌린 VoSA 실행 여러 개(--confidence_metric / --confidence_mode / --use_answer / --include_not_record 가 다른 실행)를
비교한다. 성능과 확률 변화량 중심. LLM 호출 없음. 도우미와 그림 양식은 analyze_voa_models.py (같은 폴더) 것을 쓴다.

    cd Triage-QG/sample_test
    python analyze_vosa_metrics.py                                   # results/qwen3.5-9b 아래(patient/, guess/ ...)의 실행 전부
    python analyze_vosa_metrics.py --runs_dir results/<폴더> --model_name <이름> --out_dir /tmp/out

입력: --runs_dir 아래의 실행 폴더 (run_voa_medqa.py 의 dialogues.jsonl + summary.json). 설정은 summary.json 에서 읽는다.
      묶음 폴더(patient/, guess/ ...) 안까지 찾는다. 같은 설정의 실행은 하나만 있어야 한다 (반복 실행 _t1, _t2 ... 를 함께 두면
      멈추므로, 비교할 반복만 남긴 폴더를 --runs_dir 로 준다).
출력 (--out_dir, 기본 results/analysis_qwen35_vosa_metrics/)
  figures/*.pdf, *.png · figdata/*.csv · tables/*.csv, tables.md, paper_tables.tex
  case_level.csv, accepted_question_level.csv, replay_first_question_case_level.csv

질문은 채택된 질문(accepted question)만 센다. 채택된 질문 = 그 응답이 대화에 들어가 판독기(sub_answer_llm)가 읽는 질문.
환자에게 물었지만 채택하지 않은 후보는 질문 수, not_recorded 비율, 질문 수 축에 넣지 않는다 ("Patient questions asked" 열만 예외).

실행의 세 묶음
  patient + NR   후보 질문을 모두 환자에게 묻고, 실제 응답으로 계산한 지표가 가장 큰 후보를 채택 (not_recorded 응답도 채택 가능)
  guess + NR     묻기 전에 가정 응답(Yes. / No. / 기록 없음)의 지표 평균이 가장 큰 질문 하나만 묻고 그 응답을 채택
  patient, no NR not_recorded 응답은 후보에서 뺀다 (--include_not_record 없음)

같은 후보에서의 재생(replay)
  patient + NR 실행의 기록에는 턴마다 후보 전부의 응답과 그 응답을 더한 뒤의 선택지 logit 이 있다. 그래서 "이 후보 묶음에서
  다른 지표였다면 어느 후보를 채택했고 판독기의 답이 어떻게 됐는가"를 LLM 호출 없이 다시 계산할 수 있다.
  첫 턴은 모든 실행에서 판독기의 출발 상태(초기 정보만 본 상태)가 같으므로, 실행 하나가 의사 질문의 표본 하나가 된다.
  → 지표 12개 + 기준(첫 후보, 무작위 후보, 정답을 아는 oracle)을 같은 후보 묶음에서 비교한다 (실행 사이의 의사 표본 잡음 제거).
  지표 값은 기록된 logit 에서 voa_method.py 와 같은 식으로 다시 계산한다 (기록된 deltas 는 소수 4자리로 반올림돼 동률이 생긴다).
  각 실행의 자기 지표로 재생한 채택이 실제 채택과 같은지는 tableA1 에 적는다.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_voa_models as A
from analyze_voa_models import (AXIS, C_GAIN, C_LOSS, GRID, INK, INK2, W2, auroc, boot_mean_ci, ece, load_jsonl,
                                mcnemar_exact, ptitle, save, spearman, to_latex, to_markdown, wilson)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RUNS_DIR = RESULTS / "qwen3.5-9b"
OUT_DIR = RESULTS / "analysis_qwen35_vosa_metrics"
MODEL_NAME = "Qwen3.5-9B"
DATA_NAME = "MedQA test"
N_BOOT = 2000
MAX_K = 4                                    # 질문 수 축의 끝 (이 뒤는 진행 중인 케이스가 적다)

# ---- 채택 규칙 (재생에서 비교하는 지표). 값은 rule_values() 가 계산한다
RULES = ["prob_gain", "entropy_drop", "switch_margin_entropy", "state_js", "switch_margin",
         "js_surprise", "belief_change", "impact", "bayes_surprise", "recon_js", "margin_js", "bs_shift"]
RULE_NAME = {"prob_gain": "Probability gain", "entropy_drop": "Entropy reduction", "switch_margin_entropy": "Switch margin (entropy)",
             "state_js": "State-dependent JS", "switch_margin": "Switch margin", "js_surprise": "JS surprise",
             "belief_change": "Belief change", "impact": "Impact", "bayes_surprise": "Bayesian surprise",
             "recon_js": "Reconsideration JS", "margin_js": "Margin-gated JS", "bs_shift": "Surprise under belief shift"}
RULE_FLAG = {"prob_gain": "prob_gain (= max)", "entropy_drop": "mean + entropy mode", "switch_margin_entropy": "switch_margin + entropy mode",
             "state_js": "state_js", "switch_margin": "switch_margin", "js_surprise": "js_surprise", "belief_change": "belief_change",
             "impact": "impact", "bayes_surprise": "bayes_surprise", "recon_js": "recon_js", "margin_js": "margin_js", "bs_shift": "bs_shift"}
FAMILIES = ["Confidence gain", "Mixed", "Belief change", "Challenge"]
FAMILY = {"prob_gain": "Confidence gain", "entropy_drop": "Confidence gain", "switch_margin_entropy": "Confidence gain",
          "state_js": "Mixed", "switch_margin": "Mixed",
          "js_surprise": "Belief change", "belief_change": "Belief change", "impact": "Belief change", "bayes_surprise": "Belief change",
          "recon_js": "Challenge", "margin_js": "Challenge", "bs_shift": "Challenge"}
BASELINES = ["first", "random", "oracle", "worst"]
BASE_NAME = {"first": "Doctor's first question", "random": "Random candidate", "oracle": "Best candidate (oracle)",
             "worst": "Worst candidate"}
SELECTORS = RULES + BASELINES
SEL_NAME = {**RULE_NAME, **BASE_NAME}
SEL_FAMILY = {**FAMILY, "first": "No selection", "random": "No selection", "oracle": "Uses the gold answer", "worst": "Uses the gold answer"}

GROUPS = ["patient+NR", "guess+NR", "patient, no NR"]
GROUP_NAME = {"patient+NR": "Answers seen before choosing", "guess+NR": "Chosen before asking (guess)",
              "patient, no NR": "Answers seen, 'not recorded' never accepted"}
LABELS = ["yes", "no", "not_recorded"]
LABEL_NAME = {"yes": "Yes", "no": "No", "not_recorded": "Not recorded"}

# ---- voa_method.py 의 설정값 (실행의 summary.json metric_params 와 같아야 한다. load_runs 에서 확인)
PROB_FLOOR, STATE_TAU, STATE_SCALE, JS_FLOOR, MARGIN_EPS = 1e-5, 0.5, 0.1, 0.0, 1e-9


# ======================================================================================= 지표 (voa_method.py 와 같은 식)
def softmax(z) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


def entropy(p) -> float:
    return float(-sum(x * math.log(x) for x in p if x > 0))


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def rule_values(P, Q, prev: int, new: int) -> dict:
    """선택지 확률 P (t-1) → Q (t), 예상 정답 prev → new 일 때 채택 규칙별 delta. voa_method.confidence_delta 와 같은 식."""
    n = len(P)
    log_n = math.log(n)
    fq, fp = np.maximum(Q, PROB_FLOOR), np.maximum(P, PROB_FLOOR)
    fq, fp = fq / fq.sum(), fp / fp.sum()
    kl = max(float(sum(fq[k] * math.log(fq[k] / fp[k]) for k in range(n))), 0.0)
    terms = []
    for k in range(n):
        t = 0.0
        if P[k] > 0:
            t += 0.5 * P[k] * math.log(2 * P[k] / (P[k] + Q[k]))
        if Q[k] > 0:
            t += 0.5 * Q[k] * math.log(2 * Q[k] / (P[k] + Q[k]))
        terms.append(max(t, 0.0))
    js = sum(terms)
    signed = [terms[k] if Q[k] > P[k] else -terms[k] for k in range(n)]
    recon = max(-signed[prev], 0.0) + sum(max(signed[k], 0.0) for k in range(n) if k != prev)
    m0 = P[prev] - max(P[k] for k in range(n) if k != prev)
    m1 = Q[prev] - max(Q[k] for k in range(n) if k != prev)
    used = (m0 - m1) / max(m0, MARGIN_EPS) if m1 < m0 else -(m1 - m0) / max(1.0 - m0, MARGIN_EPS)
    gate = min(1.0, max(0.0, used))
    hp, hq = entropy(P), entropy(Q)
    w = _sigmoid((hp / log_n - STATE_TAU) / STATE_SCALE)
    state = 0.0 if js < JS_FLOOR else w * max(hp - hq, 0.0) / log_n + (1.0 - w) * gate * recon / math.log(2)
    changed = new != prev
    cp = [x * math.log(x) if x > 0 else 0.0 for x in P]            # entropy 모드의 선택지별 confidence c(k) = p·log p
    cq = [x * math.log(x) if x > 0 else 0.0 for x in Q]
    b, a = sum(cp) / n, sum(cq) / n
    return {"prob_gain": Q[new] - P[prev],
            "entropy_drop": a - b,
            "switch_margin_entropy": (a - (cp[new] - cq[new])) if changed else a - b,
            "switch_margin": (Q[new] + (P[prev] - Q[prev])) if changed else Q[new] - P[prev],
            "state_js": state, "js_surprise": js, "belief_change": abs(Q[prev] - P[prev]),
            "impact": float(sum(abs(Q[k] - P[k]) for k in range(n))), "bayes_surprise": kl,
            "recon_js": recon, "margin_js": gate * recon, "bs_shift": kl if changed else 0.0}


def run_rule(metric: str, mode: str):
    """실행의 (--confidence_metric, --confidence_mode) 가 어느 채택 규칙인지. 재생할 수 없는 조합이면 None."""
    if metric == "switch_margin":
        return "switch_margin_entropy" if mode == "entropy" else "switch_margin"
    if metric == "max":
        return None if mode == "entropy" else "prob_gain"
    if metric == "mean":
        return "entropy_drop" if mode == "entropy" else None
    return metric if metric in RULES else None


# ======================================================================================= 실행 읽기
def pvec(state: dict, letters: list) -> np.ndarray:
    """기록된 상태의 선택지 확률. logit 이 있으면 logit 에서 다시 계산한다 (반올림 전의 값)."""
    if state.get("class_logits"):
        return softmax([state["class_logits"][k] for k in letters])
    p = np.array([state["probs"][k] for k in letters], dtype=float)
    return p / p.sum()


def load_runs(runs_dir: Path) -> list:
    runs = []
    # 실행 폴더는 runs_dir 바로 아래 또는 그 안의 묶음 폴더(results/<모델>/patient, guess ...)에 있다.
    # '_' 로 시작하는 폴더(_incomplete 등)와 VoA 가 아닌 실행(uot 등)은 뺀다
    found = [p.parent for p in runs_dir.rglob("summary.json")
             if (p.parent / "dialogues.jsonl").exists()
             and not any(part.startswith("_") for part in p.parent.relative_to(runs_dir).parts)]
    for d in sorted(found, key=lambda d: d.name):
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        if s.get("method") != "value_of_answer":
            continue
        a = s.get("args", {})
        metric = s.get("confidence_metric") or a.get("confidence_metric")
        mode = s.get("confidence_mode_used") or a.get("confidence_mode")
        use = s.get("use_answer") or a.get("use_answer") or "patient"
        nr = bool(a.get("include_not_record"))
        mp = s.get("metric_params")
        if mp:
            assert (mp["state_tau"], mp["state_scale"], mp["js_floor"], mp["prob_floor"]) == (STATE_TAU, STATE_SCALE, JS_FLOOR, PROB_FLOOR), d.name
        group = ("guess+NR" if use != "patient" else "patient+NR") if nr else "patient, no NR"
        assert use in ("patient", "guess") and not (use == "guess" and not nr), f"{d.name}: 이 스크립트가 다루지 않는 설정"
        rule = run_rule(metric, mode)
        name = RULE_NAME.get(rule, metric)
        if metric == "max":
            name = f"Probability gain (max, {mode})"
        elif rule and mode not in ("logit", "entropy"):
            name = f"{name} ({mode})"
        runs.append(dict(folder=d.name, summary=s, metric=metric, mode=mode, use=use, nr=nr, group=group, rule=rule, name=name,
                         key=f"{metric}|{mode}|{use}|{'NR' if nr else 'noNR'}", recs=load_jsonl(d / "dialogues.jsonl")))
    assert runs, f"{runs_dir} 에 실행이 없습니다"
    assert len({r["key"] for r in runs}) == len(runs), "같은 설정의 실행이 둘 이상입니다"
    ids = [x["id"] for x in runs[0]["recs"]]
    for r in runs:
        assert [x["id"] for x in r["recs"]] == ids, f"{r['folder']}: 케이스 목록이 다릅니다"
    order = {g: i for i, g in enumerate(GROUPS)}
    rule_order = {x: i for i, x in enumerate(RULES)}
    runs.sort(key=lambda r: (order[r["group"]], rule_order.get(r["rule"], 99)))
    return runs


def build_cases(run: dict):
    """케이스 표, 채택된 질문 표, 채택된 질문 수 k = 0..MAX_K 뒤의 상태 (LOCF)."""
    rows, acc_rows = [], []
    n = len(run["recs"])
    traj = {k: np.zeros((MAX_K + 1, n)) for k in ("correct", "gold", "conf", "active")}
    for ci, x in enumerate(run["recs"]):
        tr = x["confidence_trace"]
        letters = list(tr[0]["probs"].keys())
        g = letters.index(x["answer_idx"])
        Ps = [pvec(t, letters) for t in tr]
        preds = [letters.index(t["pred"]) for t in tr]
        sel = x["selected_qa"]
        assert len(sel) == x["n_selected"] == len(tr) - 1, (run["folder"], x["id"])
        assert letters[preds[-1]] == x["prediction"] and bool(x["correct"]) == (preds[-1] == g)
        asked = {t["turn"]: t.get("asked") for t in x["turns"]}
        flips = 0
        for k in range(1, len(tr)):
            P, Q = Ps[k - 1], Ps[k]
            flipped = preds[k] != preds[k - 1]
            flips += flipped
            a = asked.get(sel[k - 1]["turn"]) or {}
            acc_rows.append(dict(run=run["key"], id=x["id"], k=k, turn=sel[k - 1]["turn"], label=sel[k - 1]["label"],
                                 carried=sel[k - 1]["born_turn"] < sel[k - 1]["turn"],
                                 correct_before=preds[k - 1] == g, correct_after=preds[k] == g, flipped=flipped,
                                 d_gold=Q[g] - P[g], d_conf=Q.max() - P.max(), tv=0.5 * float(np.abs(Q - P).sum()),
                                 delta=sel[k - 1]["delta_of_confidence"], expected_delta=a.get("expected_delta_of_confidence")))
        for k in range(MAX_K + 1):
            j = min(k, len(tr) - 1)
            traj["correct"][k, ci], traj["gold"][k, ci], traj["conf"][k, ci] = preds[j] == g, Ps[j][g], Ps[j].max()
            traj["active"][k, ci] = len(tr) - 1 >= k
        labs = Counter(s["label"] for s in sel)
        dl = x.get("doctor_answer_letter")
        rows.append(dict(run=run["key"], id=x["id"], correct0=preds[0] == g, correct=preds[-1] == g,
                         gold0=Ps[0][g], gold=Ps[-1][g], conf0=Ps[0].max(), conf=Ps[-1].max(),
                         tv=0.5 * float(np.abs(Ps[-1] - Ps[0]).sum()), correct1=preds[min(1, len(tr) - 1)] == g,
                         n_accepted=len(sel), n_yes=labs["yes"], n_no=labs["no"], n_nr=labs["not_recorded"],
                         n_patient_questions=x["n_patient_questions"], n_turns=x["n_turns"], n_flips=flips,
                         stop=x["stop_reason"], doctor_letter=dl, doctor_correct=(dl == x["answer_idx"]) if dl else None))
    return pd.DataFrame(rows), pd.DataFrame(acc_rows), traj


# ======================================================================================= 재생 (같은 후보에서 규칙 비교)
def turn_sets(run: dict) -> list:
    """patient 방식 실행의 턴마다: 턴 전 상태와 후보별 (규칙 값, 응답을 더한 뒤의 상태)."""
    out = []
    for ci, x in enumerate(run["recs"]):
        letters = list(x["confidence_trace"][0]["probs"].keys())
        g = letters.index(x["answer_idx"])
        for ti, t in enumerate(x["turns"]):
            b = t["t_before"]
            P, prev = pvec(b, letters), letters.index(b["pred"])
            cands = []
            for c in t["candidates"]:
                Q, new = pvec(c, letters), letters.index(c["pred"])
                cands.append(dict(v=rule_values(P, Q, prev, new), Q=Q, new=new, label=c["label"], carried=bool(c.get("carried")),
                                  selected=bool(c["selected"]), logged=c.get("deltas") or {}))
            out.append(dict(case=ci, turn=ti + 1, P=P, prev=prev, g=g, cands=cands))
    return out


def pick(cands: list, sel: str, g: int):
    """채택할 후보의 번호. random 은 None (모든 후보의 평균으로 계산한다). 동률이면 먼저 나온 후보 (voa_method 와 같음)."""
    if sel == "first":
        return 0
    if sel == "random":
        return None
    if sel in ("oracle", "worst"):                                  # 답이 맞는 후보 우선, 다음은 P(gold)
        score = [(c["new"] == g) * 10 + c["Q"][g] for c in cands]
        return int(np.argmax(score)) if sel == "oracle" else int(np.argmin(score))
    return int(np.argmax([c["v"][sel] for c in cands]))


def outcome(ts: dict, cands: list, sel: str) -> dict:
    """한 턴에서 sel 로 채택했을 때: 정답 여부, ΔP(gold), 답 변경, not_recorded 채택."""
    g, P, prev = ts["g"], ts["P"], ts["prev"]
    i = pick(cands, sel, g)
    cs = cands if i is None else [cands[i]]
    return dict(ok=float(np.mean([c["new"] == g for c in cs])), dgold=float(np.mean([c["Q"][g] - P[g] for c in cs])),
                flip=float(np.mean([c["new"] != prev for c in cs])), nr=float(np.mean([c["label"] == "not_recorded" for c in cs])),
                tv=float(np.mean([0.5 * np.abs(c["Q"] - P).sum() for c in cs])))


def replay_first(sets_by_run: list, n_cases: int, ok0: np.ndarray, gold0: np.ndarray, allow_nr: bool) -> dict:
    """첫 턴의 후보에서 selector 마다 하나를 채택했을 때의 케이스별 결과. 배열 모양 = (의사 표본 수, 케이스 수).
    첫 턴에 질문이 없던 케이스(의사가 바로 답함)와 쓸 후보가 없는 케이스는 질문 전 상태 그대로다."""
    S = len(sets_by_run)
    out = {s: {k: np.zeros((S, n_cases)) for k in ("ok", "dgold", "flip", "nr", "acted")} for s in SELECTORS}
    for s in SELECTORS:
        out[s]["ok"][:] = ok0[None, :]
    for si, sets in enumerate(sets_by_run):
        for ts in sets:
            if ts["turn"] != 1:
                continue
            cands = [c for c in ts["cands"] if allow_nr or c["label"] != "not_recorded"]
            if not cands:
                continue
            for s in SELECTORS:
                o = outcome(ts, cands, s)
                for k in ("ok", "dgold", "flip", "nr"):
                    out[s][k][si, ts["case"]] = o[k]
                out[s]["acted"][si, ts["case"]] = 1.0
    return out


def boot_idx(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(N_BOOT, n))


def ci_of(x: np.ndarray, idx: np.ndarray) -> tuple:
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ======================================================================================= 표
_BASE_FMT = A._fmt
THREE_DECIMALS = ("Pearson", "Expected Δ", "Realized Δ", "Δ under the assumed")
TWO_DECIMALS = {"Accepted questions", "Patient questions asked", "SD across doctor samples (pp)"}


def _fmt(v, col: str = "") -> str:
    if isinstance(v, (float, np.floating)) and not math.isnan(v):
        if any(k in col for k in THREE_DECIMALS):
            return f"{v:.3f}"
        if col in TWO_DECIMALS:
            return f"{v:.2f}"
        if not col.endswith(" p") and abs(v) < 0.05 and not any(k in col for k in ("ECE", "AUROC", "Spearman", "TV ")):
            return "0.0"                                            # -0.0 로 찍히지 않게
    return _BASE_FMT(v, col)


A._fmt = _fmt                                                       # to_markdown / to_latex 가 이 양식을 쓴다


def pct(x) -> float:
    return float(100 * np.mean(x))


def ci_str(lo: float, hi: float, scale: float = 100.0, signed: bool = False) -> str:
    f = "{:+.1f}" if signed else "{:.1f}"
    return f"{f.format(scale * lo)} to {f.format(scale * hi)}"


def run_tables(runs: list, cases: dict, acc: dict, traj: dict) -> dict:
    T = {}
    r1, r2, r4, r5, r6, r7 = [], [], [], [], [], []
    for r in runs:
        c, a = cases[r["key"]], acc[r["key"]]
        n = len(c)
        head = {"Setting": GROUP_NAME[r["group"]], "Metric": r["name"]}
        c0, c1 = c["correct0"].to_numpy(bool), c["correct"].to_numpy(bool)
        w2c, c2w = int((~c0 & c1).sum()), int((c0 & ~c1).sum())
        lo, hi = wilson(int(c1.sum()), n)
        dlo, dhi = boot_mean_ci(c1.astype(float) - c0.astype(float), N_BOOT)
        glo, ghi = boot_mean_ci((c["gold"] - c["gold0"]).to_numpy(), N_BOOT)
        r1.append({**head, "--confidence_metric / mode": f"{r['metric']} / {r['mode']}", "n": n,
                   "Accuracy before (%)": pct(c0), "Accuracy after (%)": pct(c1), "Accuracy after 95% CI": ci_str(lo, hi),
                   "Δ accuracy (pp)": pct(c1) - pct(c0), "Δ accuracy 95% CI": ci_str(dlo, dhi, signed=True),
                   "Wrong → correct": w2c, "Correct → wrong": c2w, "McNemar p": mcnemar_exact(w2c, c2w),
                   "P(gold) before (%)": pct(c["gold0"]), "P(gold) after (%)": pct(c["gold"]),
                   "ΔP(gold) (pp)": pct(c["gold"] - c["gold0"]), "ΔP(gold) 95% CI": ci_str(glo, ghi, signed=True),
                   "Confidence before (%)": pct(c["conf0"]), "Confidence after (%)": pct(c["conf"])})
        na = int(c["n_accepted"].sum())
        stops = Counter(c["stop"])
        r2.append({**head, "Accepted questions": na / n, "Cases with no accepted question (%)": pct(c["n_accepted"] == 0),
                   "Cases with one (%)": pct(c["n_accepted"] == 1), "Cases with two or more (%)": pct(c["n_accepted"] >= 2),
                   "Yes (%)": 100 * c["n_yes"].sum() / max(na, 1), "No (%)": 100 * c["n_no"].sum() / max(na, 1),
                   "Not recorded (%)": 100 * c["n_nr"].sum() / max(na, 1),
                   "Patient questions asked": c["n_patient_questions"].mean(),
                   "Answer changed per accepted question (%)": 100 * c["n_flips"].sum() / max(na, 1),
                   "TV before→after": c["tv"].mean(), "Directed share (%)": 100 * (c["gold"] - c["gold0"]).mean() / c["tv"].mean()})
        for lab in LABELS + ["all"]:
            s = a if lab == "all" else a[a["label"] == lab]
            if len(s) == 0:
                continue
            r4.append({**head, "Answer": "All" if lab == "all" else LABEL_NAME[lab], "Accepted (n)": len(s),
                       "Share (%)": 100 * len(s) / max(len(a), 1), "Mean ΔP(gold) (pp)": pct(s["d_gold"]),
                       "Mean Δconfidence (pp)": pct(s["d_conf"]), "TV per question": s["tv"].mean(),
                       "Answer changed (%)": pct(s["flipped"]),
                       "Wrong → correct": int((~s["correct_before"] & s["correct_after"]).sum()),
                       "Correct → wrong": int((s["correct_before"] & ~s["correct_after"]).sum()),
                       "Contribution to ΔP(gold) per case (pp)": 100 * s["d_gold"].sum() / n})
        tj = traj[r["key"]]
        row = dict(head)
        for k in range(MAX_K + 1):
            row[f"Accuracy after {k} (%)"] = pct(tj["correct"][k])
        for k in range(1, MAX_K + 1):
            row[f"Cases with ≥{k} accepted (%)"] = pct(tj["active"][k])
        r5.append(row)
        z = (c["n_turns"] == 0).to_numpy()
        has = c["doctor_correct"].notna().to_numpy()
        r6.append({**head, "No question asked (%)": pct(z), "Accuracy before, those cases (%)": pct(c0[z]),
                   "Confidence before, those cases (%)": pct(c["conf0"][z]),
                   "Accuracy before, cases with questions (%)": pct(c0[~z]), "Accuracy after, cases with questions (%)": pct(c1[~z]),
                   "Confidence before, cases with questions (%)": pct(c["conf0"][~z]),
                   "Stop: doctor answers (%)": 100 * stops["doctor_sufficient"] / n, "Stop: no new question (%)": 100 * stops["no_question"] / n,
                   "Stop: turn limit (%)": 100 * stops["max_turn"] / n,
                   "Doctor's own answer correct (%)": pct(c["doctor_correct"][has].astype(bool)),
                   "Reader correct, same cases (%)": pct(c1[has]),
                   "Doctor agrees with reader (%)": pct([x["doctor_agrees"] for x in r["recs"] if x.get("doctor_agrees") is not None])})
        r7.append({**head, "Confidence before (%)": pct(c["conf0"]), "Confidence after (%)": pct(c["conf"]),
                   "ECE before": ece(c["conf0"], c0), "ECE after": ece(c["conf"], c1),
                   "AUROC before": auroc(c["conf0"], c0), "AUROC after": auroc(c["conf"], c1)})
    T["table1_runs"] = pd.DataFrame(r1)
    T["table2_questions"] = pd.DataFrame(r2)
    T["table4_accepted_by_answer_type"] = pd.DataFrame(r4)
    T["table5_by_accepted_questions"] = pd.DataFrame(r5)
    T["table6_early_stop"] = pd.DataFrame(r6)
    T["table7_calibration"] = pd.DataFrame(r7)

    # ---- 실행 쌍의 정확도 차이 (같은 케이스, exact McNemar). 실행마다 의사 질문의 표본이 달라 이 차이에는 표본 잡음이 들어 있다
    pairs = []
    for i, ra in enumerate(runs):
        for rb in runs[i + 1:]:
            ca, cb = cases[ra["key"]]["correct"].to_numpy(bool), cases[rb["key"]]["correct"].to_numpy(bool)
            b, c_ = int((ca & ~cb).sum()), int((~ca & cb).sum())
            pairs.append({"Run A": f"{ra['name']} [{ra['group']}]", "Run B": f"{rb['name']} [{rb['group']}]",
                          "Accuracy A (%)": pct(ca), "Accuracy B (%)": pct(cb), "A − B (pp)": pct(ca) - pct(cb),
                          "Only A correct": b, "Only B correct": c_, "McNemar p": mcnemar_exact(b, c_)})
    P = pd.DataFrame(pairs).sort_values("McNemar p").reset_index(drop=True)
    P["Bonferroni p"] = np.minimum(1.0, P["McNemar p"] * len(P))
    T["table3_run_pairs"] = P
    return T


def replay_tables(runs: list, cases: dict) -> tuple:
    """첫 질문 재생과 그 주변 표. (표 dict, 그림에 쓸 값 dict)"""
    pool = [r for r in runs if r["group"] == "patient+NR"]
    T, F = {}, {}
    n = len(pool[0]["recs"])
    ok0 = cases[pool[0]["key"]]["correct0"].to_numpy(float)
    gold0 = cases[pool[0]["key"]]["gold0"].to_numpy(float)
    for r in pool:                                                  # 출발 상태가 같아야 실행 하나 = 의사 질문 표본 하나
        assert np.allclose(cases[r["key"]]["gold0"].to_numpy(float), gold0, atol=1e-9), r["folder"]
    sets = {r["key"]: turn_sets(r) for r in pool}
    idx = boot_idx(n)

    # ---- 자기 지표 재생 = 실제 채택인지
    chk = []
    for r in pool + [x for x in runs if x["group"] == "patient, no NR"]:
        ts_all = sets.get(r["key"]) or turn_sets(r)
        n_t = same = ties = 0
        for ts in ts_all:
            if not ts["cands"]:
                continue
            n_t += 1
            actual = [c["selected"] for c in ts["cands"]].index(True)
            if r["rule"] and r["recs"][0]["confidence_trace"][0].get("class_logits"):
                same += pick(ts["cands"], r["rule"], ts["g"]) == actual
            else:                                                   # logit 기록이 없는 실행: 기록된 delta 로 확인
                same += int(np.argmax([c["logged"][r["metric"]] for c in ts["cands"]])) == actual
            d = sorted((c["logged"].get(r["metric"]) for c in ts["cands"]), reverse=True)
            ties += len(d) > 1 and d[0] == d[1]
        chk.append({"Setting": GROUP_NAME[r["group"]], "Metric": r["name"], "Turns with candidates": n_t,
                    "Replay picks the accepted candidate (%)": 100 * same / n_t, "Top two tie in the rounded log (%)": 100 * ties / n_t})
    for r in runs:
        if r["use"] != "guess":
            continue
        n_t = same = 0
        for x in r["recs"]:
            for t in x["turns"]:
                n_t += 1
                same += int(np.argmax([c["delta_of_confidence"] for c in t["candidates"]])) == [c["selected"] for c in t["candidates"]].index(True)
        chk.append({"Setting": GROUP_NAME[r["group"]], "Metric": r["name"], "Turns with candidates": n_t,
                    "Replay picks the accepted candidate (%)": 100 * same / n_t, "Top two tie in the rounded log (%)": float("nan")})
    T["tableA1_replay_check"] = pd.DataFrame(chk)

    # ---- 첫 채택 질문 재생
    rows, F["first"] = [], {}
    asked, with_nr = None, {}
    for allow in (True, False):
        res = replay_first([sets[r["key"]] for r in pool], n, ok0, gold0, allow)
        F["first"][allow] = res
        case_ok = {s: res[s]["ok"].mean(axis=0) for s in SELECTORS}
        if allow:
            with_nr = case_ok
        acted = res["first"]["acted"]
        if allow:
            asked = acted
            # 실제 실행의 "채택된 질문 1개 뒤" 정확도와 자기 규칙 재생이 같은지
            for si, r in enumerate(pool):
                assert abs(res[r["rule"]]["ok"][si].mean() - cases[r["key"]]["correct1"].mean()) < 1e-12, r["folder"]
        for s in SELECTORS:
            per_run = 100 * res[s]["ok"].mean(axis=1)
            d_rand = case_ok[s] - case_ok["random"]
            d_best = case_ok[s] - case_ok["prob_gain"]
            a = res[s]["acted"] > 0
            okc, ok0m = res[s]["ok"], np.broadcast_to(ok0[None, :], res[s]["ok"].shape)
            rows.append({"'Not recorded' answers": "Can be accepted" if allow else "Never accepted", "Family": SEL_FAMILY[s], "Rule": SEL_NAME[s],
                         "Accuracy after the first question (%)": per_run.mean(), "SD across doctor samples (pp)": per_run.std(ddof=1),
                         "Lowest sample (%)": per_run.min(), "Highest sample (%)": per_run.max(),
                         "vs before (pp)": per_run.mean() - 100 * ok0.mean(),
                         "vs random candidate (pp)": 100 * d_rand.mean(), "vs random 95% CI": ci_str(*ci_of(d_rand, idx), signed=True),
                         "vs probability gain (pp)": 100 * d_best.mean(), "vs probability gain 95% CI": ci_str(*ci_of(d_best, idx), signed=True),
                         "vs the same rule with 'not recorded' accepted (pp)": float("nan") if allow else 100 * (case_ok[s] - with_nr[s]).mean(),
                         "vs the same rule 95% CI": "–" if allow else ci_str(*ci_of(case_ok[s] - with_nr[s], idx), signed=True),
                         "Initially correct answers kept (%)": 100 * (okc * ok0m)[a].sum() / ok0m[a].sum(),
                         "Initially wrong answers fixed (%)": 100 * (okc * (1 - ok0m))[a].sum() / (1 - ok0m)[a].sum(),
                         "Wrong → correct (cases)": (okc * (1 - ok0m)).sum(axis=1).mean(),
                         "Correct → wrong (cases)": ((1 - okc) * ok0m).sum(axis=1).mean(),
                         "Answer changed (%)": 100 * res[s]["flip"][a].mean(), "Not recorded accepted (%)": 100 * res[s]["nr"][a].mean(),
                         "ΔP(gold) (pp)": 100 * res[s]["dgold"].mean(), "Cases with a question (%)": 100 * a.mean()})
    T["table8_replay_first_question"] = pd.DataFrame(rows)
    F["ok0"], F["asked"], F["pool"] = ok0, asked, [r["name"] for r in pool]

    # ---- 모든 턴의 한 단계 재생 (턴 전 상태는 그 실행이 실제로 지나간 상태)
    rows = []
    all_sets = [ts for r in pool for ts in sets[r["key"]] if ts["cands"]]
    for s in SELECTORS:
        o = [outcome(ts, ts["cands"], s) for ts in all_sets]
        rows.append({"Family": SEL_FAMILY[s], "Rule": SEL_NAME[s], "Turns": len(o), "ΔP(gold) of the accepted answer (pp)": pct([x["dgold"] for x in o]),
                     "Correct after (%)": pct([x["ok"] for x in o]), "Answer changed (%)": pct([x["flip"] for x in o]),
                     "Not recorded accepted (%)": pct([x["nr"] for x in o]), "TV per question": float(np.mean([x["tv"] for x in o]))})
    T["table9_replay_all_turns"] = pd.DataFrame(rows)

    # ---- 출발 상태별 (첫 턴)
    first_sets = [ts for r in pool for ts in sets[r["key"]] if ts["turn"] == 1 and ts["cands"]]
    conf0 = np.array([ts["P"][ts["prev"]] for ts in first_sets])
    h0 = np.array([entropy(ts["P"]) / math.log(len(ts["P"])) for ts in first_sets])
    okf = np.array([ts["prev"] == ts["g"] for ts in first_sets])
    groups = {"All cases with a first question": np.ones(len(first_sets), bool),
              "Reader confidence < 50%": conf0 < 0.5, "Reader confidence 50–90%": (conf0 >= 0.5) & (conf0 < 0.9),
              "Reader confidence ≥ 90%": conf0 >= 0.9,
              "Normalized entropy ≥ 0.5": h0 >= 0.5, "Normalized entropy < 0.5": h0 < 0.5,
              "Reader initially correct": okf, "Reader initially wrong": ~okf}
    oks = {s: np.array([outcome(ts, ts["cands"], s)["ok"] for ts in first_sets]) for s in SELECTORS}
    rows = []
    for gname, m in groups.items():
        row = {"Starting state": gname, "Candidate sets": int(m.sum()), "Before (%)": pct(okf[m])}
        for s in ["random", "first"] + RULES + ["oracle"]:
            row[SEL_NAME[s]] = pct(oks[s][m])
        rows.append(row)
    T["table10_replay_by_starting_state"] = pd.DataFrame(rows)

    # ---- 규칙끼리 같은 후보를 채택하는 비율 (첫 턴, 후보 2개 이상)
    multi = [ts for ts in first_sets if len(ts["cands"]) >= 2]
    picks = np.array([[pick(ts["cands"], s, ts["g"]) for s in RULES] for ts in multi])
    agree = np.array([[100 * np.mean(picks[:, i] == picks[:, j]) for j in range(len(RULES))] for i in range(len(RULES))])
    T["table11_rule_agreement"] = pd.DataFrame(agree, columns=[RULE_NAME[s] for s in RULES]).assign(Rule=[RULE_NAME[s] for s in RULES]) \
        .loc[:, ["Rule"] + [RULE_NAME[s] for s in RULES]]
    F["agree"], F["n_multi"] = agree, len(multi)

    # ---- 후보 응답 하나를 더했을 때 (첫 턴의 후보 전부)
    rows, F["cand"] = [], {}
    cand = []
    for ts in first_sets:
        for pos, c in enumerate(ts["cands"]):
            ok_b, ok_a = ts["prev"] == ts["g"], c["new"] == ts["g"]
            cand.append(dict(label=c["label"], pos=pos + 1, ok_b=ok_b, ok_a=ok_a, flip=c["new"] != ts["prev"],
                             dgold=c["Q"][ts["g"]] - ts["P"][ts["g"]], dconf=c["Q"].max() - ts["P"].max(),
                             tv=0.5 * float(np.abs(c["Q"] - ts["P"]).sum()), conf=c["Q"].max(), js=c["v"]["js_surprise"]))
    cd = pd.DataFrame(cand)
    for lab in LABELS + ["all"]:
        s = cd if lab == "all" else cd[cd["label"] == lab]
        fixed, broken = (~s["ok_b"] & s["ok_a"]), (s["ok_b"] & ~s["ok_a"])
        other = s["flip"] & ~fixed & ~broken
        rows.append({"Answer": "All" if lab == "all" else LABEL_NAME[lab], "Candidates": len(s), "Share (%)": 100 * len(s) / len(cd),
                     "Mean ΔP(gold) (pp)": pct(s["dgold"]), "Mean Δconfidence (pp)": pct(s["dconf"]), "TV per question": s["tv"].mean(),
                     "Answer changed (%)": pct(s["flip"]), "Fixed: wrong → correct (%)": pct(fixed), "Broken: correct → wrong (%)": pct(broken),
                     "Wrong → another wrong answer (%)": pct(other), "Answer unchanged (%)": pct(~s["flip"]),
                     "Fixed, of initially wrong (%)": 100 * fixed.sum() / (~s["ok_b"]).sum(),
                     "Broken, of initially correct (%)": 100 * broken.sum() / s["ok_b"].sum()})
        F["cand"][lab] = rows[-1]
    T["table12_candidates_by_answer_type"] = pd.DataFrame(rows)
    rows = []
    for pos in sorted(cd["pos"].unique()):
        s = cd[cd["pos"] == pos]
        rows.append({"Position in the doctor's list": int(pos), "Candidates": len(s), "Yes (%)": pct(s["label"] == "yes"),
                     "No (%)": pct(s["label"] == "no"), "Not recorded (%)": pct(s["label"] == "not_recorded"),
                     "Mean ΔP(gold) (pp)": pct(s["dgold"]), "Correct after (%)": pct(s["ok_a"])})
    T["table13_candidates_by_position"] = pd.DataFrame(rows)
    F["cd"] = cd
    F["auroc_conf"] = auroc(cd["conf"], cd["ok_a"].astype(int))
    F["auroc_js"] = auroc(cd["js"], cd["ok_a"].astype(int))
    F["auroc_conf0"] = auroc(cases[pool[0]["key"]]["conf0"], ok0.astype(int))
    F["n_first_sets"], F["n_all_sets"] = len(first_sets), len(all_sets)
    return T, F


def guess_tables(runs: list, cases: dict, Trep: pd.DataFrame) -> tuple:
    """guess 방식: 묻기 전의 기댓값과 실제 응답으로 계산한 값, 가정 응답과 실제 응답의 차이."""
    rows, pts = [], []
    for r in runs:
        if r["use"] != "guess":
            continue
        d = []
        for x in r["recs"]:
            letters = list(x["confidence_trace"][0]["probs"].keys())
            g = letters.index(x["answer_idx"])
            for t in x["turns"]:
                a = t["asked"]
                c = next(c for c in t["candidates"] if c["selected"])
                P = pvec(t["t_before"], letters)
                real, hyp = c["realized"], c["expected"].get(a["label"])
                assert a["adopted"] and hyp is not None, (r["folder"], x["id"])
                Qr, Qh = pvec(real, letters), pvec(hyp, letters)
                d.append(dict(run=r["name"], label=a["label"], turn=t["turn"], expected=a["expected_delta_of_confidence"],
                              realized=a["delta_of_confidence"], hyp=hyp["delta_of_confidence"], same_pred=hyp["pred"] == real["pred"],
                              dgold_hyp=Qh[g] - P[g], dgold_real=Qr[g] - P[g], flip_real=real["pred"] != t["t_before"]["pred"],
                              flip_hyp=hyp["pred"] != t["t_before"]["pred"]))
        d = pd.DataFrame(d)
        pts.append(d)
        for lab in ["all"] + LABELS:
            s = d if lab == "all" else d[d["label"] == lab]
            rows.append({"Metric": r["name"], "Real answer": "All" if lab == "all" else LABEL_NAME[lab], "Questions asked": len(s),
                         "Share (%)": 100 * len(s) / len(d), "Share at the first question (%)": 100 * (s["turn"] == 1).sum() / (d["turn"] == 1).sum(),
                         "Expected Δ before asking": s["expected"].mean(), "Realized Δ": s["realized"].mean(),
                         "Δ under the assumed answer of the real type": s["hyp"].mean(),
                         "Spearman expected vs realized": spearman(s["expected"], s["realized"]),
                         "Spearman assumed vs realized": spearman(s["hyp"], s["realized"]),
                         "Same predicted answer, assumed vs real (%)": pct(s["same_pred"]),
                         "ΔP(gold) assumed (pp)": pct(s["dgold_hyp"]), "ΔP(gold) real (pp)": pct(s["dgold_real"]),
                         "Pearson r of ΔP(gold)": float(np.corrcoef(s["dgold_hyp"], s["dgold_real"])[0, 1]),
                         "Answer changed, assumed (%)": pct(s["flip_hyp"]), "Answer changed, real (%)": pct(s["flip_real"])})
    T = {"table14_guess_audit": pd.DataFrame(rows)}
    # ---- 채택된 질문 1개 뒤의 정확도: guess 실제 실행 vs patient 방식 재생 (같은 규칙, 기준들)
    rep = Trep[Trep["'Not recorded' answers"] == "Can be accepted"].set_index("Rule")
    rows = []
    for r in runs:
        if r["use"] == "guess":
            c = cases[r["key"]]
            rows.append({"How the question is chosen": f"Guess: {r['name']}", "Source": "Run",
                         "Accuracy after the first question (%)": pct(c["correct1"]), "Accuracy at the end (%)": pct(c["correct"]),
                         "Patient questions asked": c["n_patient_questions"].mean(), "Accepted questions": c["n_accepted"].mean()})
    for s in ["random", "first"] + [r["rule"] for r in runs if r["use"] == "guess"] + ["prob_gain"]:
        nm = SEL_NAME[s]
        if any(x["How the question is chosen"] == f"Answers seen: {nm}" or x["How the question is chosen"] == nm for x in rows):
            continue
        rows.append({"How the question is chosen": nm if s in BASELINES else f"Answers seen: {nm}", "Source": "Replay, mean of doctor samples",
                     "Accuracy after the first question (%)": rep.loc[nm, "Accuracy after the first question (%)"],
                     "Accuracy at the end (%)": float("nan"), "Patient questions asked": float("nan"), "Accepted questions": float("nan")})
    T["table15_first_question_by_mode"] = pd.DataFrame(rows)
    return T, pd.concat(pts, ignore_index=True) if pts else pd.DataFrame()


def paper_tables(T: dict) -> dict:
    t1, t2, t8 = T["table1_runs"], T["table2_questions"], T["table8_replay_first_question"]
    p1 = pd.DataFrame({"Setting": t1["Setting"], "Metric": t1["Metric"], "Acc. before (%)": t1["Accuracy before (%)"],
                       "Acc. after (%)": t1["Accuracy after (%)"], "Δ (pp)": t1["Δ accuracy (pp)"],
                       "Wrong → correct": t1["Wrong → correct"], "Correct → wrong": t1["Correct → wrong"],
                       "ΔP(gold) (pp)": t1["ΔP(gold) (pp)"], "Accepted questions": t2["Accepted questions"],
                       "Not recorded (%)": t2["Not recorded (%)"], "Answer changed per accepted question (%)": t2["Answer changed per accepted question (%)"]})
    a = t8[t8["'Not recorded' answers"] == "Can be accepted"].reset_index(drop=True)
    b = t8[t8["'Not recorded' answers"] == "Never accepted"].reset_index(drop=True)
    p2 = pd.DataFrame({"Family": a["Family"], "Rule": a["Rule"], "Acc. after first question (%)": a["Accuracy after the first question (%)"],
                       "SD across doctor samples (pp)": a["SD across doctor samples (pp)"],
                       "vs random candidate (pp)": a["vs random candidate (pp)"], "vs random 95% CI": a["vs random 95% CI"],
                       "Initially correct answers kept (%)": a["Initially correct answers kept (%)"],
                       "Initially wrong answers fixed (%)": a["Initially wrong answers fixed (%)"],
                       "Acc. without 'not recorded' (%)": b["Accuracy after the first question (%)"]})
    return {"paper1_runs": p1, "paper2_replay_first_question": p2}


TABLE_CAPTIONS = {
    "paper1_runs": "VoSA runs of one model that differ in the selection metric, in how the answer is used, and in whether 'not recorded' answers can be accepted.",
    "paper2_replay_first_question": "Selection rules replayed on the same first-turn candidate questions (mean over the doctor samples).",
    "table1_runs": "Accuracy, probability of the gold answer and reader confidence before and after the dialogue, per run.",
    "table2_questions": "Accepted questions per run: number, answer types, and how often an accepted answer changes the predicted answer.",
    "table3_run_pairs": "Pairs of runs compared on the same cases (exact McNemar test). Each run has its own sample of doctor questions.",
    "table4_accepted_by_answer_type": "Effect of each accepted question by the patient's answer type.",
    "table5_by_accepted_questions": "Accuracy after k accepted questions (cases that stopped earlier keep their last state).",
    "table6_early_stop": "Cases where the doctor asked no question, stop reasons, and the doctor's own answer.",
    "table7_calibration": "Calibration of the reader's confidence before and after the dialogue.",
    "table8_replay_first_question": "Replay of the first accepted question: every rule applied to the same candidate sets.",
    "table9_replay_all_turns": "One-step replay pooled over all turns: the answer each rule would accept.",
    "table10_replay_by_starting_state": "Accuracy after the first question by the reader's state before it (replay).",
    "table11_rule_agreement": "Share of first-turn candidate sets where two rules accept the same candidate (%).",
    "table12_candidates_by_answer_type": "What one candidate answer does to the reader, by answer type (all first-turn candidates).",
    "table13_candidates_by_position": "First-turn candidates by their position in the doctor's list.",
    "table14_guess_audit": "Guess mode: score before asking against the value realized by the real answer.",
    "table15_first_question_by_mode": "Accuracy after the first accepted question: guess runs against the replay of answer-seen selection.",
    "tableA1_replay_check": "Share of turns where replaying a run's own rule reproduces the candidate it accepted.",
}


# ======================================================================================= figure
FAM_STYLE = {"Confidence gain": dict(color="#257de0", marker="o"), "Belief change": dict(color="#f47230", marker="s"),
             "Challenge": dict(color="#00b894", marker="^"), "Mixed": dict(color="#4a4a4a", marker="D"),
             "No selection": dict(color="#9c9c9c", marker="o"), "Uses the gold answer": dict(color=INK, marker="*")}
GROUP_SHORT = {"patient+NR": "Answers seen before choosing", "guess+NR": "Chosen before asking (guess)",
               "patient, no NR": "Answers seen, no 'not recorded'"}
GROUP_STYLE = {"patient+NR": dict(color="#257de0", marker="o"), "guess+NR": dict(color="#f47230", marker="s"),
               "patient, no NR": dict(color="#00b894", marker="^")}
OUT_COLOR = {"fixed": C_GAIN, "broken": C_LOSS, "other": "#9c9c9c", "same": "#dedede"}
OUT_INK = {"fixed": "#ffffff", "broken": "#ffffff", "other": "#ffffff", "same": INK}
OUT_NAME = {"fixed": "Fixed (wrong → correct)", "broken": "Broken (correct → wrong)", "other": "Wrong → another wrong", "same": "Answer unchanged"}
REF = dict(color=INK2, lw=1.1, dashes=(6, 4), zorder=1)             # 기준선


def hrows(ax, margin_pt: float):
    """가로 점 그림의 공통 양식: 세로 격자만, y 눈금 없음."""
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def header(ax, y: float, text: str, margin_pt: float):
    ax.annotate(text, xy=(0, y), xycoords=("axes fraction", "data"), xytext=(-margin_pt, 0), textcoords="offset points",
                ha="left", va="center", fontsize=7.5, fontweight="bold", color=INK, annotation_clip=False)


def fig1_runs(runs, T, out):
    import matplotlib.pyplot as plt
    t1 = T["table1_runs"]
    ypos, heads, y = {}, [], 0.0
    for g in GROUPS:
        idx = sorted((i for i, r in enumerate(runs) if r["group"] == g), key=lambda i: -t1["Accuracy after (%)"].iloc[i])
        if not idx:
            continue
        heads.append((y, GROUP_SHORT[g]))
        y += 1
        for i in idx:
            ypos[i] = y
            y += 1
        y += 0.45
    margin = 158
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W2, 0.215 * y + 0.75), sharey=True, gridspec_kw=dict(width_ratios=[1.12, 1], wspace=0.07))
    fig.subplots_adjust(left=0.325, right=0.985, top=0.93, bottom=0.10)
    before = float(t1["Accuracy before (%)"].mode().iloc[0])
    ax1.axvline(before, **REF)
    ax1.annotate(f"Before questions {before:.1f}%", xy=(before, heads[0][0]), xytext=(4, 0), textcoords="offset points",
                 fontsize=7, color=INK2, va="center", ha="left")
    fd = []
    for i, yy in ypos.items():
        a = t1["Accuracy after (%)"].iloc[i]
        lo, hi = (float(v) for v in t1["Accuracy after 95% CI"].iloc[i].split(" to "))
        ax1.plot([lo, hi], [yy, yy], color="#9c9c9c", lw=1.2, solid_capstyle="round", zorder=2)
        ax1.plot(a, yy, "o", color=INK, ms=5.2, markeredgecolor="#ffffff", markeredgewidth=0.9, zorder=3)
        ax1.annotate(f"{a:.1f}", xy=(hi, yy), xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK, va="center")
        w, b = int(t1["Wrong → correct"].iloc[i]), int(t1["Correct → wrong"].iloc[i])
        ax2.barh(yy, w, height=0.56, color=C_GAIN, zorder=2)
        ax2.barh(yy, -b, height=0.56, color=C_LOSS, zorder=2)
        ax2.annotate(f"{w}", xy=(w, yy), xytext=(3, 0), textcoords="offset points", fontsize=7, color=INK, va="center")
        ax2.annotate(f"{b}", xy=(-b, yy), xytext=(-3, 0), textcoords="offset points", fontsize=7, color=INK, va="center", ha="right")
        fd.append(dict(setting=runs[i]["group"], metric=runs[i]["name"], accuracy_before=t1["Accuracy before (%)"].iloc[i],
                       accuracy_after=a, ci_lo=lo, ci_hi=hi, wrong_to_correct=w, correct_to_wrong=b))
    for yy, text in heads:
        header(ax1, yy, text, margin)
    ax1.set_yticks(list(ypos.values()))
    ax1.set_yticklabels([runs[i]["name"] for i in ypos])
    ax1.set_ylim(y - 0.6, -0.7)
    ax1.set_xlim(50.5, 65.5)
    ax1.set_xticks(range(52, 66, 2))
    ax1.set_xlabel("Accuracy after the dialogue (%)")
    ax2.axvline(0, color=AXIS, lw=0.8, zorder=1)
    m = max(t1["Wrong → correct"].max(), t1["Correct → wrong"].max())
    ax2.set_xlim(-m * 0.98, m * 1.22)
    ticks = [-150, -100, -50, 0, 50, 100, 150, 200]
    ax2.set_xticks([t for t in ticks if -m * 0.98 < t < m * 1.22])
    ax2.set_xticklabels([str(abs(t)) for t in ax2.get_xticks()])
    ax2.set_xlabel("Cases")
    y0 = heads[0][0]
    for x, name, col, ha in ((-m * 0.5, "Correct → wrong", C_LOSS, "center"), (m * 0.55, "Wrong → correct", C_GAIN, "center")):
        ax2.annotate(name, xy=(x, y0), fontsize=7, color=INK2, va="center", ha=ha, xytext=(5, 0), textcoords="offset points")
        ax2.plot([x - (len(name) * 1.95 + 6) * (ax2.get_xlim()[1] - ax2.get_xlim()[0]) / 205], [y0], "s", color=col, ms=4.2, clip_on=False)
    for ax in (ax1, ax2):
        hrows(ax, margin)
    ptitle(ax1, "a", "Accuracy by run")
    ptitle(ax2, "b", "Answers fixed and broken")
    save(fig, out, "fig1_runs")
    return pd.DataFrame(fd)


def replay_rows(t8, mode: str):
    """그림의 행 순서: family 순서, family 안에서는 정확도 순."""
    a = t8[t8["'Not recorded' answers"] == mode].set_index("Rule")
    ref = t8[t8["'Not recorded' answers"] == "Can be accepted"].set_index("Rule")["Accuracy after the first question (%)"]
    rows = []
    for fam in FAMILIES + ["No selection"]:
        sels = [s for s in SELECTORS if SEL_FAMILY[s] == fam]
        rows.append((fam, sorted(sels, key=lambda s: -ref[SEL_NAME[s]])))
    return a, rows


def fig2_replay(T, F, out):
    import matplotlib.pyplot as plt
    t8 = T["table8_replay_first_question"]
    _, rows = replay_rows(t8, "Can be accepted")
    ypos, heads, y = {}, [], 0.0
    for fam, sels in rows:
        heads.append((y, fam))
        y += 1
        for s in sels:
            ypos[s] = y
            y += 1
        y += 0.4
    margin = 132
    fig, axes = plt.subplots(1, 2, figsize=(W2, 0.205 * y + 0.75), sharey=True, sharex=True, gridspec_kw=dict(wspace=0.09))
    fig.subplots_adjust(left=0.275, right=0.985, top=0.93, bottom=0.10)
    before = 100 * F["ok0"].mean()
    fd = []
    for ax, allow, tag, title in ((axes[0], True, "a", "'Not recorded' can be accepted"), (axes[1], False, "b", "'Not recorded' never accepted")):
        res = F["first"][allow]
        ax.axvline(before, **REF)
        ax.annotate(f"Before questions {before:.1f}%", xy=(before, heads[0][0]), xytext=(4, 0), textcoords="offset points",
                    fontsize=7, color=INK2, va="center", ha="left")
        for s, yy in ypos.items():
            st = FAM_STYLE[SEL_FAMILY[s]]
            per = 100 * res[s]["ok"].mean(axis=1)
            ax.plot(per, np.full(len(per), yy), "o", color=st["color"], ms=2.6, alpha=0.38, markeredgewidth=0, zorder=2)
            ax.plot(per.mean(), yy, st["marker"], color=st["color"], ms=5.6, markeredgecolor="#ffffff", markeredgewidth=0.9, zorder=3)
            ax.annotate(f"{per.mean():.1f}", xy=(max(per.max(), per.mean()), yy), xytext=(5, 0), textcoords="offset points",
                        fontsize=7, color=INK, va="center")
            fd.append(dict(not_recorded="can be accepted" if allow else "never accepted", family=SEL_FAMILY[s], rule=SEL_NAME[s],
                           mean=per.mean(), **{f"sample_{i + 1}": v for i, v in enumerate(per)}))
        orc = 100 * res["oracle"]["ok"].mean()
        ax.annotate(f"Best candidate (oracle) {orc:.1f}% →", xy=(1, heads[-1][0]), xycoords=("axes fraction", "data"), xytext=(-2, 0),
                    textcoords="offset points", fontsize=7, color=INK2, va="center", ha="right")
        hrows(ax, margin)
        ax.set_xlabel("Accuracy after the first accepted question (%)")
        ptitle(ax, tag, title)
    for yy, text in heads:
        header(axes[0], yy, text, margin)
    axes[0].set_yticks(list(ypos.values()))
    axes[0].set_yticklabels([SEL_NAME[s] for s in ypos])
    axes[0].set_ylim(y - 0.6, -0.7)
    axes[0].set_xlim(52.0, 62.6)
    axes[0].set_xticks(range(54, 63, 2))
    save(fig, out, "fig2_replay_first_question")
    return pd.DataFrame(fd)


def fig3_tradeoff(T, F, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    t8 = T["table8_replay_first_question"]
    a = t8[t8["'Not recorded' answers"] == "Can be accepted"].set_index("Rule")
    fig = plt.figure(figsize=(W2, 3.75))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1], height_ratios=[1, 1.12], wspace=0.34, hspace=0.62,
                          left=0.075, right=0.985, top=0.925, bottom=0.115)
    ax = fig.add_subplot(gs[:, 0])
    # ---- (a) 고친 비율 대 지킨 비율. 등정확도 선: 정확도 = p·지킴 + (1-p)·고침  (p = 질문 전에 맞았던 비율)
    asked = F["asked"] > 0
    p0 = float(np.broadcast_to(F["ok0"][None, :], asked.shape)[asked].mean())
    x0, x1, y0, y1 = 17.0, 53.0, 55.0, 100.5
    for acc_ in (55, 60, 65, 70):
        xs = np.array([x0, x1])
        ys = (acc_ - (1 - p0) * xs) / p0
        ax.plot(xs, ys, color=GRID, lw=0.9, zorder=1)
        xe = x1 if ys[1] >= y0 else (acc_ - p0 * y0) / (1 - p0)
        ye = max(ys[1], y0)
        ax.annotate(f"{acc_}%", xy=(xe, ye), xytext=(3, 0) if ys[1] >= y0 else (0, -3), textcoords="offset points", fontsize=6.8, color=INK2,
                    va="center" if ys[1] >= y0 else "top", ha="left" if ys[1] >= y0 else "center", annotation_clip=False)
    ax.annotate("Accuracy after\nthe first question", xy=(x1, y1), xytext=(3, -1), textcoords="offset points", fontsize=6.8, color=INK2,
                va="top", ha="left", annotation_clip=False, linespacing=1.15)
    fd = []
    for s in RULES + ["first", "random", "oracle"]:
        st = FAM_STYLE[SEL_FAMILY[s]]
        fx, kp = a.loc[SEL_NAME[s], "Initially wrong answers fixed (%)"], a.loc[SEL_NAME[s], "Initially correct answers kept (%)"]
        ax.plot(fx, kp, st["marker"], color=st["color"], ms=8.5 if s == "oracle" else 6, markeredgecolor="#ffffff", markeredgewidth=0.9, zorder=3)
        fd.append(dict(rule=SEL_NAME[s], family=SEL_FAMILY[s], fixed=fx, kept=kp, accuracy_cases_with_question=p0 * kp + (1 - p0) * fx))
    lab = {"oracle": ("Best candidate (oracle)", (-6, -9), "right"), "switch_margin_entropy": ("Switch margin (entropy)", (7, 2), "left"),
           "prob_gain": ("Probability gain,\nEntropy reduction", (7, 3), "left"), "first": ("Doctor's first question", (7, -1), "left"),
           "random": ("Random candidate", (-3, -9), "center"), "state_js": ("State-dependent JS", (7, 2), "left"),
           "js_surprise": ("Belief-change metrics", (-12, 9), "right"), "switch_margin": ("Challenge metrics,\nSwitch margin", (-8, -9), "right")}
    for s, (text, off, ha) in lab.items():
        ax.annotate(text, xy=(a.loc[SEL_NAME[s], "Initially wrong answers fixed (%)"], a.loc[SEL_NAME[s], "Initially correct answers kept (%)"]),
                    xytext=off, textcoords="offset points", fontsize=7, color=INK, ha=ha, va="center", linespacing=1.15)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.grid(False)
    ax.set_xlabel("Initially wrong answers fixed (%)")
    ax.set_ylabel("Initially correct answers kept (%)")
    h = [Line2D([0], [0], ls="", marker=FAM_STYLE[f]["marker"], color=FAM_STYLE[f]["color"], markeredgecolor="#ffffff", ms=6, label=f)
         for f in FAMILIES + ["No selection"]]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, 0.0), handletextpad=0.3, labelspacing=0.35, borderaxespad=0.5)
    ptitle(ax, "a", "Fixing wrong answers against keeping correct ones")

    # ---- (b) 후보 응답 하나가 판독기의 답에 한 일 (응답 종류별)
    ax = fig.add_subplot(gs[0, 1])
    keys = [("fixed", "Fixed: wrong → correct (%)"), ("broken", "Broken: correct → wrong (%)"), ("other", "Wrong → another wrong answer (%)"),
            ("same", "Answer unchanged (%)")]
    fb = []
    for i, lab_ in enumerate(LABELS):
        row, left = F["cand"][lab_], 0.0
        for k, col in keys:
            v = row[col]
            ax.barh(i, v - 0.7, left=left + 0.35, height=0.52, color=OUT_COLOR[k], zorder=2)
            if v >= 6.5:
                ax.annotate(f"{v:.0f}", xy=(left + 0.35, i), xytext=(3, 0), textcoords="offset points", fontsize=7, color=OUT_INK[k], va="center")
            left += v
            fb.append(dict(answer=LABEL_NAME[lab_], outcome=OUT_NAME[k], share=v))
        ax.annotate(f"{row['Mean ΔP(gold) (pp)']:+.1f}", xy=(1, i), xycoords=("axes fraction", "data"), xytext=(26, 0), textcoords="offset points",
                    fontsize=7.5, color=INK, va="center", ha="right", annotation_clip=False)
    ax.annotate("ΔP(gold), pp", xy=(1, -0.62), xycoords=("axes fraction", "data"), xytext=(26, 0), textcoords="offset points", fontsize=7, color=INK2,
                va="center", ha="right", annotation_clip=False)
    ax.set_yticks(range(len(LABELS)))
    ax.set_yticklabels([LABEL_NAME[x] for x in LABELS])
    ax.set_ylim(len(LABELS) - 0.45, -0.95)
    ax.set_xlim(0, 100)
    ax.set_xlabel("First-turn candidates (%)")
    ax.grid(False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    hb = [Line2D([0], [0], ls="", marker="s", color=OUT_COLOR[k], ms=5.5, label=OUT_NAME[k]) for k, _ in keys]
    ax.legend(handles=hb, loc="upper left", bbox_to_anchor=(-0.26, -0.50), ncol=2, handletextpad=0.2, columnspacing=1.0, labelspacing=0.3)
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.03, pos.y0 + 0.055, pos.width - 0.075, pos.height - 0.055])
    ptitle(ax, "b", "What one answer does to the reader's answer")

    # ---- (c) 변화의 크기와 더한 뒤의 확신도 중 어느 쪽이 "더한 뒤 정답"을 가리키는가
    ax = fig.add_subplot(gs[1, 1])
    cd = F["cd"]
    fc = []
    for col, name, color, marker in (("conf", "Confidence after the answer", "#257de0", "o"), ("js", "Size of the change (JS)", "#f47230", "s")):
        q = pd.qcut(cd[col].rank(method="first"), 5, labels=False)
        ys = [100 * cd["ok_a"][q == i].mean() for i in range(5)]
        ax.plot(range(1, 6), ys, color=color, marker=marker, markeredgecolor="#ffffff", markeredgewidth=0.9, ms=5.6, lw=1.8, zorder=3)
        ax.annotate(name, xy=(5, ys[-1]), xytext=(-4, 9 if col == "conf" else -10), textcoords="offset points", fontsize=7, color=INK, ha="right", va="center")
        fc += [dict(predictor=name, quintile=i + 1, correct_after=v) for i, v in enumerate(ys)]
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels(["Lowest", "2", "3", "4", "Highest"])
    ax.set_xlabel("Fifth of the first-turn candidates")
    ax.set_ylabel("Correct after the answer (%)")
    ax.set_xlim(0.7, 5.3)
    lo_, hi_ = min(x["correct_after"] for x in fc), max(x["correct_after"] for x in fc)
    ax.set_ylim(5 * math.floor((lo_ - 4) / 5), 5 * math.ceil((hi_ + 4) / 5))
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.03, pos.y0, pos.width - 0.03, pos.height - 0.02])
    ptitle(ax, "c", "What predicts a correct answer afterwards")
    save(fig, out, "fig3_fixed_vs_broken")
    return pd.DataFrame(fd), pd.DataFrame(fb), pd.DataFrame(fc)


def fig4_agreement(F, out):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ag = F["agree"]
    n = len(RULES)
    cmap = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(5.0, 4.45))
    fig.subplots_adjust(left=0.30, right=0.985, top=0.80, bottom=0.03)
    lo = 10 * math.floor(ag.min() / 10)
    ax.imshow(ag, cmap=cmap, vmin=lo, vmax=100, aspect="equal")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{ag[i, j]:.0f}", ha="center", va="center", fontsize=6.6, color="#ffffff" if (ag[i, j] - lo) / (100 - lo) > 0.42 else INK)
    for k in range(n + 1):                                          # 칸 사이의 흰 틈, family 사이는 더 넓게
        wide = 0 < k < n and FAMILY[RULES[k]] != FAMILY[RULES[k - 1]]
        ax.axhline(k - 0.5, color="#ffffff", lw=4.0 if wide else 1.4)
        ax.axvline(k - 0.5, color="#ffffff", lw=4.0 if wide else 1.4)
    ax.set_xticks(range(n))
    ax.set_xticklabels([RULE_NAME[s] for s in RULES], rotation=40, ha="left", rotation_mode="anchor")
    ax.xaxis.tick_top()
    ax.set_yticks(range(n))
    ax.set_yticklabels([RULE_NAME[s] for s in RULES])
    ax.tick_params(length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for fam in FAMILIES:                                            # 왼쪽 여백의 family 이름
        idx = [i for i, s in enumerate(RULES) if FAMILY[s] == fam]
        ax.annotate(fam.replace(" ", "\n"), xy=(0, np.mean(idx)), xycoords=("axes fraction", "data"), xytext=(-142, 0), textcoords="offset points",
                    fontsize=7.5, fontweight="bold", color=INK, ha="left", va="center", annotation_clip=False, linespacing=1.15)
    save(fig, out, "fig4_rule_agreement")
    return pd.DataFrame(ag, index=[RULE_NAME[s] for s in RULES], columns=[RULE_NAME[s] for s in RULES]).reset_index(names="rule")


def fig5_guess(runs, cases, T, F, pts, out):
    import matplotlib.pyplot as plt
    if pts.empty:
        return None
    res = F["first"][True]
    guess = [r for r in runs if r["use"] == "guess"]
    blocks = [("Chosen before asking (guess): runs", [("run", r) for r in guess]),
              ("Chosen after seeing the answers: replay", [("sel", r["rule"]) for r in guess] + [("sel", "prob_gain")]),
              ("No selection: replay", [("sel", "first"), ("sel", "random")])]
    ypos, heads, y = [], [], 0.0
    for name, items in blocks:
        heads.append((y, name))
        y += 1
        for it in items:
            ypos.append((y, it))
            y += 1
        y += 0.4
    top_h, side = 0.2 * y + 0.1, 1.5                                # inch: 위 패널의 높이, 아래 산점도 한 변
    H = 0.25 + top_h + 0.84 + side + 0.48
    fig = plt.figure(figsize=(W2, H))
    ax = fig.add_axes([2.31 / W2, (0.48 + side + 0.84) / H, 3.95 / W2, top_h / H])
    margin = 172
    before = 100 * F["ok0"].mean()
    ax.axvline(before, **REF)
    ax.annotate(f"Before questions {before:.1f}%", xy=(before, heads[0][0]), xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK2, va="center")
    fa, labels = [], []
    for yy, (kind, it) in ypos:
        if kind == "run":
            v = 100 * cases[it["key"]]["correct1"].mean()
            ax.plot(v, yy, "s", color=GROUP_STYLE["guess+NR"]["color"], ms=5.6, markeredgecolor="#ffffff", markeredgewidth=0.9, zorder=3)
            ax.annotate(f"{v:.1f}", xy=(v, yy), xytext=(6, 0), textcoords="offset points", fontsize=7, color=INK, va="center")
            labels.append(it["name"])
            fa.append(dict(row=f"Guess: {it['name']}", source="run", accuracy_after_first_question=v))
        else:
            st = FAM_STYLE[SEL_FAMILY[it]] if it in BASELINES else GROUP_STYLE["patient+NR"]
            per = 100 * res[it]["ok"].mean(axis=1)
            ax.plot(per, np.full(len(per), yy), "o", color=st["color"], ms=2.6, alpha=0.38, markeredgewidth=0, zorder=2)
            ax.plot(per.mean(), yy, "o", color=st["color"], ms=5.6, markeredgecolor="#ffffff", markeredgewidth=0.9, zorder=3)
            ax.annotate(f"{per.mean():.1f}", xy=(per.max(), yy), xytext=(5, 0), textcoords="offset points", fontsize=7, color=INK, va="center")
            labels.append(SEL_NAME[it])
            fa.append(dict(row=SEL_NAME[it], source="replay", accuracy_after_first_question=per.mean()))
    for yy, text in heads:
        header(ax, yy, text, margin)
    ax.set_yticks([yy for yy, _ in ypos])
    ax.set_yticklabels(labels)
    ax.set_ylim(y - 0.6, -0.7)
    ax.set_xlim(52.0, 61.0)
    ax.set_xlabel("Accuracy after the first accepted question (%)")
    hrows(ax, margin)
    ptitle(ax, "a", "First question: chosen before asking against chosen after seeing the answers")
    fb = []
    for j, lab in enumerate(LABELS):
        ax = fig.add_axes([(0.62 + j * 2.38) / W2, 0.48 / H, side / W2, side / H])
        s = pts[pts["label"] == lab]
        ax.plot([-100, 100], [-100, 100], **REF)
        ax.plot(100 * s["dgold_hyp"], 100 * s["dgold_real"], "o", color="#257de0", ms=2.4, alpha=0.28, markeredgewidth=0, zorder=2)
        r = float(np.corrcoef(s["dgold_hyp"], s["dgold_real"])[0, 1])
        ax.annotate(f"n = {len(s):,}\nr = {r:.2f}\nsame answer {100 * s['same_pred'].mean():.0f}%", xy=(0.04, 0.965), xycoords="axes fraction",
                    fontsize=7, color=INK, va="top", ha="left", linespacing=1.2, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="none", alpha=0.88))
        ax.set_xlim(-100, 100)
        ax.set_ylim(-100, 100)
        ax.set_xticks([-100, -50, 0, 50, 100])
        ax.set_yticks([-100, -50, 0, 50, 100])
        ax.grid(axis="x", visible=True)
        assumed = {"yes": "\"Yes.\"", "no": "\"No.\"", "not_recorded": "the no-record reply"}[lab]
        ax.set_xlabel(f"ΔP(gold) with the assumed {assumed} (pp)" if lab != "not_recorded" else f"ΔP(gold) with {assumed} (pp)")
        if j == 0:
            ax.set_ylabel("ΔP(gold) with the real answer (pp)")
        ptitle(ax, "bcd"[j], f"Real answer: {LABEL_NAME[lab].lower() if lab == 'not_recorded' else LABEL_NAME[lab]}")
        fb.append(s.assign(real_answer=LABEL_NAME[lab])[["run", "real_answer", "turn", "dgold_hyp", "dgold_real", "same_pred", "expected", "realized"]])
    save(fig, out, "fig5_guess_mode")
    return pd.DataFrame(fa), pd.concat(fb, ignore_index=True)


def fig6_early_stop(runs, cases, traj, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    groups = [g for g in GROUPS if any(r["group"] == g for r in runs)]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.55), gridspec_kw=dict(wspace=0.42))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.165)
    # ---- (a) 채택된 질문 수의 분포
    ax = axes[0]
    cats = ["0", "1", "2", "3", "4+"]
    fa = []
    bw = 0.25
    for gi, g in enumerate(groups):
        rs = [r for r in runs if r["group"] == g]
        sh = np.array([[100 * np.mean((cases[r["key"]]["n_accepted"] == k) if k < 4 else (cases[r["key"]]["n_accepted"] >= 4)) for k in range(5)] for r in rs])
        x = np.arange(5) + (gi - (len(groups) - 1) / 2) * (bw + 0.035)
        ax.bar(x, sh.mean(axis=0), width=bw, color=GROUP_STYLE[g]["color"], zorder=2)
        fa += [dict(setting=GROUP_SHORT[g], accepted_questions=cats[k], share_mean=sh[:, k].mean(), share_min=sh[:, k].min(), share_max=sh[:, k].max(), runs=len(rs))
               for k in range(5)]
    ax.set_xticks(range(5))
    ax.set_xticklabels(cats)
    ax.set_xlabel("Accepted questions in the dialogue")
    ax.set_ylabel("Cases (%)")
    ax.set_ylim(0, 56)
    ptitle(ax, "a", "How many questions are accepted")
    # ---- (b) 채택된 질문 수별 질문 전 → 후 정확도 (patient + NR 실행을 모아서)
    ax = axes[1]
    g0 = groups[0]
    c = pd.concat([cases[r["key"]] for r in runs if r["group"] == g0], ignore_index=True)
    bins = [("0", c["n_accepted"] == 0), ("1", c["n_accepted"] == 1), ("2", c["n_accepted"] == 2), ("3+", c["n_accepted"] >= 3)]
    fb = []
    for i, (name, m) in enumerate(bins):
        b, a = 100 * c["correct0"][m].mean(), 100 * c["correct"][m].mean()
        ax.plot([i, i], [b, a], color="#9c9c9c", lw=1.4, zorder=2)
        ax.plot(i, b, "o", color="#9c9c9c", ms=5.6, markeredgecolor="#ffffff", markeredgewidth=0.9, zorder=3)
        ax.plot(i, a, "o", color=GROUP_STYLE[g0]["color"], ms=5.6, markeredgecolor="#ffffff", markeredgewidth=0.9, zorder=4)
        if abs(a - b) >= 3:
            ax.annotate(f"{b:.0f}", xy=(i, b), xytext=(0, -9 if a > b else 8), textcoords="offset points", fontsize=7, color=INK, ha="center", va="center")
        ax.annotate(f"{a:.0f}", xy=(i, a), xytext=(0, 8 if a >= b else -9), textcoords="offset points", fontsize=7, color=INK, ha="center", va="center")
        fb.append(dict(accepted_questions=name, cases_share=100 * m.mean(), accuracy_before=b, accuracy_after=a))
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([b[0] for b in bins])
    ax.set_xlim(-0.5, len(bins) - 0.5)
    ax.set_ylim(30, 75)
    ax.set_xlabel("Accepted questions in the dialogue")
    ax.set_ylabel("Accuracy (%)")
    ax.legend(handles=[Line2D([0], [0], ls="", marker="o", color="#9c9c9c", markeredgecolor="#ffffff", ms=5.6, label="Before questions"),
                       Line2D([0], [0], ls="", marker="o", color=GROUP_STYLE[g0]["color"], markeredgecolor="#ffffff", ms=5.6, label="After the dialogue")],
              loc="lower left", handletextpad=0.2, labelspacing=0.3, borderaxespad=0.3)
    ptitle(ax, "b", "Accuracy by questions accepted")
    # ---- (c) 채택된 질문 k 개 뒤의 정확도
    ax = axes[2]
    fc = []
    ks = np.arange(MAX_K + 1)
    ends = {}
    for g in groups:
        rs = [r for r in runs if r["group"] == g]
        ys = np.array([100 * traj[r["key"]]["correct"].mean(axis=1) for r in rs])
        st = GROUP_STYLE[g]
        ax.fill_between(ks, ys.min(axis=0), ys.max(axis=0), color=st["color"], alpha=0.10, lw=0, zorder=1)
        ax.plot(ks, ys.mean(axis=0), color=st["color"], marker=st["marker"], markeredgecolor="#ffffff", markeredgewidth=0.9, ms=5.4, lw=1.8, zorder=3)
        ends[g] = ys.mean(axis=0)[-1]
        fc += [dict(setting=GROUP_SHORT[g], k=int(k), accuracy_mean=ys[:, k].mean(), accuracy_min=ys[:, k].min(), accuracy_max=ys[:, k].max(), runs=len(rs)) for k in ks]
    ax.set_xticks(ks)
    ax.set_xlabel("Accepted questions so far")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlim(-0.2, MAX_K + 0.2)
    ax.set_ylim(52, 62)
    ptitle(ax, "c", "Accuracy after k questions")
    h = [Line2D([0], [0], color=GROUP_STYLE[g]["color"], marker=GROUP_STYLE[g]["marker"], markeredgecolor="#ffffff", ms=5.4, lw=1.8, label=GROUP_SHORT[g]) for g in groups]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(groups), columnspacing=1.8)
    save(fig, out, "fig6_accepted_questions")
    return pd.DataFrame(fa), pd.DataFrame(fb), pd.DataFrame(fc)


def make_figures(runs, cases, acc, traj, T, F, pts, out: Path):
    A.setup_style()
    fd = {"fig1_runs": fig1_runs(runs, T, out), "fig2_replay_first_question": fig2_replay(T, F, out)}
    fd["fig3a_fixed_vs_kept"], fd["fig3b_outcome_by_answer_type"], fd["fig3c_correct_by_fifth"] = fig3_tradeoff(T, F, out)
    fd["fig4_rule_agreement"] = fig4_agreement(F, out)
    g = fig5_guess(runs, cases, T, F, pts, out)
    if g is not None:
        fd["fig5a_first_question"], fd["fig5bcd_assumed_vs_real"] = g
    fd["fig6a_accepted_distribution"], fd["fig6b_accuracy_by_accepted"], fd["fig6c_accuracy_by_k"] = fig6_early_stop(runs, cases, traj, out)
    for name, df in fd.items():
        df.to_csv(out / "figdata" / f"{name}.csv", index=False)


# ======================================================================================= main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", type=Path, default=RUNS_DIR, help="실행 폴더들이 들어 있는 폴더")
    ap.add_argument("--out_dir", type=Path, default=OUT_DIR)
    ap.add_argument("--model_name", default=MODEL_NAME)
    ap.add_argument("--no_figures", action="store_true")
    args = ap.parse_args()
    out = args.out_dir
    for sub in ("figures", "figdata", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.runs_dir)
    cases, acc, traj = {}, {}, {}
    for r in runs:
        cases[r["key"]], acc[r["key"]], traj[r["key"]] = build_cases(r)
    T = run_tables(runs, cases, acc, traj)
    Tr, F = replay_tables(runs, cases)
    T.update(Tr)
    Tg, pts = guess_tables(runs, cases, T["table8_replay_first_question"])
    T.update(Tg)
    P = paper_tables(T)

    meta = pd.DataFrame([dict(run=r["key"], folder=r["folder"], setting=r["group"], metric=r["name"]) for r in runs])
    pd.concat([cases[r["key"]] for r in runs], ignore_index=True).merge(meta, on="run").to_csv(out / "case_level.csv", index=False, float_format="%.6g")
    pd.concat([acc[r["key"]] for r in runs], ignore_index=True).merge(meta, on="run").to_csv(out / "accepted_question_level.csv", index=False,
                                                                                             float_format="%.6g")
    rep = []                                                        # 재생: 케이스별로 의사 표본 평균 (짝 비교에 쓸 수 있게)
    for allow in (True, False):
        for s in SELECTORS:
            o = F["first"][allow][s]
            rep.append(pd.DataFrame(dict(not_recorded="can be accepted" if allow else "never accepted", family=SEL_FAMILY[s], rule=SEL_NAME[s],
                                         id=cases[runs[0]["key"]]["id"].to_numpy(), doctor_samples=len(F["pool"]),
                                         samples_with_question=o["acted"].sum(axis=0).astype(int), correct_before=F["ok0"].astype(int),
                                         correct_after=o["ok"].mean(axis=0), d_gold=o["dgold"].mean(axis=0),
                                         answer_changed=o["flip"].mean(axis=0), not_recorded_accepted=o["nr"].mean(axis=0))))
    pd.concat(rep, ignore_index=True).to_csv(out / "replay_first_question_case_level.csv", index=False, float_format="%.6g")

    md = [f"# VoSA selection metrics, {args.model_name}, {DATA_NAME}", "",
          f"Runs: {len(runs)} (from `{args.runs_dir.name}/`). Cases per run: {len(cases[runs[0]['key']])}. Questions are counted on the accepted-question basis.", ""]
    tex = []
    for name, df in {**P, **T}.items():
        df.to_csv(out / "tables" / f"{name}.csv", index=False)
        shown = df.head(20) if name == "table3_run_pairs" else df
        note = f" First 20 of {len(df)} pairs, sorted by p; the CSV has all." if name == "table3_run_pairs" else ""
        md += [f"## {name}", "", TABLE_CAPTIONS[name] + note, "", to_markdown(shown), ""]
        if name in P:
            tex += [to_latex(df, TABLE_CAPTIONS[name], f"tab:{name}"), ""]
    (out / "tables" / "tables.md").write_text("\n".join(md), encoding="utf-8")
    (out / "tables" / "paper_tables.tex").write_text("\n".join(tex), encoding="utf-8")
    key = dict(n_first_sets=F["n_first_sets"], n_all_sets=F["n_all_sets"], n_multi=F["n_multi"], auroc_confidence_after=F["auroc_conf"],
               auroc_change_size=F["auroc_js"], auroc_confidence_before=F["auroc_conf0"], doctor_samples=len(F["pool"]))
    (out / "tables" / "key_numbers.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    if not args.no_figures:
        make_figures(runs, cases, acc, traj, T, F, pts, out)
    print(to_markdown(P["paper1_runs"]))
    print()
    print(to_markdown(P["paper2_replay_first_question"]))
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
