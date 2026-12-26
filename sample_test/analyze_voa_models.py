#!/usr/bin/env python
"""VoA (Value_of_answer) 실행 결과를 모델별로 분석해 논문용 figure / table 을 만든다. LLM 호출 없음.

    cd Triage-QG/sample_test
    python analyze_voa_models.py
    python analyze_voa_models.py --out_dir /tmp/out --cov_threshold 0.6

입력 (아래 RUNS, ALLINFO, DATA_FILE 을 고치면 다른 실행에도 쓸 수 있다)
  - 모델별 dialogues.jsonl (run_voa_medqa.py 출력, 같은 케이스 집합)
  - 모델별 predictions.jsonl (test_all_info.py --context all 출력. 환자 정보 전체를 준 정확도 = 그 모델의 상한)
    없는 모델은 상한 비교(table11~17, fig11~13)에서 빠진다
  - 데이터 파일 (케이스별 atomic_facts: 초기 정보에 없는 환자 정보의 단위)
출력 (--out_dir, 기본은 results/analysis_voa_models/)
  - figures/*.pdf, *.png      논문용 figure (PDF 는 글꼴 포함 벡터, PNG 는 300 dpi)
  - tables/*.csv, tables.md, paper_tables.tex (열을 줄인 논문용), full_tables.tex
  - figdata/*.csv             figure 마다 그린 값 그대로
  - case_level.csv, turn_level.csv, adopted_qa_level.csv   직접 다시 그릴 때 쓰는 원자료

용어
  - turn t 의 상태: t 번째 턴까지 채택된 QA 가 들어간 정보에서 sub_answer_llm 이 낸 예상 정답·확률.
    대화가 t 보다 먼저 끝난 케이스는 마지막 상태를 그대로 쓴다 (모든 턴에서 분모는 전체 케이스).
  - full info: 같은 판독기(sub_answer_llm)에 context 전체를 주고 질문 없이 답하게 한 결과.
    gap closed = (VoA 최종 정확도 - 질문 전 정확도) / (full info 정확도 - 질문 전 정확도).
  - fact coverage: 케이스의 atomic_facts 중, 환자가 실제로 답한(yes/no) 응답들에 내용 토큰의
    cov_threshold(기본 0.5) 이상이 나온 사실의 비율 (IDF 가중 어휘 일치. LLM 판정 아님).
numpy, pandas, matplotlib 만 쓴다 (scipy 불필요).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent     # .../sample_test
RESULTS = HERE / "results"
ROOT = HERE.parent                         # .../Triage-QG
OUT_DIR = RESULTS / "analysis_voa_models"

# 표시 이름 → (results 기준 dialogues 경로, 환자 모델, 확률 읽는 방식). 순서 = 색·표 순서 (바꾸면 색도 바뀐다)
RUNS = {
    "gpt-6-luna": dict(
        path="gpt-6-luna/patient/voa_switch_margin_logprob_mean_tf_medqa_dev_close_3_20261125_164847/dialogues_dig.jsonl",
        reader="top-5 logprob"),
    "Llama-3.1-8B": dict(
        path="llama-3.1-8b/patient/voa_switch_margin_logit_mean_tf_medqa_dig_close_3_20261130_120546/dialogues.jsonl",
        reader="full logit"),
    "Phi-3-small": dict(
        path="phi-3-small/patient/voa_switch_margin_logit_mean_tf_medqa_dig_close_3_20261130_165810/dialogues.jsonl",
        reader="full logit"),
    "Qwen2.5-7B": dict(
        path="qwen2.5-7b/patient/voa_switch_margin_logit_mean_tf_medqa_dig_close_3_20261130_105833/dialogues.jsonl",
        reader="full logit"),
}
# 전체 정보 실행 (test_all_info.py, context=all): 표시 이름 → results 기준 predictions.jsonl.
# VoA 케이스의 id 만 골라 쓴다 (전체 dev 로 돌린 실행도 그대로 넣으면 된다). gpt-6-luna 는 아직 실행이 없다.
ALLINFO = {
    "Llama-3.1-8B": "llama-3.1-8b/all_info/allinfo_medqa_dig_all_close_llama-3.1-8b_20261202_025930/predictions.jsonl",
    "Phi-3-small": "phi-3-small/all_info/allinfo_medqa_dev_all_close_phi-3-small_20261202_024717/predictions.jsonl",
    "Qwen2.5-7B": "qwen2.5-7b/all_info/allinfo_medqa_dev_all_close_qwen2.5-7b_20261202_022410/predictions.jsonl",
}
DATA_FILE = ROOT / "dataset" / "medqa_dev_convo_dig.jsonl"

MAX_TURN = 10
ANSWERED = ("yes", "no")
COV_BINS = [-1, 0.15, 0.30, 0.45, 1.01]
COV_LABELS = ["0–15", "15–30", "30–45", ">45"]
MIN_N = 10                                  # 이보다 작은 칸은 figure 에서 흐리게 그린다
OUTCOMES = ["kept_correct", "repaired", "harmed", "wrong_other", "wrong_same"]
OUTCOME_LABEL = {"kept_correct": "Correct → correct", "repaired": "Wrong → correct", "harmed": "Correct → wrong",
                 "wrong_other": "Wrong → other wrong", "wrong_same": "Wrong, unchanged"}
STOPS = ["doctor_sufficient", "no_question", "max_turn"]
STOP_LABEL = {"doctor_sufficient": "Doctor answers", "no_question": "No new question", "max_turn": "Turn limit"}
MIN_ACTIVE = 30                             # 턴별 비율을 그릴 때 필요한 진행 중 케이스 수

# ======================================================================================= 텍스트 매칭 (coverage)
_STOP = set("""a an the of or and to in on at is are was were be been being am do does did done have has had having he she his her hers him it its
they them their i me my mine we our us you your yours that this these those there here with for by as from into than then so but if not no yes nor
patient patients record records recorded medical says said say report reports reported reporting noted notes note shows show showed shown showing
reveals reveal revealed also any some which who whom whose what when where while during about over under after before since until up down out off
again further very can could would should may might will shall mr mrs ms dr presents presented present brought comes came come seen
mention mentions mentioned state states stated s t d m ve re ll o""".split())
_TOK = re.compile(r"[a-z]+|\d+(?:\.\d+)?")
_SUFFIX = (("iness", "y"), ("ies", "y"), ("sses", "ss"), ("ically", "ic"), ("ation", "ate"), ("ings", ""), ("ing", ""),
           ("edly", ""), ("ed", ""), ("ly", ""), ("es", ""), ("s", ""))


def _stem(w: str) -> str:
    if w[0].isdigit():
        return w
    for suf, rep in _SUFFIX:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: len(w) - len(suf)] + rep
    return w


def content_tokens(text: str) -> list:
    """소문자화 → 사실 번호('3. ') 제거 → 불용어 제거 → 가벼운 어간 추출."""
    text = text.lower().replace("’", "'").replace("–", "-").replace("°", " ")
    text = re.sub(r"^\s*\d+\.\s+", "", text)
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text)
    return [_stem(w) for w in _TOK.findall(text) if w not in _STOP and (len(w) > 1 or w.isdigit())]


def build_idf(docs: list) -> tuple:
    df: dict = {}
    for d in docs:
        for w in set(content_tokens(d)):
            df[w] = df.get(w, 0) + 1
    n = len(docs)
    return {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()}, math.log((n + 1) / 0.5)


def fact_recall(fact_tokens: set, text_tokens: set, idf: dict, idf0: float) -> float:
    """사실의 내용 토큰 중 text 에 나온 비율 (IDF 가중)."""
    den = sum(idf.get(w, idf0) for w in fact_tokens)
    if den <= 0:
        return 0.0
    return sum(idf.get(w, idf0) for w in fact_tokens if w in text_tokens) / den


# ======================================================================================= 통계 도우미
def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def boot_mean_ci(x, n_boot: int = 2000, seed: int = 0) -> tuple:
    """평균의 percentile bootstrap 95% CI (케이스 단위 재표본)."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def boot_ratio_ci(num, den, n_boot: int = 2000, seed: int = 0) -> tuple:
    """Σnum / Σden 의 케이스 단위 bootstrap 95% CI."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    d = den[idx].sum(axis=1)
    r = np.where(d > 0, num[idx].sum(axis=1) / np.where(d > 0, d, 1), np.nan)
    return (float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5)))


def boot_gap_closed(init, cur, full, n_boot: int = 2000, seed: int = 0) -> tuple:
    """(mean(cur) - mean(init)) / (mean(full) - mean(init)) 의 케이스 단위 bootstrap 95% CI (같은 케이스를 함께 재표본)."""
    init, cur, full = (np.asarray(a, dtype=float) for a in (init, cur, full))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(init), size=(n_boot, len(init)))
    den = full[idx].mean(axis=1) - init[idx].mean(axis=1)
    num = cur[idx].mean(axis=1) - init[idx].mean(axis=1)
    r = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    return (float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5)))


def mcnemar_exact(b: int, c: int) -> float:
    """불일치 쌍 (b, c) 의 양측 exact McNemar p."""
    n = b + c
    if n == 0:
        return 1.0
    p = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * p)


def auroc(score, label) -> float:
    """score 가 클수록 label=1 이라고 볼 때의 AUROC (동률은 평균 순위)."""
    score, label = np.asarray(score, float), np.asarray(label, int)
    n1, n0 = int(label.sum()), int((1 - label).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(score).rank(method="average").to_numpy()
    return float((r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(a, b) -> float:
    a, b = pd.Series(list(a), dtype=float), pd.Series(list(b), dtype=float)
    if len(a) < 3 or a.nunique() < 2 or b.nunique() < 2:
        return float("nan")
    return float(np.corrcoef(a.rank().to_numpy(), b.rank().to_numpy())[0, 1])


def ece(conf, correct, n_bins: int = 10) -> float:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    out = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(out)


# ======================================================================================= 표 만들기
def load_jsonl(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_full_info(results_dir: Path, runs: dict, data: dict) -> dict:
    """모델 → {id: 전체 정보 실행 레코드}. VoA 케이스의 id 만 남기고, 정답과 context 가 데이터 파일과 같은지 확인한다."""
    out = {}
    for m, rel in ALLINFO.items():
        if m not in runs:
            continue
        path = Path(results_dir) / rel
        if not path.exists():
            print(f"[full info] {m}: {path} 없음 → 상한 비교에서 제외")
            continue
        recs = {str(r["id"]): r for r in load_jsonl(path)}
        ids = [str(r["id"]) for r in runs[m]]
        missing = [i for i in ids if i not in recs]
        if missing:
            print(f"[full info] {m}: VoA 케이스 {len(missing)}건이 전체 정보 실행에 없음 → 상한 비교에서 제외")
            continue
        assert all(recs[i]["answer_idx"] == data[i]["answer_idx"] for i in ids), f"{m}: 정답이 데이터 파일과 다릅니다"
        same = sum(recs[i].get("patient_info") == " ".join(str(x).strip() for x in data[i]["context"] if str(x).strip()) for i in ids)
        print(f"[full info] {m}: {len(ids)} cases (run has {len(recs)}), context identical to data file: {same}/{len(ids)}")
        out[m] = {i: recs[i] for i in ids}
    return out


def flip_type(prev_pred: str, new_pred: str, gold: str) -> str:
    if prev_pred == new_pred:
        return "none"
    if new_pred == gold:
        return "wrong_to_correct"
    if prev_pred == gold:
        return "correct_to_wrong"
    return "wrong_to_wrong"


def outcome_type(init_pred: str, final_pred: str, gold: str) -> str:
    if init_pred == gold:
        return "kept_correct" if final_pred == gold else "harmed"
    if final_pred == gold:
        return "repaired"
    return "wrong_same" if init_pred == final_pred else "wrong_other"


def build_tables(runs: dict, data: dict, cov_threshold: float = 0.5, full: dict | None = None):
    """runs: {모델: dialogues 레코드 목록}, data: {id: 데이터 레코드}, full: {모델: {id: 전체 정보 레코드}}
    → case_df, turn_df, adopt_df, question_df."""
    idf, idf0 = build_idf([f for r in data.values() for f in r["atomic_facts"]])
    fact_toks = {cid: [set(content_tokens(f)) for f in r["atomic_facts"]] for cid, r in data.items()}
    case_rows, turn_rows, adopt_rows, q_rows = [], [], [], []
    for model, rows in runs.items():
        for r in rows:
            cid, gold = str(r["id"]), r["answer_idx"]
            facts, trace = fact_toks[cid], r["confidence_trace"]
            fr = (full or {}).get(model, {}).get(cid)            # 전체 정보를 줬을 때의 결과 (없으면 None)

            def cov(tokens: set) -> tuple:
                rec = [fact_recall(f, tokens, idf, idf0) for f in facts]
                return (float(np.mean(rec)), float(np.mean([x >= cov_threshold for x in rec]))) if rec else (np.nan, np.nan)

            def tv_to_full(s: dict) -> float:
                """전체 정보 분포와의 total variation 거리."""
                if fr is None:
                    return np.nan
                return 0.5 * sum(abs(s["probs"].get(j, 0.0) - fr["probs"].get(j, 0.0)) for j in fr["probs"])

            def state_cols(s: dict) -> dict:
                return dict(pred=s["pred"], correct=s["pred"] == gold, confidence=s["confidence"],
                            gold_prob=s["gold_prob"], entropy=s["entropy"],
                            agree_full=(s["pred"] == fr["prediction"]) if fr is not None else np.nan,
                            tv_full=tv_to_full(s))

            elicited, used = set(), set()          # 답을 받은 응답 전체 / 채택된 응답의 내용 토큰
            n_adopt = cum_q = cum_ans = 0
            state = trace[0]
            zero = dict(new_q=0, new_answered=0, cum_q=0, cum_answered=0, cum_adopted=0,
                        cov_soft=0.0, cov_fact=0.0, cov_used_soft=0.0, cov_used_fact=0.0)
            turn_rows.append(dict(model=model, id=cid, turn=0, active=True, adopted=False, flip="none",
                                  **state_cols(state), **zero))
            per_turn = {}
            for t in r["turns"]:
                labels = [qa["label"] for qa in t["t_qa"]]
                for qa in t["t_qa"]:
                    q_rows.append(dict(model=model, id=cid, turn=t["turn"], label=qa["label"]))
                    if qa["label"] in ANSWERED:
                        elicited |= set(content_tokens(qa["answer"]))
                cum_q += len(labels)
                cum_ans += sum(l in ANSWERED for l in labels)
                flip, adopted = "none", False
                if t["candidates"]:
                    adopted = True
                    n_adopt += 1
                    prev, state = state, trace[n_adopt]
                    flip = flip_type(prev["pred"], state["pred"], gold)
                    cands = t["candidates"]
                    si = next(i for i, c in enumerate(cands) if c.get("selected"))
                    sel = cands[si]
                    used |= set(content_tokens(sel["answer"]))
                    score = [c["delta_of_confidence"] for c in cands]
                    gp = [c["gold_prob"] for c in cands]
                    adopt_rows.append(dict(
                        model=model, id=cid, turn=t["turn"], k=n_adopt, born_turn=sel["born_turn"],
                        carried=bool(sel.get("carried")), label=sel["label"], n_candidates=len(cands),
                        score=sel["delta_of_confidence"],
                        tie_at_max=sum(abs(s - max(score)) < 1e-9 for s in score) >= 2, selected_first=si == 0,
                        conf_before=prev["confidence"], conf_after=state["confidence"],
                        d_conf=state["confidence"] - prev["confidence"],
                        gold_before=prev["gold_prob"], gold_after=state["gold_prob"],
                        d_gold=state["gold_prob"] - prev["gold_prob"], d_entropy=prev["entropy"] - state["entropy"],
                        flip=flip, answer_changed=flip != "none",
                        correct_before=prev["pred"] == gold, correct_after=state["pred"] == gold,
                        regret_gold=max(gp) - sel["gold_prob"]))
                (cs, cf), (us, uf) = cov(elicited), cov(used)
                per_turn[t["turn"]] = dict(adopted=adopted, flip=flip, state=state, new_q=len(labels),
                                           new_answered=sum(l in ANSWERED for l in labels), cum_q=cum_q,
                                           cum_answered=cum_ans, cum_adopted=n_adopt,
                                           cov_soft=cs, cov_fact=cf, cov_used_soft=us, cov_used_fact=uf)
            last = per_turn[max(per_turn)] if per_turn else None
            for tt in range(1, MAX_TURN + 1):
                active = tt in per_turn
                p = per_turn[tt] if active else last
                keep = {k: (p[k] if p else 0) for k in zero}
                if not active:
                    keep["new_q"] = keep["new_answered"] = 0
                turn_rows.append(dict(model=model, id=cid, turn=tt, active=active,
                                      adopted=p["adopted"] if active else False, flip=p["flip"] if active else "none",
                                      **state_cols(p["state"] if p else trace[0]), **keep))
            init, fin = trace[0], trace[-1]
            (cs, cf), (us, uf) = cov(elicited), cov(used)
            brier = lambda s: sum((pr - (1.0 if j == gold else 0.0)) ** 2 for j, pr in s["probs"].items())
            case_rows.append(dict(
                model=model, id=cid, gold=gold, n_facts=len(facts),
                init_pred=init["pred"], final_pred=fin["pred"],
                init_correct=init["pred"] == gold, final_correct=fin["pred"] == gold,
                ever_correct=any(s["pred"] == gold for s in trace),
                outcome=outcome_type(init["pred"], fin["pred"], gold),
                answer_changed=init["pred"] != fin["pred"], n_answer_changes=r["n_answer_changes"],
                init_conf=init["confidence"], final_conf=fin["confidence"],
                init_gold_prob=init["gold_prob"], final_gold_prob=fin["gold_prob"],
                init_brier=brier(init), final_brier=brier(fin),
                n_turns=r["n_turns"], n_adopted=r["n_selected"], n_patient_q=r["n_patient_questions"],
                n_yes=r["n_yes"], n_no=r["n_no"], n_not_recorded=r["n_not_recorded"], n_answered=r["n_yes"] + r["n_no"],
                cov_soft=cs, cov_fact=cf, cov_used_soft=us, cov_used_fact=uf,
                stop_reason=r["stop_reason"], doctor_agrees=r.get("doctor_agrees"), llm_calls=r.get("llm_calls"),
                has_full=fr is not None,
                full_pred=fr["prediction"] if fr else None, full_correct=bool(fr["correct"]) if fr else np.nan,
                full_conf=fr["confidence"] if fr else np.nan, full_gold_prob=fr["gold_prob"] if fr else np.nan,
                full_brier=brier(fr) if fr else np.nan,
                agree_full_init=(init["pred"] == fr["prediction"]) if fr else np.nan,
                agree_full_final=(fin["pred"] == fr["prediction"]) if fr else np.nan,
                tv_full_init=tv_to_full(init), tv_full_final=tv_to_full(fin)))
    return pd.DataFrame(case_rows), pd.DataFrame(turn_rows), pd.DataFrame(adopt_rows), pd.DataFrame(q_rows)


def budget_curve(runs: dict, budgets=range(0, 31)) -> pd.DataFrame:
    """환자 질문 예산 B 이하인 마지막 상태에서 답했을 때의 정확도."""
    out = []
    for model, rows in runs.items():
        seqs = []
        for r in rows:
            gold, trace = r["answer_idx"], r["confidence_trace"]
            seq, cq, k = [(0, trace[0]["pred"] == gold)], 0, 0
            for t in r["turns"]:
                cq += len(t["t_qa"])
                k += bool(t["candidates"])
                seq.append((cq, trace[k]["pred"] == gold))
            seqs.append(seq)
        for b in budgets:
            c = np.array([[ok for q, ok in s if q <= b][-1] for s in seqs], dtype=float)
            lo, hi = wilson(int(c.sum()), len(c))
            out.append(dict(model=model, budget=b, accuracy=c.mean(), ci_lo=lo, ci_hi=hi, n=len(c)))
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------- 요약 표
def summarize(case: pd.DataFrame, turn: pd.DataFrame, adopt: pd.DataFrame, q: pd.DataFrame, budget: pd.DataFrame,
              models: list) -> dict:
    T = {}
    pct = lambda x: 100 * float(x)

    # ---- 1. 주 결과
    rows = []
    for m in models:
        g = case[case.model == m]
        n = len(g)
        k0, k1 = int(g.init_correct.sum()), int(g.final_correct.sum())
        lo, hi = wilson(k1, n)
        rep, harm = int((g.outcome == "repaired").sum()), int((g.outcome == "harmed").sum())
        gain = pct(k1 / n - k0 / n)
        rows.append({
            "Model": m, "Reader prob.": RUNS[m]["reader"] if m in RUNS else "", "N": n,
            "Acc@0 (%)": pct(k0 / n), "Final acc (%)": pct(k1 / n), "95% CI lo": pct(lo), "95% CI hi": pct(hi),
            "Gain (pp)": gain, "McNemar p": mcnemar_exact(rep, harm),
            "Ever correct (%)": pct(g.ever_correct.mean()), "Answer changed (%)": pct(g.answer_changed.mean()),
            "Turns": g.n_turns.mean(), "Adopted QA": g.n_adopted.mean(), "Patient Qs": g.n_patient_q.mean(),
            "Answered (%)": pct(g.n_answered.sum() / max(1, g.n_patient_q.sum())),
            "Fact coverage (%)": pct(g.cov_fact.mean()), "Soft coverage (%)": pct(g.cov_soft.mean()),
            "Used fact coverage (%)": pct(g.cov_used_fact.mean()),
            "Gain per patient Q (pp)": gain / g.n_patient_q.mean() if g.n_patient_q.mean() else np.nan,
            "Gain per 10pp coverage (pp)": gain / (10 * g.cov_fact.mean()) if g.cov_fact.mean() else np.nan,
            "LLM calls / case": g.llm_calls.mean()})
    T["table1_main"] = pd.DataFrame(rows)

    # ---- 2. 턴별 (전체 케이스 분모, 끝난 케이스는 마지막 상태 유지)
    rows = []
    for m in models:
        g = turn[turn.model == m]
        prev = None
        for t in range(0, MAX_TURN + 1):
            s = g[g.turn == t]
            n = len(s)
            cur = dict(acc=s.correct.mean(), conf=s.confidence.mean(), gold=s.gold_prob.mean())
            fl = s.flip.value_counts()
            a_lo, a_hi = wilson(int(s.correct.sum()), n)
            c_lo, c_hi = boot_mean_ci(s.confidence, seed=t)
            rows.append({
                "Model": m, "Turn": t, "N": n, "Active (%)": pct(s.active.mean()),
                "Accuracy (%)": pct(cur["acc"]), "Acc CI lo": pct(a_lo), "Acc CI hi": pct(a_hi),
                "Δ accuracy (pp)": pct(cur["acc"] - prev["acc"]) if prev else 0.0,
                "Mean confidence (%)": pct(cur["conf"]), "Conf CI lo": pct(c_lo), "Conf CI hi": pct(c_hi),
                "Δ confidence (pp)": pct(cur["conf"] - prev["conf"]) if prev else 0.0,
                "Mean P(gold) (%)": pct(cur["gold"]), "Δ P(gold) (pp)": pct(cur["gold"] - prev["gold"]) if prev else 0.0,
                "Overconfidence gap (pp)": pct(cur["conf"] - cur["acc"]),
                "Adopted (%)": pct(s.adopted.mean()),
                "Wrong→correct (%)": pct(fl.get("wrong_to_correct", 0) / n),
                "Correct→wrong (%)": pct(fl.get("correct_to_wrong", 0) / n),
                "Wrong→wrong (%)": pct(fl.get("wrong_to_wrong", 0) / n),
                "Cum. patient Qs": s.cum_q.mean(), "Cum. answered": s.cum_answered.mean(),
                "Cum. fact coverage (%)": pct(s.cov_fact.mean())})
            prev = cur
    T["table2_turnwise"] = pd.DataFrame(rows)

    # ---- 3. 초기 답 → 최종 답
    rows = []
    for m in models:
        g = case[case.model == m]
        n = len(g)
        c = g.outcome.value_counts()
        rep, harm = int(c.get("repaired", 0)), int(c.get("harmed", 0))
        row = {"Model": m, "N": n}
        for o in OUTCOMES:
            row[f"{OUTCOME_LABEL[o]} (n)"] = int(c.get(o, 0))
            row[f"{OUTCOME_LABEL[o]} (%)"] = pct(c.get(o, 0) / n)
        init_wrong, init_right = int((~g.init_correct).sum()), int(g.init_correct.sum())
        row.update({"Answer changed (%)": pct(g.answer_changed.mean()),
                    "Changed → correct (% of changed)": pct(rep / max(1, int(g.answer_changed.sum()))),
                    "Repair rate (% of initially wrong)": pct(rep / max(1, init_wrong)),
                    "Harm rate (% of initially correct)": pct(harm / max(1, init_right)),
                    "Repair : harm": rep / harm if harm else np.nan, "McNemar p": mcnemar_exact(rep, harm)})
        rows.append(row)
    T["table3_transition"] = pd.DataFrame(rows)

    # ---- 4. coverage 구간별 정확도
    rows = []
    cc = case.assign(cov_bin=pd.cut(case.cov_fact, COV_BINS, labels=COV_LABELS))
    for m in models:
        for b in COV_LABELS:
            g = cc[(cc.model == m) & (cc.cov_bin == b)]
            n = len(g)
            if n == 0:
                rows.append({"Model": m, "Fact coverage bin (%)": b, "N": 0})
                continue
            lo, hi = wilson(int(g.final_correct.sum()), n)
            rows.append({"Model": m, "Fact coverage bin (%)": b, "N": n, "Mean coverage (%)": pct(g.cov_fact.mean()),
                         "Mean patient Qs": g.n_patient_q.mean(), "Acc@0 (%)": pct(g.init_correct.mean()),
                         "Final acc (%)": pct(g.final_correct.mean()), "Final CI lo": pct(lo), "Final CI hi": pct(hi),
                         "Gain (pp)": pct(g.final_correct.mean() - g.init_correct.mean()),
                         "Answer changed (%)": pct(g.answer_changed.mean())})
    T["table4_coverage_bins"] = pd.DataFrame(rows)

    # ---- 5. 종료 사유
    rows = []
    for m in models:
        g0 = case[case.model == m]
        for s in STOPS:
            g = g0[g0.stop_reason == s]
            n = len(g)
            lo, hi = wilson(int(g.final_correct.sum()), n) if n else (np.nan, np.nan)
            rows.append({"Model": m, "Stop reason": STOP_LABEL[s], "N": n, "Share (%)": pct(n / len(g0)),
                         "Final acc (%)": pct(g.final_correct.mean()) if n else np.nan, "CI lo": pct(lo), "CI hi": pct(hi),
                         "Acc@0 (%)": pct(g.init_correct.mean()) if n else np.nan,
                         "Turns": g.n_turns.mean() if n else np.nan, "Patient Qs": g.n_patient_q.mean() if n else np.nan,
                         "Fact coverage (%)": pct(g.cov_fact.mean()) if n else np.nan})
    T["table5_stop_reason"] = pd.DataFrame(rows)

    # ---- 6. 보정
    rows = []
    for m in models:
        g = case[case.model == m]
        for tag, conf, ok, br in (("Initial (t=0)", g.init_conf, g.init_correct, g.init_brier),
                                  ("Final", g.final_conf, g.final_correct, g.final_brier)):
            rows.append({"Model": m, "State": tag, "Accuracy (%)": pct(ok.mean()), "Mean confidence (%)": pct(conf.mean()),
                         "Gap (pp)": pct(conf.mean() - ok.mean()), "ECE": ece(conf, ok), "Brier": br.mean(),
                         "AUROC (conf → correct)": auroc(conf, ok), "Conf ≥ 0.99 (%)": pct((conf >= 0.99).mean()),
                         "Acc when conf ≥ 0.99 (%)": pct(ok[conf >= 0.99].mean()) if (conf >= 0.99).any() else np.nan})
    T["table6_calibration"] = pd.DataFrame(rows)

    # ---- 7. 채택된 QA 단위
    rows = []
    for m in models:
        a = adopt[adopt.model == m]
        n = len(a)
        multi = a[a.n_candidates >= 2]
        fl = a.flip.value_counts()
        rows.append({
            "Model": m, "Adopted QA": n, "Turns with ≥2 candidates (%)": pct(len(multi) / n),
            "Tie at max, ≥2 candidates (%)": pct(multi.tie_at_max.mean()),
            "First candidate chosen, ≥2 candidates (%)": pct(multi.selected_first.mean()),
            "Mean Δ confidence (pp)": pct(a.d_conf.mean()), "Mean Δ P(gold) (pp)": pct(a.d_gold.mean()),
            "P(gold) up (%)": pct((a.d_gold > 0.01).mean()), "P(gold) flat (%)": pct((a.d_gold.abs() <= 0.01).mean()),
            "P(gold) down (%)": pct((a.d_gold < -0.01).mean()),
            "Answer changed (%)": pct(a.answer_changed.mean()),
            "Wrong→correct (n)": int(fl.get("wrong_to_correct", 0)), "Correct→wrong (n)": int(fl.get("correct_to_wrong", 0)),
            "Wrong→wrong (n)": int(fl.get("wrong_to_wrong", 0)),
            "Spearman(Δconf, ΔP(gold))": spearman(a.d_conf, a.d_gold), "Spearman(score, ΔP(gold))": spearman(a.score, a.d_gold),
            "Mean hindsight regret": a.regret_gold.mean()})
    T["table7_adopted_qa"] = pd.DataFrame(rows)

    # ---- 8. 모델 쌍 비교 (같은 케이스)
    wide = case.pivot(index="id", columns="model", values="final_correct")[models]
    rows = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            only_a, only_b = int((wide[a] & ~wide[b]).sum()), int((~wide[a] & wide[b]).sum())
            rows.append({"Model A": a, "Model B": b, "Both correct": int((wide[a] & wide[b]).sum()),
                         "Only A": only_a, "Only B": only_b, "Both wrong": int((~wide[a] & ~wide[b]).sum()),
                         "Acc diff A−B (pp)": pct(wide[a].mean() - wide[b].mean()), "McNemar p": mcnemar_exact(only_a, only_b)})
    T["table8_pairwise"] = pd.DataFrame(rows)
    k = wide.sum(axis=1).value_counts().sort_index()
    T["table8b_n_models_correct"] = pd.DataFrame({"Models correct": [int(i) for i in k.index], "Cases": [int(v) for v in k.values],
                                                   "Share (%)": [100 * float(v) / len(wide) for v in k.values]})

    # ---- 9. 턴별 질문 수와 답변 비율
    rows = []
    for m in models:
        g = q[q.model == m]
        for t in list(range(1, MAX_TURN + 1)) + ["all"]:
            s = g if t == "all" else g[g.turn == t]
            n = len(s)
            rows.append({"Model": m, "Turn": t, "Questions asked": n,
                         "Yes (%)": pct((s.label == "yes").mean()) if n else np.nan,
                         "No (%)": pct((s.label == "no").mean()) if n else np.nan,
                         "Not recorded (%)": pct((s.label == "not_recorded").mean()) if n else np.nan})
    T["table9_question_yield"] = pd.DataFrame(rows)

    # ---- 10. 환자 질문 예산별 정확도
    b = budget[budget.budget.isin([0, 3, 5, 10, 15, 20, 30])]
    T["table10_budget"] = (b.assign(acc=100 * b.accuracy).pivot(index="model", columns="budget", values="acc")
                           .loc[models].rename(columns=lambda x: f"Acc@{x} Qs (%)").reset_index().rename(columns={"model": "Model"}))
    return T


# ---------------------------------------------------------------------------------------- 전체 정보(상한) 대비 표
CASE_GROUPS = [("Information-sensitive", False, True, "wrong at turn 0, correct with full info"),
               ("Robust", True, True, "correct at turn 0 and with full info"),
               ("Misled by full info", True, False, "correct at turn 0, wrong with full info"),
               ("Unsolved", False, False, "wrong at turn 0 and with full info")]
BUDGETS = [3, 5, 10, 15, 20, 30]


def summarize_ceiling(case: pd.DataFrame, turn: pd.DataFrame, budget: pd.DataFrame, models: list) -> dict:
    """models: 전체 정보 실행이 있는 모델. VoA 를 그 모델의 전체 정보 정확도(상한)와 비교한 표."""
    T = {}
    pct = lambda x: 100 * float(x)
    cc = case[case.model.isin(models)].copy()
    cc["full_correct"] = cc["full_correct"].astype(bool)
    cc["cov_bin"] = pd.cut(cc.cov_fact, COV_BINS, labels=COV_LABELS)
    tt = turn[turn.model.isin(models)].merge(cc[["model", "id", "init_correct", "full_correct"]], on=["model", "id"])

    # ---- 11. 상한 대비 요약
    rows = []
    for m in models:
        g = cc[cc.model == m]
        n = len(g)
        a0, a1, af = g.init_correct.mean(), g.final_correct.mean(), g.full_correct.mean()
        lo, hi = wilson(int(g.full_correct.sum()), n)
        c_lo, c_hi = boot_gap_closed(g.init_correct, g.final_correct, g.full_correct)
        only_voa, only_full = int((g.final_correct & ~g.full_correct).sum()), int((~g.final_correct & g.full_correct).sum())
        rows.append({
            "Model": m, "N": n, "Acc@0 (%)": pct(a0), "VoA final (%)": pct(a1), "Ever correct (%)": pct(g.ever_correct.mean()),
            "Full info (%)": pct(af), "Full info CI lo": pct(lo), "Full info CI hi": pct(hi),
            "Headroom (pp)": pct(af - a0), "VoA gain (pp)": pct(a1 - a0), "Gap closed (%)": pct((a1 - a0) / (af - a0)),
            "Gap closed CI lo": pct(c_lo), "Gap closed CI hi": pct(c_hi), "VoA / full info (%)": pct(a1 / af),
            "Remaining gap (pp)": pct(af - a1), "McNemar p": mcnemar_exact(only_voa, only_full),
            "P(gold) @0 (%)": pct(g.init_gold_prob.mean()), "P(gold) VoA (%)": pct(g.final_gold_prob.mean()),
            "P(gold) full info (%)": pct(g.full_gold_prob.mean()),
            "Same answer as full info @0 (%)": pct(g.agree_full_init.astype(float).mean()),
            "Same answer as full info, VoA (%)": pct(g.agree_full_final.astype(float).mean()),
            "TV to full info @0": g.tv_full_init.mean(), "TV to full info, VoA": g.tv_full_final.mean(),
            "Full info mean confidence (%)": pct(g.full_conf.mean()), "Full info ECE": ece(g.full_conf, g.full_correct),
            "Full info AUROC": auroc(g.full_conf, g.full_correct),
            "Full info conf ≥ 0.99 (%)": pct((g.full_conf >= 0.99).mean())})
    T["table11_full_info"] = pd.DataFrame(rows)

    # ---- 12. VoA 최종 × 전체 정보 (케이스 단위)
    rows = []
    for m in models:
        g = cc[cc.model == m]
        n = len(g)
        both, only_voa = int((g.final_correct & g.full_correct).sum()), int((g.final_correct & ~g.full_correct).sum())
        only_full, neither = int((~g.final_correct & g.full_correct).sum()), int((~g.final_correct & ~g.full_correct).sum())
        rows.append({"Model": m, "N": n, "Both correct (n)": both, "Both correct (%)": pct(both / n),
                     "VoA only (n)": only_voa, "VoA only (%)": pct(only_voa / n),
                     "Full info only (n)": only_full, "Full info only (%)": pct(only_full / n),
                     "Neither (n)": neither, "Neither (%)": pct(neither / n),
                     "VoA errors (n)": only_full + neither,
                     "Information-limited share of VoA errors (%)": pct(only_full / max(1, only_full + neither)),
                     "McNemar p": mcnemar_exact(only_voa, only_full)})
    T["table12_voa_vs_full_info"] = pd.DataFrame(rows)

    # ---- 13. 케이스 유형(질문 전 정오 × 전체 정보 정오)별 VoA 결과
    rows = []
    for m in models:
        g0 = cc[cc.model == m]
        for name, i_ok, f_ok, desc in CASE_GROUPS:
            g = g0[(g0.init_correct == i_ok) & (g0.full_correct == f_ok)]
            n = len(g)
            lo, hi = wilson(int(g.final_correct.sum()), n)
            rows.append({"Model": m, "Case group": name, "Definition": desc, "N": n, "Share (%)": pct(n / len(g0)),
                         "VoA correct (%)": pct(g.final_correct.mean()) if n else np.nan, "CI lo": pct(lo), "CI hi": pct(hi),
                         "Fact coverage (%)": pct(g.cov_fact.mean()) if n else np.nan,
                         "Patient Qs": g.n_patient_q.mean() if n else np.nan,
                         "Answer changed (%)": pct(g.answer_changed.mean()) if n else np.nan})
    T["table13_case_groups"] = pd.DataFrame(rows)

    # ---- 14. 정보가 있으면 풀리는 케이스(질문 전 오답 ∧ 전체 정보 정답)의 회복률: coverage 구간별
    rows = []
    sens = cc[~cc.init_correct & cc.full_correct]
    for m in models + ["Pooled"]:
        g0 = sens if m == "Pooled" else sens[sens.model == m]
        for b in COV_LABELS + ["all"]:
            g = g0 if b == "all" else g0[g0.cov_bin == b]
            n = len(g)
            lo, hi = wilson(int(g.final_correct.sum()), n)
            rows.append({"Model": m, "Fact coverage bin (%)": b, "N": n,
                         "Recovered by VoA (%)": pct(g.final_correct.mean()) if n else np.nan, "CI lo": pct(lo), "CI hi": pct(hi),
                         "Mean coverage (%)": pct(g.cov_fact.mean()) if n else np.nan,
                         "Mean patient Qs": g.n_patient_q.mean() if n else np.nan})
    T["table14_recovery_by_coverage"] = pd.DataFrame(rows)

    # ---- 15. 턴별 상한 대비 (전체 케이스 분모)
    rows = []
    for m in models:
        g = tt[tt.model == m]
        a0, af = g[g.turn == 0].correct.mean(), g[g.turn == 0].full_correct.mean()
        for t in range(0, MAX_TURN + 1):
            s = g[g.turn == t]
            c_lo, c_hi = boot_gap_closed(s.init_correct, s.correct, s.full_correct, seed=t)
            ag_lo, ag_hi = wilson(int(s.agree_full.astype(float).sum()), len(s))
            tv_lo, tv_hi = boot_mean_ci(s.tv_full, seed=t)
            rows.append({"Model": m, "Turn": t, "Accuracy (%)": pct(s.correct.mean()), "Full info (%)": pct(af),
                         "Gap closed (%)": pct((s.correct.mean() - a0) / (af - a0)), "Gap closed CI lo": pct(c_lo), "Gap closed CI hi": pct(c_hi),
                         "Same answer as full info (%)": pct(s.agree_full.astype(float).mean()), "Agree CI lo": pct(ag_lo), "Agree CI hi": pct(ag_hi),
                         "TV to full info": s.tv_full.mean(), "TV CI lo": tv_lo, "TV CI hi": tv_hi,
                         "Cum. fact coverage (%)": pct(s.cov_fact.mean()), "Cum. patient Qs": s.cum_q.mean()})
    T["table15_gap_closed_by_turn"] = pd.DataFrame(rows)

    # ---- 16. 환자 질문 예산별 상한 대비
    rows = []
    for m in models:
        g = cc[cc.model == m]
        a0, af = g.init_correct.mean(), g.full_correct.mean()
        b = budget[budget.model == m].set_index("budget").accuracy
        row = {"Model": m, "Full info (%)": pct(af)}
        for k in BUDGETS:
            row[f"Gap closed @{k} Qs (%)"] = pct((b.loc[k] - a0) / (af - a0))
        rows.append(row)
    T["table16_gap_closed_by_budget"] = pd.DataFrame(rows)

    # ---- 17. 종료 사유별 상한 대비
    rows = []
    for m in models:
        g0 = cc[cc.model == m]
        for s in STOPS:
            g = g0[g0.stop_reason == s]
            n = len(g)
            if not n:
                rows.append({"Model": m, "Stop reason": STOP_LABEL[s], "N": 0})
                continue
            a0, a1, af = g.init_correct.mean(), g.final_correct.mean(), g.full_correct.mean()
            rows.append({"Model": m, "Stop reason": STOP_LABEL[s], "N": n, "Acc@0 (%)": pct(a0), "VoA final (%)": pct(a1),
                         "Full info (%)": pct(af), "Remaining gap (pp)": pct(af - a1),
                         "Gap closed (%)": pct((a1 - a0) / (af - a0)) if (n >= 20 and af - a0 >= 0.10) else np.nan,   # 작은 칸은 비율이 불안정
                         "Fact coverage (%)": pct(g.cov_fact.mean()), "Patient Qs": g.n_patient_q.mean()})
    T["table17_stop_reason_full_info"] = pd.DataFrame(rows)
    return T


def paper_tables_ceiling(T: dict) -> dict:
    P = {}
    t = T["table11_full_info"].merge(T["table12_voa_vs_full_info"][["Model", "Information-limited share of VoA errors (%)"]], on="Model")
    P["paper8_full_info"] = pd.DataFrame({
        "Model": t["Model"], "Acc@0 (%)": t["Acc@0 (%)"], "VoA final (%)": t["VoA final (%)"],
        "Full info (%) [95% CI]": [f"{a:.1f} [{lo:.1f}, {hi:.1f}]" for a, lo, hi in zip(t["Full info (%)"], t["Full info CI lo"], t["Full info CI hi"])],
        "Gap closed (%) [95% CI]": [f"{a:.1f} [{lo:.1f}, {hi:.1f}]" for a, lo, hi in zip(t["Gap closed (%)"], t["Gap closed CI lo"], t["Gap closed CI hi"])],
        "VoA / full info (%)": t["VoA / full info (%)"],
        "Information-limited share of VoA errors (%)": t["Information-limited share of VoA errors (%)"],
        "Same answer as full info @0 (%)": t["Same answer as full info @0 (%)"],
        "Same answer as full info, VoA (%)": t["Same answer as full info, VoA (%)"]})
    r = T["table14_recovery_by_coverage"]
    rows = []
    for m in r["Model"].unique():
        g = r[r.Model == m].set_index("Fact coverage bin (%)")
        rows.append({"Model": m, **{(f"{b}%" if b != "all" else "All"): (f"{g.loc[b, 'Recovered by VoA (%)']:.0f} (n={int(g.loc[b, 'N'])})"
                                                                         if g.loc[b, "N"] else "–") for b in COV_LABELS + ["all"]}})
    P["paper9_recovery_by_coverage"] = pd.DataFrame(rows)
    P["paper10_case_groups"] = T["table13_case_groups"][["Model", "Case group", "N", "Share (%)", "VoA correct (%)", "Fact coverage (%)"]]
    return P


# ======================================================================================= 표 저장
TWO_DECIMALS = {"Turns", "Adopted QA", "Patient Qs", "Mean patient Qs", "Cum. patient Qs", "Cum. answered", "Repair : harm",
                "Gain per patient Q (pp)", "Gain per 10pp coverage (pp)", "LLM calls / case"}


def _fmt(v, col: str = "") -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return f"{int(v)}"
    if isinstance(v, (float, np.floating)):
        if col.endswith(" p"):
            return "<0.001" if v < 0.001 else f"{v:.3f}"
        if any(s in col for s in ("ECE", "Brier", "AUROC", "Spearman", "regret", "TV ")):
            return f"{v:.3f}"
        if col in TWO_DECIMALS:
            return f"{v:.2f}"
        return f"{v:.1f}"
    return str(v)


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for i in range(len(df)):                       # 열 단위로 꺼내야 정수 열이 실수로 바뀌지 않는다
        lines.append("| " + " | ".join(_fmt(df[c].iloc[i], c) for c in cols) + " |")
    return "\n".join(lines)


def to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    esc = lambda s: (str(s).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
                     .replace("#", r"\#").replace("→", r"$\rightarrow$").replace("Δ", r"$\Delta$").replace("≥", r"$\geq$")
                     .replace("−", "--").replace("–", "--").replace("<", r"$<$").replace(">", r"$>$").replace("|", r"$\mid$"))
    cols = list(df.columns)
    align = "".join("r" if pd.api.types.is_numeric_dtype(df[c]) else "l" for c in cols)
    wide = sum(len(c) for c in cols) > 75            # 넓은 표만 줄 폭에 맞춰 줄인다
    out = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           r"\resizebox{\linewidth}{!}{%" if wide else "%", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
           " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    prev = None
    for i in range(len(df)):
        cur = df["Model"].iloc[i] if "Model" in cols else None
        if prev is not None and cur != prev and df["Model"].duplicated().any():
            out.append(r"\addlinespace")
        prev = cur
        out.append(" & ".join(esc(_fmt(df[c].iloc[i], c)) for c in cols) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}}" if wide else r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def paper_tables(T: dict, models: list) -> dict:
    """논문에 바로 넣을 수 있게 열을 줄인 표."""
    P = {}
    t1 = T["table1_main"]
    P["paper1_main"] = pd.DataFrame({
        "Model": t1["Model"], "Acc@0 (%)": t1["Acc@0 (%)"],
        "Final acc (%) [95% CI]": [f"{a:.1f} [{lo:.1f}, {hi:.1f}]" for a, lo, hi in zip(t1["Final acc (%)"], t1["95% CI lo"], t1["95% CI hi"])],
        "Gain (pp)": t1["Gain (pp)"], "McNemar p": t1["McNemar p"],
        **({"Full info (%)": t1["Full info (%)"], "Gap closed (%)": t1["Gap closed (%)"]} if "Full info (%)" in t1 else {}),
        "Ever correct (%)": t1["Ever correct (%)"], "Turns": t1["Turns"], "Patient Qs": t1["Patient Qs"], "Answered (%)": t1["Answered (%)"],
        "Fact coverage (%)": t1["Fact coverage (%)"]})
    t2, rows = T["table2_turnwise"], []
    for m in models:
        for label, col in (("Accuracy (%)", "Accuracy (%)"), ("Mean confidence (%)", "Mean confidence (%)"),
                           ("Fact coverage (%)", "Cum. fact coverage (%)")):
            g = t2[t2.Model == m].set_index("Turn")[col]
            rows.append({"Model": m, "Metric": label, **{f"t={t}": float(g.loc[t]) for t in (0, 1, 2, 3, 5, 10)}})
    P["paper2_turnwise"] = pd.DataFrame(rows)
    t3 = T["table3_transition"]
    P["paper3_answer_revision"] = pd.DataFrame({
        "Model": t3["Model"], "Answer changed (%)": t3["Answer changed (%)"],
        "Wrong → correct (%)": t3["Wrong → correct (%)"], "Correct → wrong (%)": t3["Correct → wrong (%)"],
        "Wrong → other wrong (%)": t3["Wrong → other wrong (%)"],
        "Changed → correct (% of changed)": t3["Changed → correct (% of changed)"],
        "Repair rate (% of initially wrong)": t3["Repair rate (% of initially wrong)"],
        "Harm rate (% of initially correct)": t3["Harm rate (% of initially correct)"]})
    P["paper4_coverage_bins"] = T["table4_coverage_bins"][["Model", "Fact coverage bin (%)", "N", "Acc@0 (%)", "Final acc (%)", "Gain (pp)"]]
    P["paper5_calibration"] = T["table6_calibration"][["Model", "State", "Accuracy (%)", "Mean confidence (%)", "Gap (pp)", "ECE", "Brier",
                                                       "AUROC (conf → correct)", "Conf ≥ 0.99 (%)", "Acc when conf ≥ 0.99 (%)"]]
    P["paper6_stop_reason"] = T["table5_stop_reason"][["Model", "Stop reason", "N", "Share (%)", "Final acc (%)", "Patient Qs"]]
    P["paper7_adopted_qa"] = T["table7_adopted_qa"][["Model", "Adopted QA", "Tie at max, ≥2 candidates (%)", "Mean Δ P(gold) (pp)",
                                                     "P(gold) up (%)", "P(gold) flat (%)", "P(gold) down (%)", "Spearman(score, ΔP(gold))"]]
    return P


PAPER_CAPTIONS = {
    "paper1_main": "Results by model on 198 MedQA diagnosis cases. Acc@0: accuracy from the initial information only. Ever correct: share of cases whose predicted answer was correct at any point of the dialogue. Fact coverage: share of hidden atomic facts elicited (lexical match).",
    "paper2_turnwise": "Accuracy, mean confidence and cumulative fact coverage after each dialogue turn (cases that stopped keep their last state).",
    "paper3_answer_revision": "How the answer changed between the initial information and the end of the dialogue.",
    "paper4_coverage_bins": "Accuracy before and after the dialogue by the share of hidden patient facts elicited.",
    "paper5_calibration": "Calibration of the reader's confidence (maximum option probability).",
    "paper6_stop_reason": "How dialogues ended and the accuracy of each group.",
    "paper7_adopted_qa": "Effect of each adopted question-answer pair on the probability of the gold answer.",
    "paper8_full_info": "VoA against the full-information accuracy of the same reader. Gap closed: share of the difference between Acc@0 and the full-information accuracy recovered by the dialogue. Information-limited errors: VoA errors on cases the reader answers correctly with full information.",
    "paper9_recovery_by_coverage": "Cases that are wrong at turn 0 but correct with full information: share answered correctly after the VoA dialogue, by the share of hidden facts elicited.",
    "paper10_case_groups": "VoA accuracy by case group, defined by correctness at turn 0 and with full information.",
}

TABLE_CAPTIONS = {
    "table1_main": "Main results by model on the 198 MedQA diagnosis cases. Acc@0 is the reader's accuracy from the initial information only.",
    "table2_turnwise": "Turn-wise accuracy, confidence and answer changes. A case that has stopped keeps its last state.",
    "table3_transition": "Initial answer versus final answer.",
    "table4_coverage_bins": "Accuracy by the share of hidden patient facts elicited in the dialogue.",
    "table5_stop_reason": "Stop reasons and accuracy.",
    "table6_calibration": "Calibration of the reader's confidence before and after the dialogue.",
    "table7_adopted_qa": "Effect of each adopted question-answer pair.",
    "table8_pairwise": "Pairwise comparison of final correctness on the same cases (exact McNemar test).",
    "table8b_n_models_correct": "Number of models that answer each case correctly.",
    "table9_question_yield": "Patient questions per turn and the share that the patient record could answer.",
    "table10_budget": "Accuracy when the dialogue is cut at a patient-question budget.",
    "table11_full_info": "VoA against the full-information run of the same reader (all context sentences, no questions).",
    "table12_voa_vs_full_info": "Case-level agreement between VoA and the full-information run.",
    "table13_case_groups": "VoA results by case group (correctness at turn 0 and with full information).",
    "table14_recovery_by_coverage": "Recovery of information-sensitive cases by fact coverage.",
    "table15_gap_closed_by_turn": "Share of the gap to full information closed after each turn, agreement with the full-information answer, and total variation distance to the full-information distribution.",
    "table16_gap_closed_by_budget": "Share of the gap to full information closed at a patient-question budget.",
    "table17_stop_reason_full_info": "VoA and full-information accuracy by stop reason.",
}


# ======================================================================================= figure
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]      # 범주형 1~4번 (순서 고정, validate_palette 통과)
MODEL_MARKERS = ["o", "s", "^", "D"]
C_GAIN, C_LOSS, C_NEUTRAL = "#257de0", "#ec4647", "#b5b5b5"       # 정답 쪽 / 오답 쪽 / 중립
OUTCOME_COLOR = {"kept_correct": "#b6d5f8", "repaired": "#257de0", "harmed": "#ec4647",
                 "wrong_other": "#9c9c9c", "wrong_same": "#dedede"}
OUTCOME_INK = {"kept_correct": INK, "repaired": "#ffffff", "harmed": "#ffffff", "wrong_other": "#ffffff", "wrong_same": INK}
STOP_COLOR = {"doctor_sufficient": "#4a4a4a", "no_question": "#9c9c9c", "max_turn": "#dedede"}   # 모델 색과 겹치지 않는 무채색
STOP_INK = {"doctor_sufficient": "#ffffff", "no_question": "#ffffff", "max_turn": INK}
W2, W1 = 7.0, 3.4                                                 # 두 단 / 한 단 폭 (inch)


def setup_style():
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "legend.frameon": False, "legend.handlelength": 2.0, "legend.columnspacing": 1.4,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.major.size": 2.5, "ytick.major.size": 0, "xtick.major.width": 0.8,
        "lines.linewidth": 1.5, "lines.markersize": 4.6, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
        "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "savefig.facecolor": "#ffffff",
    })


def ptitle(ax, tag: str, text: str):
    """패널 제목: 굵은 (a) + 설명."""
    ax.annotate(f"({tag})", xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points",
                fontsize=8.5, fontweight="bold", color=INK, ha="left", va="bottom")
    ax.annotate(text, xy=(0, 1), xycoords="axes fraction", xytext=(15, 5), textcoords="offset points",
                fontsize=8.5, color=INK, ha="left", va="bottom")


def end_labels(ax, x, ys: dict, min_gap: float, dx: float = 0.25, fontsize: float = 7.5):
    """선 끝 직접 레이블. 겹치면 위아래로 벌리고 가는 연결선을 긋는다."""
    items = sorted(ys.items(), key=lambda kv: kv[1])
    pos = [v for _, v in items]
    for _ in range(50):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < min_gap:
                mid = (pos[i] + pos[i - 1]) / 2
                pos[i - 1], pos[i] = mid - min_gap / 2, mid + min_gap / 2
                moved = True
        if not moved:
            break
    for (name, y), p in zip(items, pos):
        if abs(p - y) > 1e-9:
            ax.plot([x + dx * 0.25, x + dx * 0.9], [y, p], color=AXIS, lw=0.6, clip_on=False, zorder=1)
        ax.text(x + dx, p, name, fontsize=fontsize, color=INK, ha="left", va="center", clip_on=False)


def place_path_labels(fig, ax, paths: dict, fontsize: float = 7.5, extra=()):
    """경로 끝점 옆에 이름을 쓴다. 후보 위치 중 다른 경로·레이블과 겹치지 않는 첫 위치를 고른다 (화면 좌표로 대략 계산).
    extra: 레이블이 피해야 하는 다른 선(점 배열)들."""
    fig.canvas.draw()
    px = fontsize * fig.dpi / 72
    dense = []
    for pts in list(paths.values()) + list(extra):
        d = ax.transData.transform(pts)
        for (x0, y0), (x1, y1) in zip(d[:-1], d[1:]):
            n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 2))
            dense.append(np.column_stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)]))
    dense = np.vstack(dense)
    boxes = []
    for name, pts in sorted(paths.items(), key=lambda kv: -kv[1][-1, 0]):
        ex, ey = ax.transData.transform(pts[-1])
        w, h = 0.56 * px * len(name), 1.15 * px
        cands = [(0.8 * px, -h / 2), (0.6 * px, 0.7 * px), (0.6 * px, -h - 0.7 * px), (-w / 2, 0.9 * px), (-w / 2, -h - 0.9 * px),
                 (-w - 0.8 * px, 0.7 * px), (-w - 0.8 * px, -h - 0.7 * px)]
        best, best_hits = cands[0], None
        for dx, dy in cands:
            x0, y0 = ex + dx, ey + dy
            hits = int(((dense[:, 0] > x0 - 2) & (dense[:, 0] < x0 + w + 2) & (dense[:, 1] > y0 - 2) & (dense[:, 1] < y0 + h + 2)).sum())
            hits += 1000 * sum(not (x0 + w < bx0 or bx0 + bw < x0 or y0 + h < by0 or by0 + bh < y0) for bx0, by0, bw, bh in boxes)
            if best_hits is None or hits < best_hits:
                best, best_hits = (dx, dy), hits
            if hits == 0:
                break
        dx, dy = best
        boxes.append((ex + dx, ey + dy, w, h))
        ax.annotate(name, pts[-1], xytext=(dx * 72 / fig.dpi, (dy + h / 2) * 72 / fig.dpi), textcoords="offset points",
                    fontsize=fontsize, color=INK, ha="left", va="center")


def save(fig, out: Path, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(out / "figures" / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    import matplotlib.pyplot as plt
    plt.close(fig)


def model_legend(fig, models, style, y=1.0, ncol=None):
    from matplotlib.lines import Line2D
    h = [Line2D([0], [0], color=style[m]["color"], marker=style[m]["marker"], markeredgecolor="#ffffff",
                markeredgewidth=0.7, lw=1.5, label=m) for m in models]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol or len(models))


def line(ax, x, y, st, lo=None, hi=None, **kw):
    if lo is not None:
        ax.fill_between(x, lo, hi, color=st["color"], alpha=0.10, lw=0, zorder=1)
    ax.plot(x, y, color=st["color"], marker=st["marker"], markeredgecolor="#ffffff", markeredgewidth=0.7, zorder=3, **kw)


def make_figures(case, turn, adopt, q, budget, T, models, out: Path, full_models=()):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    setup_style()
    style = {m: dict(color=MODEL_COLORS[i], marker=MODEL_MARKERS[i]) for i, m in enumerate(models)}
    tw = T["table2_turnwise"]
    turns = np.arange(0, MAX_TURN + 1)
    fd = out / "figdata"
    pctfmt = plt.FuncFormatter(lambda v, _: f"{v:.0f}")

    # -------------------------------------------------------------- Fig 1. 턴별 정확도·확신도, 질문 예산별 정확도
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.35), gridspec_kw=dict(wspace=0.42, width_ratios=[1, 1, 1]))
    ax = axes[0]
    for m in models:
        g = tw[tw.Model == m]
        line(ax, g.Turn, g["Accuracy (%)"], style[m], g["Acc CI lo"], g["Acc CI hi"])
    ax.set(xlabel="Dialogue turn", ylabel="Accuracy (%)", xlim=(-0.3, 10.3), ylim=(35, 95), xticks=range(0, 11, 2))
    ptitle(ax, "a", "Accuracy by turn")
    ax = axes[1]
    for m in models:
        g = tw[tw.Model == m]
        line(ax, g.Turn, g["Mean confidence (%)"], style[m], g["Conf CI lo"], g["Conf CI hi"])
    ax.set(xlabel="Dialogue turn", ylabel="Mean confidence (%)", xlim=(-0.3, 10.3), ylim=(80, 100), xticks=range(0, 11, 2),
           yticks=range(80, 101, 5))
    ptitle(ax, "b", "Confidence by turn")
    ax = axes[2]
    for m in models:
        g = budget[budget.model == m]
        ax.fill_between(g.budget, 100 * g.ci_lo, 100 * g.ci_hi, color=style[m]["color"], alpha=0.10, lw=0, zorder=1)
        ax.plot(g.budget, 100 * g.accuracy, color=style[m]["color"], marker=style[m]["marker"], markevery=5,
                markeredgecolor="#ffffff", markeredgewidth=0.7, zorder=3)
    ax.set(xlabel="Questions asked to the patient", ylabel="Accuracy (%)", xlim=(-0.8, 30.8), ylim=(35, 95),
           xticks=range(0, 31, 5))
    ptitle(ax, "c", "Accuracy by question budget")
    end_labels(ax, 30, {m: 100 * float(budget[(budget.model == m) & (budget.budget == 30)].accuracy.iloc[0]) for m in models},
               min_gap=4.2, dx=1.6)
    model_legend(fig, models, style, y=1.02)
    save(fig, out, "fig1_turn_trajectory")
    tw[["Model", "Turn", "Accuracy (%)", "Acc CI lo", "Acc CI hi", "Mean confidence (%)", "Conf CI lo", "Conf CI hi"]].to_csv(
        fd / "fig1ab_turn_trajectory.csv", index=False)
    budget.to_csv(fd / "fig1c_budget_curve.csv", index=False)

    # -------------------------------------------------------------- Fig 2. 모델별: 정확도 vs 확신도, 턴별 변화량
    fig, axes = plt.subplots(2, len(models), figsize=(W2, 3.9), sharex="col", sharey="row",
                             gridspec_kw=dict(wspace=0.12, hspace=0.28, height_ratios=[1.15, 1]))
    dmin = min(tw["Δ accuracy (pp)"].min(), tw["Δ confidence (pp)"].min())
    dmax = max(tw["Δ accuracy (pp)"].max(), tw["Δ confidence (pp)"].max())
    for j, m in enumerate(models):
        g = tw[tw.Model == m]
        c = style[m]["color"]
        ax = axes[0, j]
        ax.fill_between(g.Turn, g["Accuracy (%)"], g["Mean confidence (%)"], color="#efefef", lw=0, zorder=1)
        ax.plot(g.Turn, g["Mean confidence (%)"], color=INK2, marker="s", markerfacecolor="#ffffff", markeredgecolor=INK2,
                markeredgewidth=0.9, markersize=3.8, lw=1.2, zorder=3)
        ax.plot(g.Turn, g["Accuracy (%)"], color=c, marker="o", markeredgecolor="#ffffff", markeredgewidth=0.7, zorder=4)
        a0, a1 = g["Accuracy (%)"].iloc[0], g["Accuracy (%)"].iloc[-1]
        c0, c1 = g["Mean confidence (%)"].iloc[0], g["Mean confidence (%)"].iloc[-1]
        ax.annotate(f"{a0:.1f}", (0, a0), xytext=(2, -9), textcoords="offset points", fontsize=7, color=INK, ha="left")
        ax.annotate(f"{a1:.1f}", (10, a1), xytext=(-1, -9), textcoords="offset points", fontsize=7, color=INK, ha="right")
        ax.text(6.5, (g["Accuracy (%)"].iloc[6] + g["Mean confidence (%)"].iloc[6]) / 2 - 0.5, f"{c1 - a1:.0f} pp",
                fontsize=7, color=INK2, ha="center", va="center")
        ax.set(ylim=(35, 100), xlim=(-0.5, 10.5))
        ax.set_title(m, fontsize=8.5, color=INK, pad=5)
        ax = axes[1, j]
        w = 0.36
        x = g.Turn.to_numpy()[1:]
        ax.bar(x - w / 2, g["Δ accuracy (pp)"].to_numpy()[1:], width=w, color=c, edgecolor="#ffffff", linewidth=0.5, zorder=3)
        ax.bar(x + w / 2, g["Δ confidence (pp)"].to_numpy()[1:], width=w, color="#9c9c9c", edgecolor="#ffffff", linewidth=0.5, zorder=3)
        ax.axhline(0, color=AXIS, lw=0.8, zorder=2)
        ax.set(xlim=(-0.5, 10.5), ylim=(math.floor(dmin) - 0.5, math.ceil(dmax) + 0.5), xticks=range(0, 11, 2), xlabel="Dialogue turn")
    axes[0, 0].set_ylabel("Accuracy / confidence (%)")
    axes[1, 0].set_ylabel("Change from previous turn (pp)")
    h = [Line2D([0], [0], color=INK, marker="o", markeredgecolor="#ffffff", markeredgewidth=0.7, lw=1.5, label="Accuracy (model color)"),
         Patch(facecolor=INK, label="Δ accuracy (model color)"),
         Line2D([0], [0], color=INK2, marker="s", markerfacecolor="#ffffff", markeredgecolor=INK2, markersize=3.8, lw=1.2, label="Mean confidence"),
         Patch(facecolor="#9c9c9c", label="Δ mean confidence"),
         Patch(facecolor="#e4e4e4", label="Gap at turn 10 (pp)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.94), ncol=3, columnspacing=2.0)
    save(fig, out, "fig2_per_model_accuracy_confidence")
    tw[["Model", "Turn", "Accuracy (%)", "Mean confidence (%)", "Overconfidence gap (pp)", "Δ accuracy (pp)", "Δ confidence (pp)",
        "Mean P(gold) (%)", "Δ P(gold) (pp)"]].to_csv(fd / "fig2_per_model_accuracy_confidence.csv", index=False)

    # -------------------------------------------------------------- Fig 3. 턴별 답 변경 (정답 쪽 / 오답 쪽)
    fig, axes = plt.subplots(1, len(models), figsize=(W2, 2.2), sharey=True, gridspec_kw=dict(wspace=0.12))
    ymax = max(tw["Wrong→correct (%)"].max(), tw["Correct→wrong (%)"].max())
    for j, m in enumerate(models):
        g = tw[(tw.Model == m) & (tw.Turn >= 1)]
        ax = axes[j]
        ax.bar(g.Turn, g["Wrong→correct (%)"], width=0.62, color=C_GAIN, edgecolor="#ffffff", linewidth=0.5, zorder=3)
        ax.bar(g.Turn, -g["Correct→wrong (%)"], width=0.62, color=C_LOSS, edgecolor="#ffffff", linewidth=0.5, zorder=3)
        ax.plot(g.Turn, g["Wrong→correct (%)"] - g["Correct→wrong (%)"], color=INK, marker="o", markersize=3.2,
                markeredgecolor="#ffffff", markeredgewidth=0.6, lw=1.0, zorder=4)
        ax.axhline(0, color=AXIS, lw=0.8, zorder=2)
        tot_g, tot_l = g["Wrong→correct (%)"].sum(), g["Correct→wrong (%)"].sum()
        ax.text(10.4, ymax + 0.9, f"all turns: +{tot_g:.1f} / −{tot_l:.1f}", fontsize=7, color=INK2, ha="right", va="top",
                bbox=dict(facecolor="#ffffff", edgecolor="none", pad=1.2), zorder=5)
        ax.set(xlim=(0.3, 10.7), ylim=(-ymax - 1.2, ymax + 1.2), xticks=range(1, 11, 1), xlabel="Dialogue turn")
        ax.set_title(m, fontsize=8.5, color=INK, pad=5)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
    axes[0].set_ylabel("Cases whose answer changed (%)")
    h = [Patch(facecolor=C_GAIN, label="Wrong → correct"), Patch(facecolor=C_LOSS, label="Correct → wrong"),
         Line2D([0], [0], color=INK, marker="o", markersize=3.2, markeredgecolor="#ffffff", lw=1.0, label="Net (= Δ accuracy)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3)
    save(fig, out, "fig3_answer_changes_by_turn")
    tw[tw.Turn >= 1][["Model", "Turn", "Active (%)", "Adopted (%)", "Wrong→correct (%)", "Correct→wrong (%)", "Wrong→wrong (%)",
                      "Δ accuracy (pp)"]].to_csv(fd / "fig3_answer_changes_by_turn.csv", index=False)

    # -------------------------------------------------------------- Fig 4. 초기 답 → 최종 답, 채택 QA 의 효과
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.05), gridspec_kw=dict(wspace=0.08, width_ratios=[1.45, 1]))
    t3 = T["table3_transition"]
    ax = axes[0]
    ypos = np.arange(len(models))[::-1]
    for y, m in zip(ypos, models):
        r = t3[t3.Model == m].iloc[0]
        left = 0.0
        for o in OUTCOMES:
            v = r[f"{OUTCOME_LABEL[o]} (%)"]
            ax.barh(y, v, left=left, height=0.58, color=OUTCOME_COLOR[o], edgecolor="#ffffff", linewidth=1.0, zorder=3)
            if v >= 5.5:
                ax.text(left + v / 2, y, f"{v:.0f}", fontsize=7.5, color=OUTCOME_INK[o], ha="center", va="center", zorder=4)
            left += v
    ax.set(yticks=ypos, xlim=(0, 100), xlabel="Cases (%)", ylim=(-0.55, len(models) - 0.45))
    ax.set_yticklabels(models, color=INK, fontsize=8)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ptitle(ax, "a", "Initial answer → final answer")
    ax.legend(handles=[Patch(facecolor=OUTCOME_COLOR[o], label=OUTCOME_LABEL[o]) for o in OUTCOMES], loc="upper center",
              bbox_to_anchor=(0.5, -0.24), ncol=3, handlelength=1.1, columnspacing=1.0)
    t7 = T["table7_adopted_qa"]
    ax = axes[1]
    parts = [("P(gold) down (%)", C_LOSS, "#ffffff", "P(gold) down"), ("P(gold) flat (%)", "#dedede", INK, "Unchanged (±1 pp)"),
             ("P(gold) up (%)", C_GAIN, "#ffffff", "P(gold) up")]
    for y, m in zip(ypos, models):
        r = t7[t7.Model == m].iloc[0]
        left = 0.0
        for col, colr, ink, _ in parts:
            v = r[col]
            ax.barh(y, v, left=left, height=0.58, color=colr, edgecolor="#ffffff", linewidth=1.0, zorder=3)
            if v >= 7:
                ax.text(left + v / 2, y, f"{v:.0f}", fontsize=7.5, color=ink, ha="center", va="center", zorder=4)
            left += v
        ax.text(101.5, y, f"n={int(r['Adopted QA'])}", fontsize=7, color=INK2, ha="left", va="center", clip_on=False)
    ax.set(yticks=ypos, yticklabels=[], xlim=(0, 100), xlabel="Adopted question–answer pairs (%)", ylim=(-0.55, len(models) - 0.45))
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ptitle(ax, "b", "Effect of one adopted answer")
    ax.legend(handles=[Patch(facecolor=c, label=l) for _, c, _, l in parts], loc="upper center", bbox_to_anchor=(0.5, -0.24),
              ncol=2, handlelength=1.1, columnspacing=1.0)
    save(fig, out, "fig4_answer_revision")
    t3.to_csv(fd / "fig4a_initial_to_final.csv", index=False)
    t7[["Model", "Adopted QA", "P(gold) down (%)", "P(gold) flat (%)", "P(gold) up (%)"]].to_csv(fd / "fig4b_adopted_effect.csv", index=False)

    # -------------------------------------------------------------- Fig 5. 정보 획득: coverage, 답변 비율
    fig = plt.figure(figsize=(W2, 2.35))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 0.42, 1, 0.72, 0.9], wspace=0)
    axes = [fig.add_subplot(gs[0, i]) for i in (0, 2, 4)]
    cov_rows, yield_rows = [], []
    ax = axes[0]
    for m in models:
        g = turn[turn.model == m]
        mean = g.groupby("turn").cov_fact.mean() * 100
        ci = np.array([boot_mean_ci(g[g.turn == t].cov_fact, seed=t) for t in turns]) * 100
        line(ax, turns, mean.to_numpy(), style[m], ci[:, 0], ci[:, 1])
        for t in turns:
            cov_rows.append(dict(model=m, turn=t, fact_coverage_pct=mean.loc[t], ci_lo=ci[t, 0], ci_hi=ci[t, 1],
                                 soft_coverage_pct=100 * g[g.turn == t].cov_soft.mean(),
                                 used_fact_coverage_pct=100 * g[g.turn == t].cov_used_fact.mean()))
    ax.set(xlabel="Dialogue turn", ylabel="Hidden patient facts elicited (%)", xlim=(-0.3, 10.3), ylim=(0, 55), xticks=range(0, 11, 2))
    ptitle(ax, "a", "Fact coverage by turn")
    ax = axes[1]
    for m in models:
        g = turn[(turn.model == m) & (turn.turn >= 1)]
        ys, los, his, ok = [], [], [], []
        for t in turns[1:]:
            s = g[(g.turn == t) & g.active]
            ys.append(100 * s.new_answered.sum() / max(1, s.new_q.sum()))
            lo, hi = boot_ratio_ci(s.new_answered, s.new_q, seed=t)
            los.append(100 * lo); his.append(100 * hi); ok.append(len(s) >= MIN_ACTIVE)
            yield_rows.append(dict(model=m, turn=t, answered_pct=ys[-1], ci_lo=los[-1], ci_hi=his[-1],
                                   questions=int(s.new_q.sum()), active_cases=len(s), plotted=len(s) >= MIN_ACTIVE))
        ok = np.array(ok)
        line(ax, turns[1:][ok], np.array(ys)[ok], style[m], np.array(los)[ok], np.array(his)[ok])
    ax.set(xlabel="Dialogue turn", ylabel="Answered from the record (%)", xlim=(0.7, 10.3), ylim=(0, 75), xticks=range(1, 11, 1))
    ptitle(ax, "b", "Answerable questions")
    ax = axes[2]
    data_ = [100 * case[case.model == m].cov_fact.to_numpy() for m in models]
    pos = np.arange(len(models))[::-1]
    kw = dict(positions=pos, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color="#ffffff", lw=1.4),
              whiskerprops=dict(color=INK2, lw=0.8), capprops=dict(color=INK2, lw=0.8), boxprops=dict(lw=0))
    try:
        bp = ax.boxplot(data_, orientation="horizontal", **kw)
    except TypeError:                                  # matplotlib < 3.10
        bp = ax.boxplot(data_, vert=False, **kw)
    rng = np.random.default_rng(0)
    for i, (m, d) in enumerate(zip(models, data_)):
        bp["boxes"][i].set_facecolor(style[m]["color"])
        ax.scatter(d, pos[i] + rng.uniform(-0.38, -0.29, len(d)), s=2.2, color=style[m]["color"], alpha=0.35, lw=0, zorder=2)
        ax.scatter([d.mean()], [pos[i]], marker="D", s=15, color="#ffffff", edgecolor=INK, lw=0.8, zorder=5)
        ax.text(103, pos[i], f"{d.mean():.0f}", fontsize=7.5, color=INK, va="center", ha="left", clip_on=False)
    ax.text(103, len(models) - 0.42, "mean", fontsize=7, color=INK2, va="bottom", ha="left", clip_on=False)
    ax.set(yticks=pos, xlim=(-2, 100), xlabel="Hidden patient facts elicited (%)", ylim=(-0.62, len(models) - 0.4))
    ax.set_yticklabels(models, color=INK)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ptitle(ax, "c", "Coverage at the end")
    model_legend(fig, models, style, y=1.02)
    save(fig, out, "fig5_information_acquisition")
    pd.DataFrame(cov_rows).to_csv(fd / "fig5a_coverage_by_turn.csv", index=False)
    pd.DataFrame(yield_rows).to_csv(fd / "fig5b_answerable_by_turn.csv", index=False)
    case[["model", "id", "cov_fact", "cov_soft", "n_patient_q", "n_answered"]].to_csv(fd / "fig5c_final_coverage.csv", index=False)

    # -------------------------------------------------------------- Fig 6. coverage 대비 정확도 (턴 경로)
    fig, ax = plt.subplots(figsize=(W1, 2.7))
    ax.set(xlabel="Hidden patient facts elicited (%, mean up to each turn)", ylabel="Accuracy (%)", xlim=(-2, 56), ylim=(40, 90))
    ax.grid(axis="x", visible=True)
    paths = {}
    for m in models:
        g = tw[tw.Model == m]
        x, y = g["Cum. fact coverage (%)"].to_numpy(), g["Accuracy (%)"].to_numpy()
        ax.plot(x, y, color=style[m]["color"], lw=1.5, zorder=3)
        ax.scatter(x[1:-1], y[1:-1], s=9, color=style[m]["color"], edgecolor="#ffffff", lw=0.5, zorder=4)
        ax.scatter(x[[0, -1]], y[[0, -1]], s=26, marker=style[m]["marker"], color=style[m]["color"], edgecolor="#ffffff", lw=0.8, zorder=5)
        paths[m] = np.column_stack([x, y])
    extra, ceil_rows = [], []
    if full_models:                                    # 전체 정보를 줬을 때의 정확도 = coverage 100% 지점
        t11_ = T["table11_full_info"].set_index("Model")
        ax.set_xlim(-3, 106)
        for m in models:
            if m not in full_models:
                continue
            af = float(t11_.loc[m, "Full info (%)"])
            seg = np.array([paths[m][-1], [100.0, af]])
            ax.plot(seg[:, 0], seg[:, 1], color=style[m]["color"], lw=0.9, ls=(0, (1.5, 2.5)), alpha=0.8, zorder=2)
            ax.scatter([100], [af], s=30, marker=style[m]["marker"], facecolor="#ffffff", edgecolor=style[m]["color"], lw=1.3, zorder=5)
            extra.append(seg)
            ceil_rows.append(dict(Model=m, coverage_pct=100.0, accuracy_pct=af))
        top = max(r["accuracy_pct"] for r in ceil_rows)
        ax.annotate("full information", (100, top), xytext=(0, 9), textcoords="offset points", fontsize=7, color=INK2, ha="right")
        end_labels(ax, 100, {r["Model"]: r["accuracy_pct"] for r in ceil_rows}, min_gap=3.4, dx=5)   # 이름은 상한 표식 옆에
    place_path_labels(fig, ax, {m: p for m, p in paths.items() if m not in full_models}, extra=extra + [paths[m] for m in full_models])
    first = min(paths, key=lambda m: paths[m][0, 1])
    ax.annotate("turn 0", paths[first][0], xytext=(5, -9), textcoords="offset points", fontsize=7, color=INK2)
    save(fig, out, "fig6_accuracy_vs_coverage_path")
    tw[["Model", "Turn", "Cum. fact coverage (%)", "Accuracy (%)", "Cum. patient Qs"]].to_csv(fd / "fig6_accuracy_vs_coverage_path.csv", index=False)
    if ceil_rows:
        pd.DataFrame(ceil_rows).to_csv(fd / "fig6_full_info_points.csv", index=False)

    # -------------------------------------------------------------- Fig 7. coverage 구간별 초기 → 최종 정확도
    t4 = T["table4_coverage_bins"]
    fig, axes = plt.subplots(1, len(models), figsize=(W2, 2.3), sharey=True, gridspec_kw=dict(wspace=0.12))
    for j, m in enumerate(models):
        ax = axes[j]
        g = t4[t4.Model == m].reset_index(drop=True)
        for i, r in g.iterrows():
            if not r["N"]:
                continue
            faint = r["N"] < MIN_N
            c = style[m]["color"]
            a = 0.35 if faint else 1.0
            ax.plot([i, i], [r["Acc@0 (%)"], r["Final acc (%)"]], color=c, lw=2.2, alpha=0.45 * a, zorder=2, solid_capstyle="butt")
            ax.scatter([i], [r["Acc@0 (%)"]], s=24, facecolor="#ffffff", edgecolor=INK2, lw=1.0, alpha=a, zorder=3)
            ax.scatter([i], [r["Final acc (%)"]], s=28, color=c, edgecolor="#ffffff", lw=0.8, alpha=a, zorder=4)
            up = r["Final acc (%)"] >= r["Acc@0 (%)"]
            ax.annotate(f"{r['Gain (pp)']:+.0f}".replace("-", "−"), (i, r["Final acc (%)"]), xytext=(0, 5 if up else -5),
                        textcoords="offset points", fontsize=7, color=INK if not faint else INK2, ha="center", va="bottom" if up else "top")
            ax.text(i, 23.5, f"n={int(r['N'])}", fontsize=6.8, color=INK2, ha="center", va="bottom")
        ax.set(xticks=range(len(COV_LABELS)), xlim=(-0.6, len(COV_LABELS) - 0.4), ylim=(22, 102), yticks=range(30, 101, 10))
        ax.set_xticklabels(COV_LABELS, fontsize=7)
        ax.set_title(m, fontsize=8.5, color=INK, pad=5)
    axes[0].set_ylabel("Accuracy (%)")
    fig.supxlabel("Hidden patient facts elicited in the dialogue (%)", fontsize=8, color=INK2, y=-0.04)
    h = [Line2D([0], [0], marker="o", color="none", markerfacecolor="#ffffff", markeredgecolor=INK2, markersize=5, label="Before questions (turn 0)"),
         Line2D([0], [0], marker="o", color="none", markerfacecolor=INK, markeredgecolor="#ffffff", markersize=5.5, label="After the dialogue (model color)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2)
    save(fig, out, "fig7_accuracy_by_coverage_bin")
    t4.to_csv(fd / "fig7_accuracy_by_coverage_bin.csv", index=False)

    # -------------------------------------------------------------- Fig 8. 모델별 신뢰도 곡선 (질문 전 / 대화 후)
    edges = [0.25, 0.5, 0.7, 0.9, 0.99, 1.0000001]
    rel_rows = []
    fig, axes = plt.subplots(1, len(models), figsize=(W2, 2.25), sharey=True, gridspec_kw=dict(wspace=0.12))
    for j, m in enumerate(models):
        ax = axes[j]
        g = case[case.model == m]
        ax.plot([25, 100], [25, 100], color=AXIS, lw=0.8, zorder=1)
        for cc, oc, tag, before in (("init_conf", "init_correct", "Before questions (turn 0)", True),
                                    ("final_conf", "final_correct", "After the dialogue", False)):
            xs, ys, ns = [], [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                s = g[(g[cc] >= lo) & (g[cc] < hi)]
                rel_rows.append(dict(model=m, state=tag, conf_lo=lo, conf_hi=min(hi, 1.0), n=len(s),
                                     mean_conf_pct=100 * s[cc].mean() if len(s) else np.nan,
                                     accuracy_pct=100 * s[oc].mean() if len(s) else np.nan, plotted=len(s) >= MIN_N))
                if len(s) >= MIN_N:
                    xs.append(100 * s[cc].mean()); ys.append(100 * s[oc].mean()); ns.append(len(s))
            size = [9 + 0.5 * n for n in ns]
            if before:
                ax.plot(xs, ys, color=INK2, lw=1.0, zorder=2)
                ax.scatter(xs, ys, s=size, facecolor="#ffffff", edgecolor=INK2, lw=1.0, zorder=3)
            else:
                ax.plot(xs, ys, color=style[m]["color"], lw=1.5, zorder=4)
                ax.scatter(xs, ys, s=size, color=style[m]["color"], edgecolor="#ffffff", lw=0.7, zorder=5)
                ax.annotate(f"{ys[-1]:.0f}", (xs[-1], ys[-1]), xytext=(-7, 3), textcoords="offset points", fontsize=7, color=INK, ha="right")
        ax.set(xlim=(25, 104), ylim=(0, 104), xticks=[25, 50, 75, 100], xlabel="Confidence (%)")
        ax.grid(axis="x", visible=True)
        ax.set_title(m, fontsize=8.5, color=INK, pad=5)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].text(31, 37, "perfect calibration", fontsize=6.8, color=INK2, rotation=43, ha="left", va="bottom")
    h = [Line2D([0], [0], color=INK2, marker="o", markerfacecolor="#ffffff", markeredgecolor=INK2, markersize=5, lw=1.0, label="Before questions (turn 0)"),
         Line2D([0], [0], color=INK, marker="o", markeredgecolor="#ffffff", markersize=5.5, lw=1.5, label="After the dialogue (model color)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2)
    save(fig, out, "fig8_reliability")
    pd.DataFrame(rel_rows).to_csv(fd / "fig8_reliability.csv", index=False)

    # -------------------------------------------------------------- Fig 9. 종료 사유
    t5 = T["table5_stop_reason"]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.0), gridspec_kw=dict(wspace=0.3, width_ratios=[1.25, 1]))
    ax = axes[0]
    ypos = np.arange(len(models))[::-1]
    for y, m in zip(ypos, models):
        left = 0.0
        for s in STOPS:
            v = float(t5[(t5.Model == m) & (t5["Stop reason"] == STOP_LABEL[s])]["Share (%)"].iloc[0])
            ax.barh(y, v, left=left, height=0.58, color=STOP_COLOR[s], edgecolor="#ffffff", linewidth=1.0, zorder=3)
            if v >= 6:
                ax.text(left + v / 2, y, f"{v:.0f}", fontsize=7.5, color=STOP_INK[s], ha="center", va="center", zorder=4)
            left += v
    ax.set(yticks=ypos, xlim=(0, 100), xlabel="Cases (%)", ylim=(-0.55, len(models) - 0.45))
    ax.set_yticklabels(models, color=INK, fontsize=8)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ptitle(ax, "a", "How the dialogue ended")
    ax.legend(handles=[Patch(facecolor=STOP_COLOR[s], label=STOP_LABEL[s]) for s in STOPS], loc="upper center",
              bbox_to_anchor=(0.5, -0.24), ncol=3, handlelength=1.1, columnspacing=1.0)
    ax = axes[1]
    off = np.linspace(-0.27, 0.27, len(models))
    for i, m in enumerate(models):
        for k, s in enumerate(STOPS):
            r = t5[(t5.Model == m) & (t5["Stop reason"] == STOP_LABEL[s])].iloc[0]
            if r["N"] < MIN_N:                         # 케이스가 적은 칸은 그리지 않는다 (표에는 있음)
                continue
            ax.plot([k + off[i]] * 2, [r["CI lo"], r["CI hi"]], color=style[m]["color"], lw=1.0, alpha=0.55, zorder=2)
            ax.scatter([k + off[i]], [r["Final acc (%)"]], s=24, marker=style[m]["marker"], color=style[m]["color"],
                       edgecolor="#ffffff", lw=0.7, zorder=3)
    ax.set(xticks=range(len(STOPS)), xlim=(-0.55, len(STOPS) - 0.45), ylim=(0, 103), ylabel="Final accuracy (%)")
    ax.set_xticklabels(["\n".join(STOP_LABEL[s].rsplit(" ", 1)) for s in STOPS])
    ptitle(ax, "b", "Accuracy by stop reason")
    ax.legend(handles=[Line2D([0], [0], color=style[m]["color"], marker=style[m]["marker"], markeredgecolor="#ffffff", lw=0, label=m)
                       for m in models], loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, handlelength=1.0, columnspacing=1.0)
    save(fig, out, "fig9_stop_reasons")
    t5.to_csv(fd / "fig9_stop_reasons.csv", index=False)

    # -------------------------------------------------------------- Fig 10. 확신도 순으로 답할 때의 정확도
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    sel_rows, ends = [], {}
    for m in models:
        g = case[case.model == m]
        xs, ys = [], []
        for th in sorted(g.final_conf.unique(), reverse=True):
            s = g[g.final_conf >= th]
            xs.append(100 * len(s) / len(g)); ys.append(100 * s.final_correct.mean())
            sel_rows.append(dict(model=m, conf_threshold=th, answered_pct=xs[-1], accuracy_pct=ys[-1], n=len(s), plotted=len(s) >= MIN_N))
        keep = np.array(xs) >= 100 * MIN_N / len(g)
        xs, ys = np.array(xs)[keep], np.array(ys)[keep]
        ax.plot(xs, ys, color=style[m]["color"], lw=1.5, zorder=3)
        ax.scatter([xs[0], xs[-1]], [ys[0], ys[-1]], s=22, marker=style[m]["marker"], color=style[m]["color"], edgecolor="#ffffff", lw=0.7, zorder=4)
        ends[m] = ys[-1]
    ax.set(xlabel="Cases answered, most confident first (%)", ylabel="Accuracy on answered cases (%)", xlim=(0, 101.5), ylim=(40, 102),
           xticks=[0, 25, 50, 75, 100])
    ax.grid(axis="x", visible=True)
    end_labels(ax, 100, ends, min_gap=3.6, dx=4)
    save(fig, out, "fig10_selective_answering")
    pd.DataFrame(sel_rows).to_csv(fd / "fig10_selective_answering.csv", index=False)


    # ============================================================== 전체 정보(상한) 대비 figure (실행이 있는 모델만)
    fm = [m for m in models if m in full_models]
    if not fm:
        return
    t11 = T["table11_full_info"].set_index("Model")
    t15 = T["table15_gap_closed_by_turn"]

    # -------------------------------------------------------------- Fig 11. 질문 전 → VoA → 전체 정보
    fig = plt.figure(figsize=(W2, 2.45))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.3, 0.36, 1, 0.36, 1], wspace=0)
    ax = fig.add_subplot(gs[0, 0])
    ypos = np.arange(len(models))[::-1]
    for y, m in zip(ypos, models):
        g = case[case.model == m]
        c = style[m]["color"]
        a0, a1 = 100 * g.init_correct.mean(), 100 * g.final_correct.mean()
        if m in fm:
            af = float(t11.loc[m, "Full info (%)"])
            ax.barh(y, af - a0, left=a0, height=0.3, color=c, alpha=0.22, lw=0, zorder=2)
            ax.plot([af, af], [y - 0.26, y + 0.26], color=INK, lw=1.8, zorder=6, solid_capstyle="butt")
            ax.text(af + 1.3, y, f"{af:.1f}", fontsize=7, color=INK, va="center", ha="left")
            ax.text((a0 + af) / 2, y - 0.27, f"{t11.loc[m, 'Gap closed (%)']:.0f}% of the gap closed", fontsize=7, color=INK2,
                    va="top", ha="center")
        else:
            ax.text((a0 + a1) / 2, y - 0.27, "no full-information run", fontsize=7, color=INK2, va="top", ha="center")
        ax.barh(y, a1 - a0, left=a0, height=0.3, color=c, lw=0, zorder=3)
        ax.scatter([a0], [y], s=24, facecolor="#ffffff", edgecolor=INK2, lw=1.0, zorder=7)
        ax.scatter([a1], [y], s=28, color=c, edgecolor="#ffffff", lw=0.8, zorder=7)
        ax.text(a0 - 1.6, y, f"{a0:.1f}", fontsize=7, color=INK, va="center", ha="right")
        ax.text(a1, y + 0.22, f"{a1:.1f}", fontsize=7, color=INK, va="bottom", ha="center")
    ax.set(yticks=ypos, xlim=(33, 100), ylim=(-0.75, len(models) - 0.45), xlabel="Accuracy (%)")
    ax.set_yticklabels(models, color=INK, fontsize=8)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ptitle(ax, "a", "Where VoA ends up")
    ax = fig.add_subplot(gs[0, 2])
    ax.axhline(100, color=INK, lw=1.0, zorder=2)
    ax.text(0, 96.5, "full information", fontsize=7, color=INK, va="top", ha="left")
    ax.axhline(0, color=AXIS, lw=0.8, zorder=2)
    dodge = np.linspace(-0.16, 0.16, len(fm))
    for k, m in enumerate(fm):
        g = t15[t15.Model == m]
        line(ax, g.Turn, g["Gap closed (%)"], style[m])
        last = g[g.Turn == MAX_TURN].iloc[0]                      # 마지막 턴의 95% CI 만 막대로 표시
        ax.plot([MAX_TURN + 0.45 + dodge[k]] * 2, [last["Gap closed CI lo"], last["Gap closed CI hi"]], color=style[m]["color"],
                lw=1.2, zorder=2, clip_on=False, solid_capstyle="butt")
    ax.set(xlabel="Dialogue turn", ylabel="Gap closed (%)", xlim=(-0.3, 10.8), ylim=(-5, 104), xticks=range(0, 11, 2),
           yticks=range(0, 101, 25))
    ptitle(ax, "b", "Gap closed by turn")
    ax = fig.add_subplot(gs[0, 4])
    lim = 62
    ax.set(xlabel="Hidden patient facts elicited (%)", ylabel="Gap closed (%)", xlim=(0, lim), ylim=(-3, lim))
    ax.grid(axis="x", visible=True)
    ax.plot([0, lim], [0, lim], color=AXIS, lw=0.8, zorder=1)
    ax.text(lim - 1.5, 3, "diagonal: proportional\nto coverage", fontsize=6.8, color=INK2, ha="right", va="bottom")
    for m in fm:
        g = t15[t15.Model == m]
        x, y = g["Cum. fact coverage (%)"].to_numpy(), g["Gap closed (%)"].to_numpy()
        ax.plot(x, y, color=style[m]["color"], lw=1.5, zorder=3)
        ax.scatter(x[1:-1], y[1:-1], s=9, color=style[m]["color"], edgecolor="#ffffff", lw=0.5, zorder=4)
        ax.scatter(x[[-1]], y[[-1]], s=26, marker=style[m]["marker"], color=style[m]["color"], edgecolor="#ffffff", lw=0.8, zorder=5)
    ptitle(ax, "c", "Gap closed vs. coverage")
    sem = [Line2D([0], [0], marker="o", color="none", markerfacecolor="#ffffff", markeredgecolor=INK2, markersize=5, label="Before questions (turn 0)"),
           Line2D([0], [0], marker="o", color="none", markerfacecolor=INK, markeredgecolor="#ffffff", markersize=5.5, label="After the VoA dialogue (model color)"),
           Line2D([0], [0], marker="|", color="none", markeredgecolor=INK, markersize=9, markeredgewidth=1.8, label="Full information")]
    mod = [Line2D([0], [0], color=style[m]["color"], marker=style[m]["marker"], markeredgecolor="#ffffff", markeredgewidth=0.7, lw=1.5, label=m)
           for m in fm]
    h = [x for pair in zip(sem, mod + [Line2D([], [], color="none", label="")] * (len(sem) - len(mod))) for x in pair]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, columnspacing=2.0)
    save(fig, out, "fig11_full_info_gap")
    T["table11_full_info"].to_csv(fd / "fig11a_full_info.csv", index=False)
    t15.to_csv(fd / "fig11bc_gap_closed_by_turn.csv", index=False)

    # -------------------------------------------------------------- Fig 12. VoA × 전체 정보, coverage 별 회복률
    t12 = T["table12_voa_vs_full_info"].set_index("Model")
    t14 = T["table14_recovery_by_coverage"]
    fig = plt.figure(figsize=(W2, 2.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 0.26, 1], wspace=0)
    ax = fig.add_subplot(gs[0, 0])
    parts = [("Both correct (%)", "#b6d5f8", INK, "Both correct"), ("VoA only (%)", "#257de0", "#ffffff", "VoA only"),
             ("Full info only (%)", C_LOSS, "#ffffff", "Full information only"), ("Neither (%)", "#9c9c9c", "#ffffff", "Neither")]
    ypos = np.arange(len(fm))[::-1]
    for y, m in zip(ypos, fm):
        left = 0.0
        for col, colr, ink, _ in parts:
            v = float(t12.loc[m, col])
            ax.barh(y, v, left=left, height=0.56, color=colr, edgecolor="#ffffff", linewidth=1.0, zorder=3)
            if v >= 5.5:
                ax.text(left + v / 2, y, f"{v:.0f}", fontsize=7.5, color=ink, ha="center", va="center", zorder=4)
            left += v
    ax.set(yticks=ypos, xlim=(0, 100), xlabel="Cases (%)", ylim=(-0.55, len(fm) - 0.45))
    ax.set_yticklabels(fm, color=INK, fontsize=8)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ptitle(ax, "a", "VoA answer vs. full-information answer")
    ax.legend(handles=[Patch(facecolor=c, label=l) for _, c, _, l in parts], loc="upper center", bbox_to_anchor=(0.5, -0.26),
              ncol=4, handlelength=1.1, columnspacing=1.0)
    ax = fig.add_subplot(gs[0, 2])
    xs = np.arange(len(COV_LABELS))
    pooled = t14[(t14.Model == "Pooled") & (t14["Fact coverage bin (%)"] != "all")].reset_index(drop=True)
    ax.fill_between(xs, pooled["CI lo"], pooled["CI hi"], color="#e7e7e7", lw=0, zorder=1)
    ax.plot(xs, pooled["Recovered by VoA (%)"], color=INK, lw=1.6, marker="o", markersize=4.5, markeredgecolor="#ffffff", markeredgewidth=0.7, zorder=4)
    for i in (0, len(pooled) - 1):                         # 양 끝 구간만 값 표시
        r = pooled.iloc[i]
        ax.annotate(f"{r['Recovered by VoA (%)']:.0f}", (i, r["Recovered by VoA (%)"]), xytext=(-5, 4), textcoords="offset points",
                    fontsize=7, color=INK, ha="right", va="bottom", zorder=6)
    off = np.linspace(-0.2, 0.2, len(fm))
    for k, m in enumerate(fm):
        g = t14[(t14.Model == m) & (t14["Fact coverage bin (%)"] != "all")].reset_index(drop=True)
        ok = g["N"] >= MIN_N
        ax.scatter(xs[ok] + off[k], g["Recovered by VoA (%)"][ok], s=20, marker=style[m]["marker"], color=style[m]["color"],
                   edgecolor="#ffffff", lw=0.7, zorder=3)
    ax.set(xticks=xs, xlim=(-0.5, len(xs) - 0.5), ylim=(0, 104), xlabel="Hidden patient facts elicited (%)",
           ylabel="Answered correctly after VoA (%)")
    ax.set_xticklabels(COV_LABELS)
    ptitle(ax, "b", "Cases that full information solves")
    ax.legend(handles=[Line2D([0], [0], color=INK, marker="o", markersize=4.5, markeredgecolor="#ffffff", lw=1.6, label="All models")] +
              [Line2D([0], [0], color=style[m]["color"], marker=style[m]["marker"], markeredgecolor="#ffffff", lw=0, label=m) for m in fm],
              loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, handlelength=1.2, columnspacing=1.0)
    save(fig, out, "fig12_voa_vs_full_info_cases")
    T["table12_voa_vs_full_info"].to_csv(fd / "fig12a_voa_vs_full_info.csv", index=False)
    t14.to_csv(fd / "fig12b_recovery_by_coverage.csv", index=False)

    # -------------------------------------------------------------- Fig 13. 전체 정보 상태로의 수렴
    fig, axes = plt.subplots(1, 2, figsize=(W2 * 0.72, 2.3), gridspec_kw=dict(wspace=0.42))
    ax = axes[0]
    for m in fm:
        g = t15[t15.Model == m]
        line(ax, g.Turn, g["Same answer as full info (%)"], style[m], g["Agree CI lo"], g["Agree CI hi"])
    ax.set(xlabel="Dialogue turn", ylabel="Same answer as with full information (%)", xlim=(-0.3, 10.3), ylim=(40, 100), xticks=range(0, 11, 2))
    ptitle(ax, "a", "Answer agreement")
    ax = axes[1]
    for m in fm:
        g = t15[t15.Model == m]
        line(ax, g.Turn, g["TV to full info"], style[m], g["TV CI lo"], g["TV CI hi"])
    ax.set(xlabel="Dialogue turn", ylabel="Total variation distance", xlim=(-0.3, 10.3), ylim=(0, 0.6), xticks=range(0, 11, 2))
    ptitle(ax, "b", "Distance to the full-information belief")
    model_legend(fig, fm, style, y=1.02)
    save(fig, out, "fig13_convergence_to_full_info")
    t15[["Model", "Turn", "Same answer as full info (%)", "Agree CI lo", "Agree CI hi", "TV to full info", "TV CI lo", "TV CI hi"]].to_csv(
        fd / "fig13_convergence_to_full_info.csv", index=False)


# ======================================================================================= main
def main():
    ap = argparse.ArgumentParser(description="VoA 모델별 분석 figure / table 생성")
    ap.add_argument("--results_dir", default=str(RESULTS))
    ap.add_argument("--data", default=str(DATA_FILE))
    ap.add_argument("--out_dir", default=str(OUT_DIR))
    ap.add_argument("--cov_threshold", type=float, default=0.5, help="사실을 '도출됨'으로 보는 내용 토큰 일치 비율")
    ap.add_argument("--no_figures", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    for sub in ("figures", "tables", "figdata"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    runs = {m: load_jsonl(Path(args.results_dir) / cfg["path"]) for m, cfg in RUNS.items()}
    data = {str(r["id"]): r for r in load_jsonl(Path(args.data))}
    models = list(runs)
    ids = [sorted(str(r["id"]) for r in rows) for rows in runs.values()]
    assert all(i == ids[0] for i in ids), "모델마다 케이스 집합이 다릅니다"
    assert set(ids[0]) <= set(data), "데이터 파일에 없는 케이스가 있습니다"
    print(f"models: {models}\ncases: {len(ids[0])}  (data: {args.data})")

    full = load_full_info(Path(args.results_dir), runs, data)
    full_models = [m for m in models if m in full]
    case, turn, adopt, q = build_tables(runs, data, args.cov_threshold, full)
    budget = budget_curve(runs)
    T = summarize(case, turn, adopt, q, budget, models)
    PC = {}
    if full_models:
        T.update(summarize_ceiling(case, turn, budget, full_models))
        PC = paper_tables_ceiling(T)
        t11 = T["table11_full_info"].set_index("Model")
        at = list(T["table1_main"].columns).index("McNemar p") + 1
        T["table1_main"].insert(at, "Full info (%)", [t11["Full info (%)"].get(m, np.nan) for m in T["table1_main"]["Model"]])
        T["table1_main"].insert(at + 1, "Gap closed (%)", [t11["Gap closed (%)"].get(m, np.nan) for m in T["table1_main"]["Model"]])

    case.to_csv(out / "case_level.csv", index=False)
    turn.to_csv(out / "turn_level.csv", index=False)
    adopt.to_csv(out / "adopted_qa_level.csv", index=False)
    P = {**paper_tables(T, models), **PC}
    md, tex = ["# VoA model comparison — tables\n", "# A. Compact tables for the paper\n"], ["% requires \\usepackage{booktabs,graphicx}\n"]
    for name, df in P.items():
        df.to_csv(out / "tables" / f"{name}.csv", index=False)
        md.append(f"## {name}\n\n{PAPER_CAPTIONS[name]}\n\n{to_markdown(df)}\n")
        tex.append(to_latex(df, PAPER_CAPTIONS[name], f"tab:{name}") + "\n")
    (out / "tables" / "paper_tables.tex").write_text("\n".join(tex), encoding="utf-8")
    md.append("# B. Full tables\n")
    tex = ["% requires \\usepackage{booktabs,graphicx}\n"]
    for name, df in T.items():
        df.to_csv(out / "tables" / f"{name}.csv", index=False)
        md.append(f"## {name}\n\n{TABLE_CAPTIONS.get(name, '')}\n\n{to_markdown(df)}\n")
        tex.append(to_latex(df, TABLE_CAPTIONS.get(name, name), f"tab:{name}") + "\n")
    (out / "tables" / "tables.md").write_text("\n".join(md), encoding="utf-8")
    (out / "tables" / "full_tables.tex").write_text("\n".join(tex), encoding="utf-8")
    if not args.no_figures:
        make_figures(case, turn, adopt, q, budget, T, models, out, full_models)
    print(to_markdown(T["table1_main"]))
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
