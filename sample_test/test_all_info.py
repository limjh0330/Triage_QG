#!/usr/bin/env python
"""모델 기초 성능 점검: 환자 context 전체 + question 을 한 번에 주고 최종 답만 내게 한다 (질문 단계 없음).

    cd Triage-QG/sample_test
    python test_all_info.py                         # gpt-6-luna (reasoning.effort=none), question_type=close
    python test_all_info.py --model qwen2.5-7b      # 로컬 모델 (close 이면 C-IP 방식 logit 확률)
    python test_all_info.py --question_type open    # 선택지 없이 자유 서술로 답하고, 채점할 때만 선택지와 맞춤
    python test_all_info.py --context first         # 비교용: context[0] 만 줌 (VoA / UoT 의 t=0 시작 정보와 같음)
    python test_all_info.py --mock                  # API 없이 코드 경로만 점검

run_voa_medqa.py / run_uot_medqa.py 는 context[0] + question 으로 시작해 질문으로 정보를 모으지만,
여기서는 context 전체(context[0] 포함 모든 문장)를 처음부터 준다. 즉 질문으로 얻을 수 있는 정보를 모두 가진 상태에서의
정답률 = 방법 실험의 상한(upper bound) 에 가까운 기준선이다.

최종 답과 확률은 VoA 의 sub_answer_llm 과 같은 프롬프트·계산(voa_method.answer_confidence)으로 구한다.
  close : 선택지별 확률 P(A~D | context 전체, question)
            logit   (로컬 모델) : C-IP 방식. assistant 턴을 {"answer": " 로 시작시키고 선택지 글자 토큰 logit 만 softmax
            logprob (API 모델)  : 답 글자 토큰의 top_logprobs 를 선택지 안에서 정규화
            verbalized          : logprobs 를 쓸 수 없을 때 확률을 JSON 으로 말하게 함
          최종 답 = 확률이 가장 큰 선택지
  open  : 선택지 없이 짧은 답을 생성. confidence = 답 토큰 평균 확률. 채점할 때만 선택지 글자로 맞춘다
VoA 프롬프트에서 '지금까지의 정보'(initial_info) 자리에 context 전체가 들어가고, 질문/응답 기록은 비어 있다.

결과 (results/<exp>_<시각>/)
  predictions.jsonl : id 별 최종 답, 선택지별 확률, 정답 확률, 정답 여부
  probs.csv         : id 별 확률 표 (id, gold, pred, correct, confidence, gold_prob, P(A), P(B), ...)
  summary.json, run.log
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import llm_client                                              # noqa: E402
from medqa_data import DATA_ROOT, DEFAULT_DATA, data_tag, folder_tag, normalize_record, resolve_data_path   # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="Baseline: full patient context + question → final answer only")
    g = ap.add_argument_group("data / output")
    g.add_argument("--data", default=DEFAULT_DATA,
                   help=f"데이터 짧은 이름(sample8, medqa_dig, mediq_test 등. python medqa_data.py 로 목록) 또는 "
                        f"파일 경로. 상대 경로는 {DATA_ROOT} 기준 (절대 경로도 가능)")
    g.add_argument("--limit", type=int, default=None, help="앞에서 N건만")
    g.add_argument("--ids", nargs="*", default=None, help="이 id 만 실행")
    g.add_argument("--out_dir", default=str(HERE / "results"))
    g.add_argument("--exp_name", default=None)
    g.add_argument("--env_file", default=str(HERE / ".env"))
    g.add_argument("--context", choices=["all", "first"], default="all",
                   help="all: context 전체를 줌 (기본) / first: context[0] 만 줌 (VoA·UoT 의 시작 정보, 비교용)")

    g = ap.add_argument_group("model (run_voa_medqa.py 의 sub_answer_llm 설정과 같음)")
    g.add_argument("--model", default=None,
                   help="답변 모델. 기본 VOA_SUB_ANSWER_MODEL, UOT_MODEL 또는 gpt-6-luna. 로컬 모델은 별칭(llama-3.1-8b, "
                        "qwen2.5-7b, phi-3-small, qwen3.5-9b), Hugging Face id(org/name) 또는 모델 폴더")
    g.add_argument("--reasoning_effort", default=None, help="기본 UOT_REASONING_EFFORT 또는 none. ''이면 보내지 않음")
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--max_calls_per_case", type=int, default=20)
    g.add_argument("--backend", choices=["auto", "api", "hf"], default="auto",
                   help="auto: 모델 이름이 별칭·org/name·폴더이면 로컬(hf), 아니면 API")
    g.add_argument("--device", default=None, help="로컬 모델: cuda, cuda:0, mps, cpu, auto. 기본은 cuda > mps > cpu")
    g.add_argument("--dtype", default=None, help="로컬 모델: bfloat16, float16, float32. 기본은 cuda 에서 bfloat16")
    g.add_argument("--trust_remote_code", action="store_true", help="로컬 모델: Phi-3-small 에 필요")
    g.add_argument("--attn_implementation", default=None, help="로컬 모델: 예) flash_attention_2, eager")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--test_turn_idx", type=int, default=0,
                   help="같은 설정을 여러 번 반복할 때 몇 번째 반복인지 (1부터. run_shell.sh 의 TEST_TURN 반복이 넘긴다). "
                        "결과 폴더 이름에 _t<번호> 가 붙고 seed 는 --seed + (번호 - 1) 이 된다. 0 이면 반복 표시 없음")
    g.add_argument("--mock", action="store_true", help="가짜 LLM 으로 실행 (API 키 불필요)")
    g.add_argument("--mock_no_logprobs", action="store_true", help="--mock 에서 logprobs 미지원 상황을 흉내 냄")

    g = ap.add_argument_group("답변 / 확률")
    g.add_argument("--question_type", choices=["close", "open"], default="close",
                   help="close: 선택지를 보여 주고 글자로 답함 / open: 선택지 없이 답하고 채점할 때만 선택지와 맞춤")
    g.add_argument("--confidence_mode", choices=["auto", "logit", "logprob", "verbalized"], default="auto",
                   help="auto: 로컬 모델 + close 이면 logit(C-IP), 그 외에는 logprob (거부되면 verbalized)")
    g.add_argument("--top_logprobs", type=int, default=5, help="logprob 방식에서 읽을 상위 토큰 수 (gpt-6-luna 는 5 까지)")
    return ap.parse_args()


def load_cases(path: Path, context: str, limit=None, ids=None):
    """medqa_data.load_cases 와 같은 규칙으로 읽되, 원래 context 목록을 함께 남기고 initial_info 를 바꾼다."""
    want = {str(i) for i in ids} if ids else None
    cases = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            c = normalize_record(raw)
            if want is not None and str(c["id"]) not in want:
                continue
            ctx = raw.get("context") or []
            ctx = [ctx] if isinstance(ctx, str) else [str(s).strip() for s in ctx if str(s).strip()]
            c["context"] = ctx
            if context == "all":                               # VoA 프롬프트의 환자 정보 자리에 context 전체를 넣는다
                c["initial_info"] = " ".join(ctx)
            cases.append(c)
            if limit and len(cases) >= limit:
                break
    return cases


def _r(x):
    return None if x is None else round(float(x), 4)


def run_case(task, case: dict) -> dict:
    import voa_method as V
    task.start_case(case)
    gold = case["answer_idx"]
    conf = V.answer_confidence(task, [])                       # 질문/응답 기록 없이 환자 정보(context) + question
    rec_conf = V._conf_record(conf, gold)
    prediction = conf["pred"] if task.close else V.match_answer_to_option(task, conf["pred"])
    rec = {
        "id": case["id"], "question_type": task.question_type, "confidence_mode": task.confidence_mode,
        "n_context": len(case["context"]), "patient_info": case["initial_info"],
        "question": case["question"], "options": case["options"],
        "answer_idx": gold, "target": case["answer"],
        "prediction": prediction, "prediction_sub_answer": conf["pred"], "correct": prediction == gold,
        "confidence": rec_conf["confidence"], "entropy": rec_conf["entropy"],
        **{k: v for k, v in rec_conf.items() if k not in ("pred", "confidence", "entropy")},
        "notes": list(task.notes), "llm_calls": task.case_calls(),
    }
    if task.close:                                             # 정답 선택지의 음의 로그 확률 (확률 품질 지표)
        rec["gold_nll"] = _r(-math.log(max(conf["probs"].get(gold, 0.0), 1e-12)))
    return rec


def summarize(records, close: bool):
    ok = [r for r in records if "error" not in r]
    n = max(len(records), 1)

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return (sum(vals) / len(vals)) if vals else None

    out = {
        "n_cases": len(records), "n_errors": len(records) - len(ok),
        "accuracy": sum(bool(r.get("correct")) for r in records) / n,
        "mean_confidence": mean(r.get("confidence") for r in ok),
        "mean_confidence_correct": mean(r.get("confidence") for r in ok if r["correct"]),
        "mean_confidence_wrong": mean(r.get("confidence") for r in ok if not r["correct"]),
    }
    if close:
        out.update({
            "mean_gold_prob": mean(r.get("gold_prob") for r in ok),
            "mean_gold_nll": mean(r.get("gold_nll") for r in ok),
            "brier": mean(sum((p - (k == r["answer_idx"])) ** 2 for k, p in r["probs"].items())
                          for r in ok if r.get("probs")),
            "min_option_mass": min((r["option_mass"] for r in ok if r.get("option_mass") is not None), default=None),
            "pred_distribution": dict(sorted(Counter(r["prediction"] for r in ok).items())),
        })
    else:
        out["unmatched_rate"] = sum(r.get("prediction") is None for r in ok) / n   # 선택지와 맞추지 못한 답 비율
    return out


def main():
    args = parse_args()
    data_path = resolve_data_path(args.data)                   # 결과 폴더를 만들기 전에 파일부터 확인
    loaded = llm_client.load_env(args.env_file)
    model = (args.model or os.getenv("VOA_SUB_ANSWER_MODEL") or os.getenv("UOT_MODEL")
             or llm_client.DEFAULT_MODEL)
    effort = args.reasoning_effort if args.reasoning_effort is not None else os.getenv(
        "UOT_REASONING_EFFORT", llm_client.DEFAULT_REASONING_EFFORT)

    import hf_client
    local = args.backend == "hf" or (args.backend == "auto" and hf_client.is_local_model(model))
    model_tag = "mock" if args.mock else (hf_client.short_name(model) if local else model)
    args.seed += max(args.test_turn_idx - 1, 0)               # 반복마다 다른 seed
    # 결과 폴더: <모델>/all_info/allinfo_<데이터>_<context>_<question_type>_<모델>[_t<반복>]_<시각>
    exp = args.exp_name or (f"{folder_tag(model_tag)}/all_info/"
                            f"allinfo_{data_tag(args.data)}_{args.context}_{args.question_type}_{model_tag}")
    turn_tag = f"_t{args.test_turn_idx}" if args.test_turn_idx else ""
    run_dir = Path(args.out_dir) / f"{exp}{turn_tag}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_fh = open(run_dir / "run.log", "w", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    if args.mock:
        from mock_llm import MockLLM
        llm = MockLLM(no_logprobs=args.mock_no_logprobs)
        backend = "mock"
    elif local:
        try:
            import transformers
        except ImportError:
            raise SystemExit("로컬 모델에는 torch 와 transformers 가 필요합니다:  pip install -r requirements.txt")
        transformers.set_seed(args.seed)
        shared = hf_client.get_shared_model(model, args.device, args.dtype, args.trust_remote_code,
                                            args.attn_implementation)
        llm = hf_client.HFChatClient(shared, temperature=args.temperature, max_calls_per_case=args.max_calls_per_case)
        shared.load()
        log(f"[hf] {shared.name} | device={shared.device} | transformers {transformers.__version__}")
        backend = "hf"
    else:
        llm = llm_client.LLMClient(model=model, reasoning_effort=effort, temperature=args.temperature,
                                   max_calls_per_case=args.max_calls_per_case)
        log(f"[env] {args.env_file}: {'loaded ' + str(sorted(loaded)) if loaded else '없음/비어 있음'} | "
            f"OPENAI_API_KEY: {'****' + llm.api_key[-4:] if llm.api_key else 'MISSING'}")
        _ = llm.client                                         # 키/패키지 문제를 시작할 때 바로 알림
        backend = "api"

    import voa_method
    # VoATask 는 질문 단계 설정도 받지만 여기서는 답변·확률 부분(answer_confidence)만 쓴다.
    # confidence_metric 은 질문 선택용이라 결과에 영향이 없고, close / open 모두 되는 max 로 둔다.
    task_args = SimpleNamespace(n_sub_q=0, max_turn=0, min_turn=0, question_type=args.question_type,
                                answer_type="mean_tf", patient_sources=["facts_old"], confidence_metric="max",
                                confidence_mode=args.confidence_mode, top_logprobs=args.top_logprobs)
    try:
        task = voa_method.VoATask(task_args, llm, llm, llm)
    except ValueError as e:                                     # 쓸 수 없는 설정 조합 (예: API 모델에 logit)
        raise SystemExit(f"설정 오류: {e}")

    cases = load_cases(data_path, args.context, args.limit, args.ids)
    log(f"[data] {data_path}")
    log(f"[run] {exp} | model={llm.model} backend={backend} T={args.temperature} "
        f"reasoning_effort={(effort or '-') if backend == 'api' else '-'} | cases={len(cases)} | "
        f"context={args.context} question_type={args.question_type} confidence_mode={task.confidence_mode}")
    if task.confidence_mode == "logit" and cases:               # C-IP 방식: 어떤 토큰의 logit 을 읽는지 남긴다
        import voa_prompts
        ids = {k: llm.shared.class_token_id(voa_prompts.CIP_ANSWER_PREFILL, k) for k in cases[0]["options"]}
        log(f"[hf] C-IP 방식 확률: prefill {voa_prompts.CIP_ANSWER_PREFILL!r} 뒤 선택지 글자 토큰 id {ids}")

    t0, records = time.time(), []
    with open(run_dir / "predictions.jsonl", "w", encoding="utf-8") as out:
        for i, case in enumerate(cases, 1):
            try:
                rec = run_case(task, case)
            except (Exception, llm_client.BudgetExceeded) as e:   # 한 케이스 실패가 전체를 멈추지 않게
                log(f"[{i}/{len(cases)}] id={case['id']} !! 실패: {type(e).__name__}: {e}")
                log_fh.write(traceback.format_exc())
                rec = {"id": case["id"], "answer_idx": case["answer_idx"], "target": case["answer"],
                       "prediction": None, "correct": False, "error": f"{type(e).__name__}: {e}",
                       "notes": list(task.notes)}
            else:
                if rec.get("probs"):
                    dist = " ".join(f"{k}={v:.3f}" for k, v in rec["probs"].items())
                else:
                    dist = f"answer={rec['prediction_sub_answer']!r}"
                log(f"[{i}/{len(cases)}] id={rec['id']} gold={rec['answer_idx']} pred={rec['prediction']} "
                    f"{'O' if rec['correct'] else 'X'} conf={rec['confidence']:.3f}"
                    + (f" gold_p={rec['gold_prob']:.3f}" if rec.get("gold_prob") is not None else "")
                    + f" | {dist}")
            records.append(rec)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()

    # id 별 확률 표 (close: 선택지별 확률 / open: 답 토큰 평균 확률만)
    letters = sorted({k for r in records for k in (r.get("options") or {})})
    with open(run_dir / "probs.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "gold", "pred", "correct", "confidence", "gold_prob"] + [f"P({k})" for k in letters]
                   + ["sub_answer", "error"])
        for r in records:
            probs = r.get("probs") or {}
            w.writerow([r["id"], r.get("answer_idx"), r.get("prediction"), int(bool(r.get("correct"))),
                        r.get("confidence"), r.get("gold_prob")] + [probs.get(k) for k in letters]
                       + [r.get("prediction_sub_answer") if not probs else "", r.get("error", "")])

    stats = llm.stats()
    summary = {"exp_name": exp, "run_dir": str(run_dir), "data_path": str(data_path), "model": llm.model,
               "backend": backend, "reasoning_effort": effort, "method": "all_info_baseline",
               "context": args.context, "question_type": args.question_type,
               "confidence_mode_used": task.confidence_mode, "confidence_fallback_reason": task.fallback_reason,
               **summarize(records, task.close),
               "llm": stats, "dropped_params": sorted(getattr(llm, "_disabled", ()) or []),
               "elapsed_sec": round(time.time() - t0, 1), "args": vars(args)}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log("\n================ summary ================")
    skip = {"exp_name", "run_dir", "data_path", "model", "reasoning_effort", "method", "args"}
    for k, v in summary.items():
        if k not in skip:
            log(f"{k:>28}: {v}")
    if task.fallback_reason:
        log("[주의] logprobs 를 쓸 수 없어 확률을 verbalized(JSON 확률) 방식으로 계산했습니다.")
    log(f"결과 폴더: {run_dir}")
    log_fh.close()


if __name__ == "__main__":
    main()
