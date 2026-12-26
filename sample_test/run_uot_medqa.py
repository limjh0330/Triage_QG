#!/usr/bin/env python
"""MedQA 대화형 샘플(medqa_dev_convo_sample8.jsonl)로 UoT 를 돌리는 실행기. (원본 run.py 에 해당)

    cd Triage-QG/sample_test
    python run_uot_medqa.py                 # gpt-6-luna (reasoning.effort=none)
    python run_uot_medqa.py --mock          # API 없이 코드 경로만 점검
    python run_uot_medqa.py --model qwen2.5-7b   # 로컬 모델 (의사 / 환자가 한 모델을 공유)

한 케이스의 흐름 (method.py, 원본 src/uot/method.py 와 같은 순서)
  1. 의사는 context[0] + question 만 알고 시작. 후보 Ω = 선택지(options) 또는 LLM 이 제안한 진단(open)
  2. 후보가 1개 남으면 질문하지 않고 그 후보를 정답으로 결정하고 끝낸다. 그 전까지 매 턴 get_guesser_response():
       후보 2개 → 가르는 질문(tiebreak) / 초반 60% 턴 → 원본 select() / 그 외 → 진단을 직접 묻는 질문
  3. UoT 질문에는 환자가 기록(facts_old)만 보고 Yes/No 로 시작해 답하고, 그 응답으로 Ω 를 줄인다
  4. 진단 질문이 정답이면 성공("You guessed it."), max_turn 까지 못 맞히면 실패
  (평가용) 턴 0 과 매 턴 응답·Ω 갱신 직후에 "그 턴에서 멈췄다면 낼 답" 과 정답 확률을 그 턴의 후보군 Ω 기준으로 구해
  rec["prob_trace"] 에 남긴다 (method.record_turn_prob. options: medqa 최종 답과 같은 계산 / open: 답 문자열(명칭/값)의
  확률). --no_turn_probs 로 끈다
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import llm_client                                              # noqa: E402
from medqa_data import DATA_ROOT, DEFAULT_DATA, data_tag, folder_tag, load_cases, resolve_data_path   # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="UoT on MedQA convo samples")
    g = ap.add_argument_group("data / output")
    g.add_argument("--data", default=DEFAULT_DATA,
                   help=f"데이터 짧은 이름(sample8, medqa_dig, mediq_test 등. python medqa_data.py 로 목록) 또는 "
                        f"파일 경로. 상대 경로는 {DATA_ROOT} 기준 (절대 경로도 가능)")
    g.add_argument("--limit", type=int, default=None, help="앞에서 N건만")
    g.add_argument("--ids", nargs="*", default=None, help="이 id 만 실행")
    g.add_argument("--out_dir", default=str(HERE / "results"))
    g.add_argument("--exp_name", default=None)
    g.add_argument("--env_file", default=str(HERE / ".env"))

    g = ap.add_argument_group("model")
    g.add_argument("--model", default=None,
                   help="의사 모델. 기본 UOT_MODEL 또는 gpt-6-luna. 로컬 모델은 별칭(llama-3.1-8b, qwen2.5-7b, "
                        "phi-3-small, qwen3.5-9b), Hugging Face id(org/name) 또는 모델 폴더")
    g.add_argument("--patient_model", default=None, help="환자 모델. 기본은 --model 과 같음")
    g.add_argument("--reasoning_effort", default=None, help="기본 UOT_REASONING_EFFORT 또는 none. ''이면 보내지 않음")
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--max_calls_per_case", type=int, default=400)
    g.add_argument("--mock", action="store_true", help="가짜 LLM 으로 실행 (API 키 불필요)")
    g.add_argument("--backend", choices=["auto", "api", "hf"], default="auto",
                   help="auto: 모델 이름이 별칭·org/name·폴더이면 로컬(hf), 아니면 API (run_voa_medqa.py 와 같음)")
    g.add_argument("--device", default=None, help="로컬 모델: cuda, cuda:0, mps, cpu, auto. 기본은 cuda > mps > cpu")
    g.add_argument("--dtype", default=None, help="로컬 모델: bfloat16, float16, float32. 기본은 cuda 에서 bfloat16")
    g.add_argument("--trust_remote_code", action="store_true", help="로컬 모델: Phi-3-small 에 필요")
    g.add_argument("--attn_implementation", default=None, help="로컬 모델: 예) flash_attention_2, eager")
    g.add_argument("--seed", type=int, default=0, help="로컬 모델의 표본 추출 seed")
    g.add_argument("--test_turn_idx", type=int, default=0,
                   help="같은 설정을 여러 번 반복할 때 몇 번째 반복인지 (1부터. run_shell.sh 의 TEST_TURN 반복이 넘긴다). "
                        "결과 폴더 이름에 _t<번호> 가 붙고 seed 는 --seed + (번호 - 1) 이 된다. 0 이면 반복 표시 없음")
    g.add_argument("--n_parallel", type=int, default=1,
                   help="동시에 진행할 케이스 수 (스레드). 로컬 모델은 케이스들의 생성 요청을 묶어 배치로 디코딩해 "
                        "처리량이 늘어난다 (Phi-3-small: 스텝 시간이 bs=1 70ms, bs=4 73ms). 배치 연산은 bs=1 과 "
                        "부동소수점 누적 순서가 달라 1 일 때와 출력이 갈릴 수 있다. 케이스는 i %% N 으로 고정 배정하므로 "
                        "같은 N 으로 다시 돌리면 배치 구성이 같다. API 모델은 요청을 동시에 보낸다")

    g = ap.add_argument_group("대화 흐름")
    g.add_argument("--flow", choices=["original", "medqa"], default="medqa",
                   help="original: 원본 method.py 흐름 (초반 60%% 턴만 UoT, 이후 진단을 직접 질문, 맞히면 성공) / "
                        "medqa: Ω 가 1개가 되거나 max_turn 에 닿을 때까지 UoT 로 질문하고 마지막에 선택지 글자로 한 번 답함")
    g.add_argument("--no_tiebreak", action="store_true",
                   help="후보가 2개 남았을 때 두 후보를 가르는 질문을 만들지 않음 (original: 원본과 같아짐 / "
                        "medqa: 후보 2개에서 질문을 멈추고 stop=omega_two)")

    g = ap.add_argument_group("UoT (원본 run.py 와 같은 이름)")
    g.add_argument("--n_extend_layers", type=int, default=3)
    g.add_argument("--n_potential_actions", type=int, default=3)
    g.add_argument("--n_pruned_nodes", type=float, default=0)
    g.add_argument("--max_turn", type=int, default=10,
                   help="원본 MD 과제와 같은 5. original 은 앞 60%% 턴만 UoT 사용")

    g = ap.add_argument_group("후보 집합 Ω")
    g.add_argument("--candidate_mode", choices=["options", "open"], default="options",
                   help="options: 선택지 / open: 초기 정보로 LLM 이 제안")
    g.add_argument("--open_set_size", type=int, default=10)
    g.add_argument("--size_to_renew", type=int, default=3, help="open: 후보가 이보다 적어지면 다시 제안받음")

    g = ap.add_argument_group("환자 / 초기 정보")
    g.add_argument("--answer_type", choices=["tf", "mean_tf"], default="mean_tf",
                   help="tf: yes/no (기록에 없는 내용도 No, 후보 축소에 사용) / "
                        "mean_tf: yes/no/not_recorded (기록에 없으면 후보 유지)")
    g.add_argument("--patient_sources", nargs="+", choices=["facts_old", "atomic_facts", "context0"],
                   default=["facts_old"], help="환자가 답할 때 보는 정보")
    g.add_argument("--include_not_record", "--include-not-record", dest="include_not_record", action="store_true",
                   help="mean_tf: --flow medqa 의 최종 답(Ω 안에서 고를 때, dialogue_only)을 계산하는 정보에 기록에 없다는 "
                        "응답(not_recorded)을 받은 질문/응답도 넣는다 (기본은 VoA 처럼 뺀다). Ω 축소에는 쓰지 않는다. "
                        "tf 에서는 not_recorded 가 없어 효과 없음")
    g.add_argument("--no_question_in_initial", action="store_true",
                   help="의사의 초기 정보에서 question 을 빼고 context[0] 만 사용")

    g = ap.add_argument_group("턴별 정답 확률 (평가용)")
    g.add_argument("--no_turn_probs", action="store_true",
                   help="턴별 확률을 계산하지 않음. 기본은 턴 0 과 매 턴 응답 뒤에 그 턴의 후보군 Ω 기준으로 답과 정답 확률을 "
                        "구해 prob_trace 에 기록 (options: medqa 최종 답과 같은 계산, Ω 가 1개면 호출 없이 확률 1 / "
                        "open: 선택지 없이 생성한 답 문자열의 확률. 로컬 모델은 정답 명칭·Ω 이름의 teacher forcing 확률도)")
    return ap.parse_args()


def summarize(records, max_turn, flow):
    n = max(len(records), 1)
    mean = lambda key: sum(r.get(key, 0) or 0 for r in records) / n
    out = {"flow": flow, "n_cases": len(records), "n_errors": sum("error" in r for r in records)}
    if flow == "original":      # 원본 eval.py 의 evaluate_performance 와 같은 지표 + 첫 진단 질문 정답률
        ok = [r for r in records if r.get("state") == 1]
        single = [r for r in records if r.get("decided_by") == "single_candidate"]   # 후보 1개로 결정한 케이스
        out.update({
            "success_rate": len(ok) / n,
            "mean_turn_in_success": (sum(r["turn"] for r in ok) / len(ok)) if ok else None,
            "mean_turn": sum(r["turn"] if r.get("state") == 1 else max_turn for r in records) / n,
            "single_candidate_rate": len(single) / n,
            "single_candidate_accuracy": (sum(r["state"] == 1 for r in single) / len(single)) if single else None,
            "first_guess_accuracy": mean("first_guess_correct"),
            "mean_guesses": mean("n_guesses"),
        })
    else:
        out.update({
            "accuracy": mean("correct"), "accuracy_dialogue_only": mean("correct_dialogue_only"),
            "mean_questions": mean("n_questions"),
            "omega_single_rate": sum(r.get("prediction_source") == "uot_single" for r in records) / n,
            "stop_reasons": dict(Counter(r.get("stop_reason", "error") for r in records)),
            "prediction_sources": dict(Counter(r.get("prediction_source", "error") for r in records)),
            # Ω 가 2개 이상 남아 대화를 보고 Ω 안에서 고른 케이스의 정답률 (VoA 방식 최종 답)
            "within_omega_accuracy": (lambda w: sum(r["correct"] for r in w) / len(w) if w else None)(
                [r for r in records if r.get("prediction_source") == "llm_within_omega"]),
        })
    out.update({"mean_uot_questions": mean("n_uot_questions"),
                "mean_tiebreak_questions": mean("n_tiebreak_questions"),
                "mean_yes": mean("n_yes"), "mean_no": mean("n_no"), "mean_not_recorded": mean("n_not_recorded"),
                "gold_in_omega_final_rate": mean("gold_in_omega_final")})
    out.update(summarize_turn_probs(records, max_turn))
    return out


def summarize_turn_probs(records, max_turn):
    """턴별 정답 확률(그 턴의 후보군 Ω 기준)의 평균. 오류 없이 끝난 케이스만 쓰고, 먼저 끝난 케이스는 마지막 턴 값을 유지한다.

    n_active : 그 턴까지 진행한 케이스 수 / gold_prob : 정답 확률 평균 / accuracy : 그 턴의 답이 정답인 비율
    gold_in_omega : 정답이 Ω 에 남아 있는 비율 / omega_size : 그 턴의 Ω 크기 평균
    open 모드는 gold_prob_generated, answer_prob 와 (로컬 모델이면) gold_prob_forced, omega_gold_prob 도 낸다"""
    traces = [r["prob_trace"] for r in records if r.get("prob_trace") and "error" not in r]
    if not traces:
        return {}

    def avg(xs):                                                 # 값이 없는(None) 항목은 빼고 평균
        xs = [float(x) for x in xs if x is not None]
        return round(sum(xs) / len(xs), 4) if xs else None

    extra = ("gold_prob_generated", "gold_prob_forced", "omega_gold_prob", "answer_prob")
    rows = []
    for t in range(min(max_turn, max(len(tr) for tr in traces) - 1) + 1):
        cur = [tr[min(t, len(tr) - 1)] for tr in traces]
        row = {"turn": t, "n_cases": len(cur), "n_active": sum(len(tr) > t for tr in traces),
               "gold_prob": avg(e["gold_prob"] for e in cur), "accuracy": avg(e["correct"] for e in cur),
               "gold_in_omega": avg(e["gold_in_omega"] for e in cur),
               "omega_size": avg(len(e["omega"]) for e in cur)}
        row.update({k: avg(e.get(k) for e in cur) for k in extra if any(k in e for e in cur)})
        rows.append(row)
    calls = [r.get("turn_prob_calls", 0) for r in records if r.get("prob_trace")]
    return {"mean_turn_prob_calls": avg(calls), "prob_by_turn": rows}


def run_parallel(tasks, cases, run_case, emit):
    """케이스 i (0부터) 는 스레드 i % len(tasks) 가 진행한다 (고정 배정 → 배치 구성이 실행마다 같다).
    스레드마다 자기 task·호출기·로그 버퍼를 쓰고, 메인 스레드가 끝난 케이스를 순서대로 emit 한다."""
    import io
    import threading
    import hf_client
    n = len(tasks)
    done = {}
    cv = threading.Condition()

    def worker(w):
        task = tasks[w]
        hf_client.register_worker()
        try:
            for i in range(w, len(cases), n):
                lines, task.debug_fh = [], io.StringIO()
                rec = run_case(task, i + 1, cases[i], lines.append)
                with cv:
                    done[i] = (rec, lines, task.debug_fh.getvalue())
                    cv.notify_all()
        finally:
            hf_client.unregister_worker()

    threads = [threading.Thread(target=worker, args=(w,), name=f"uot-worker-{w:03d}", daemon=True)
               for w in range(n)]
    for t in threads:
        t.start()
    for i in range(len(cases)):
        with cv:
            while i not in done:
                if not threads[i % n].is_alive():
                    raise RuntimeError(f"케이스 {i + 1} 를 맡은 스레드가 비정상 종료했습니다")
                cv.wait(1.0)
            item = done.pop(i)
        emit(*item)


def main():
    args = parse_args()
    data_path = resolve_data_path(args.data)                 # 결과 폴더를 만들기 전에 파일부터 확인
    loaded = llm_client.load_env(args.env_file)
    model = args.model or os.getenv("UOT_MODEL") or llm_client.DEFAULT_MODEL
    effort = args.reasoning_effort if args.reasoning_effort is not None else os.getenv(
        "UOT_REASONING_EFFORT", llm_client.DEFAULT_REASONING_EFFORT)
    patient_model = args.patient_model or os.getenv("UOT_PATIENT_MODEL") or model

    import hf_client
    is_local = lambda m: args.backend == "hf" or (args.backend == "auto" and hf_client.is_local_model(m))
    model_tag = hf_client.short_name(model) if is_local(model) else model      # 폴더 이름에 '/' 가 들어가지 않게
    args.seed += max(args.test_turn_idx - 1, 0)               # 반복마다 다른 seed
    # 결과 폴더: <모델>/uot/uot_<데이터>_<flow>_<Ω>_<answer_type>_[inclNR_]<모델>[_t<반복>]_<시각>
    tag = "mock" if args.mock else model_tag
    exp = args.exp_name or (f"{folder_tag(tag)}/uot/"
                            f"uot_{data_tag(args.data)}_{args.flow}_{args.candidate_mode}_{args.answer_type}_"
                            f"{'inclNR_' if args.include_not_record else ''}{tag}")
    turn_tag = f"_t{args.test_turn_idx}" if args.test_turn_idx else ""
    run_dir = Path(args.out_dir) / f"{exp}{turn_tag}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_fh = open(run_dir / "run.log", "w", encoding="utf-8")
    debug_fh = open(run_dir / "uot_debug.log", "w", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    if args.n_parallel < 1:
        raise SystemExit("--n_parallel 은 1 이상이어야 합니다")
    clients = []                                                 # 통계 합산용 (스레드마다 호출기가 따로 있다)

    if args.mock:
        from mock_llm import MockLLM

        def make_clients():
            c = MockLLM()
            clients.append(c)
            return c, c
    else:
        def mk(m):
            if is_local(m):                                      # 로컬 모델: UoT 는 chat() 만 쓰므로 HFChatClient 를 그대로 쓴다
                shared = hf_client.get_shared_model(m, args.device, args.dtype, args.trust_remote_code,
                                                    args.attn_implementation)
                return hf_client.HFChatClient(shared, temperature=args.temperature,
                                              max_calls_per_case=args.max_calls_per_case, cache_greedy=True)
            return llm_client.LLMClient(model=m, reasoning_effort=effort, temperature=args.temperature,
                                        max_calls_per_case=args.max_calls_per_case)

        def make_clients():
            llm = mk(model)
            patient = llm if patient_model == model else mk(patient_model)
            clients.extend({id(c): c for c in (llm, patient)}.values())
            return llm, patient
    llm, patient = make_clients()
    local_models = {id(c.shared): c.shared for c in (llm, patient) if hasattr(c, "shared")}
    if not args.mock:
        api_clients = [c for c in (llm, patient) if isinstance(c, llm_client.LLMClient)]
        if api_clients:
            log(f"[env] {args.env_file}: {'loaded ' + str(sorted(loaded)) if loaded else '없음/비어 있음'} | "
                f"OPENAI_API_KEY: {'****' + api_clients[0].api_key[-4:] if api_clients[0].api_key else 'MISSING'}")
            _ = api_clients[0].client                            # 키/패키지 문제를 시작할 때 바로 알림
        if local_models:
            try:
                import transformers
            except ImportError:
                raise SystemExit("로컬 모델에는 torch 와 transformers 가 필요합니다:  pip install -r requirements.txt")
            transformers.set_seed(args.seed)
            for shared in local_models.values():                 # 케이스를 시작하기 전에 모델부터 올린다
                shared.load()
                log(f"[hf] {shared.name} | device={shared.device} | transformers {transformers.__version__}")
                if args.n_parallel > 1:
                    shared.enable_batching(args.n_parallel)
                    log(f"[hf] 배치 생성: 케이스 {args.n_parallel}개를 동시에 진행하고 생성 요청을 최대 "
                        f"{args.n_parallel}개씩 묶어 디코딩")

    import method                                                # 원본 uot 패키지 import + LLM 함수 교체
    import uot_bridge as B
    task = B.MedQAUoTTask(args, llm, patient, debug_fh=debug_fh)
    cases = load_cases(str(data_path), args.limit, args.ids)
    log(f"[data] {data_path}")
    log(f"[run] {exp} | model={llm.model} reasoning_effort={effort or '-'} patient={patient.model} | "
        f"cases={len(cases)} | flow={args.flow} Ω={args.candidate_mode} L={args.n_extend_layers} "
        f"K={args.n_potential_actions} max_turn={args.max_turn}"
        + (f" (UoT 는 {int(args.max_turn * method.UOT_PHASE) - 1}턴까지)" if args.flow == "original" else "")
        + f" tiebreak={not args.no_tiebreak} answer_type={args.answer_type}"
        + (" include_not_record=True" if args.include_not_record else "")
        + (f" n_parallel={args.n_parallel}" if args.n_parallel > 1 else "")
        + f" turn_probs={'off' if args.no_turn_probs else task.final_mode}")
    run_one = method.converse if args.flow == "original" else method.converse_medqa

    def run_case(task, i, case, log):
        log(f"\n=== [{i}/{len(cases)}] id={case['id']} | {case['initial_info']}")
        log(f"  question: {case['question']}")
        log(f"  options: {case['options']}  (target: {case['answer']})")
        try:
            return run_one(task, case, log)
        except (Exception, llm_client.BudgetExceeded) as e:      # 한 케이스 실패가 전체를 멈추지 않게
            log(f"  !! 실패: {type(e).__name__}: {e}")
            task.debug_fh.write(traceback.format_exc())
            return {"id": case["id"], "flow": args.flow, "target": case["answer"],
                    "error": f"{type(e).__name__}: {e}", "state": -1, "turn": args.max_turn,
                    "correct": False, "correct_dialogue_only": False, "n_questions": len(task.history),
                    "dialogue": [{"doctor": q, "patient": a} for q, a in task.history],
                    **method.prob_fields(task)}                  # 실패 전까지의 턴별 확률

    t0, records = time.time(), []
    with open(run_dir / "dialogues.jsonl", "w", encoding="utf-8") as out:
        def save(rec):
            records.append(rec)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()

        if args.n_parallel == 1 or len(cases) <= 1:
            for i, case in enumerate(cases, 1):
                save(run_case(task, i, case, log))
        else:
            B.use_per_thread_stdout()
            n = min(args.n_parallel, len(cases))
            tasks = [task] + [B.MedQAUoTTask(args, *make_clients()) for _ in range(n - 1)]

            def emit(rec, lines, debug_text):                    # 케이스 순서대로 run.log / uot_debug.log / jsonl 에 기록
                for line in lines:
                    log(line)
                debug_fh.write(debug_text)
                debug_fh.flush()
                save(rec)
            run_parallel(tasks, cases, run_case, emit)

    stats = {}
    for c in clients:
        for k, v in c.stats().items():
            stats[k] = stats.get(k, 0) + v
    batching = {s.name: s.batcher.stats() for s in local_models.values() if s.batcher is not None}
    summary = {"exp_name": exp, "run_dir": str(run_dir), "data_path": str(data_path), "model": llm.model, "patient_model": patient.model,
               "reasoning_effort": effort, **summarize(records, args.max_turn, args.flow),
               "llm": stats, **({"hf_batching": batching} if batching else {}),
               "elapsed_sec": round(time.time() - t0, 1), "args": vars(args)}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log("\n================ summary ================")
    skip = {"exp_name", "run_dir", "data_path", "model", "patient_model", "reasoning_effort", "args", "prob_by_turn"}
    for k, v in summary.items():
        if k not in skip:
            log(f"{k:>26}: {v}")
    if summary.get("prob_by_turn"):                              # 먼저 끝난 케이스는 마지막 턴 값을 유지
        rows = summary["prob_by_turn"]
        cols = [("gold_prob", "P(gold)"), ("accuracy", "acc"), ("gold_in_omega", "gold∈Ω"), ("omega_size", "|Ω|"),
                ("gold_prob_generated", "P_gen(gold)"), ("gold_prob_forced", "P_tf(gold)"),
                ("omega_gold_prob", "P_Ω(gold)")]
        cols = [(k, h) for k, h in cols if any(r.get(k) is not None for r in rows)]
        log("\n  턴별 정답 확률 (그 턴의 후보군 Ω 기준"
            + (", open: 답 문자열 확률. P_gen = 생성된 답이 정답일 때 그 확률, P_tf = 정답 명칭의 teacher forcing 확률)"
               if args.candidate_mode == "open" else ")"))
        log(f"  {'turn':>4} {'active':>6} " + " ".join(f"{h:>11}" for _, h in cols))
        fmt = lambda v: "-" if v is None else f"{v:.4g}"
        for row in rows:
            log(f"  {row['turn']:>4} {row['n_active']:>6} " + " ".join(f"{fmt(row.get(k)):>11}" for k, _ in cols))
    log(f"결과 폴더: {run_dir}")
    log_fh.close()
    debug_fh.close()


if __name__ == "__main__":
    main()
