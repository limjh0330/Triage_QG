#!/usr/bin/env python
"""C-IP(Conformal Information Pursuit, NeurIPS 2025) 를 VoA(run_voa_medqa.py)의 비교 기준(baseline)으로 돌리는 실행기.

    cd Triage-QG/sample_test
    python make_medqa_train.py                                # (한 번만) D_est 로 쓸 dataset/medqa_train.jsonl 생성
    python run_cip_medqa.py --calibrate_only                  # (선택) τ_k 만 먼저 구해 둔다. 생략하면 test 앞에서 자동으로 구한다
    python run_cip_medqa.py                                   # llama-3.1-8b, test=medqa_test, est=medqa_train, cal=medqa_dev
    python run_cip_medqa.py --model qwen2.5-7b --limit 30
    python run_cip_medqa.py --patient_model gpt-6-luna         # 환자(query answerer)만 API 모델로
    python run_cip_medqa.py --est_resample case --reuse_query_answers   # est 환자 응답 생성을 줄여 빠르게 (아래 '비용')
    python run_cip_medqa.py --mock --limit 6 --est_limit 60 --cal_limit 60   # GPU·API 없이 코드 경로만 점검
    python run_cip_medqa.py --resume results/cip_<...>        # 중단된 실행을 이어서 (끝난 케이스는 건너뜀)

데이터 (세 역할을 서로 다른 파일로 둔다. 3-fold 로 나누지 않는다)
  D_test  --data      medqa_test  (dataset/medqa_test_convo.jsonl)  VoA 와 같은 테스트 케이스
  D_cal   --cal_data  medqa_dev   (dataset/medqa_dev_convo.jsonl)   길이별 임계값 τ_k 보정
  D_est   --est_data  medqa_train (dataset/medqa_train.jsonl)       후보 질문에 예상 응답을 낼 sample patient 를 뽑는 곳

C-IP 공식 코드(Conformal-IP-master/src/mediq)를 모듈로 불러 질문 후보 생성·질문 선택·엔트로피 상한·분위수 계산을 그대로 쓴다.

한 테스트 케이스의 흐름 (mediq_conformal.MediQ.run_one_sample 과 같은 순서)
  0. 질문 후보 Q = 환자 기록(atomic facts)의 사실마다 만든 질문 하나씩         mediq_convert.MediQ.run_one_sample
  1. context[0] + question + 선택지로 시작한다. 매 턴 predictor 의 사후확률 P(Y | 기록) 을 구한다
  2. 후보 질문마다 est 그룹에서 뽑은 환자 12명의 응답을 생성하고(do_sample, temperature 0.5), 그 응답을 기록에 더했을 때의
     예측 집합 크기로 엔트로피 상한을 추정해 가장 작은 질문을 고른다         mediq_conformal.MediQ.get_next_query / estimate_entropy
       예측 집합 C_k = {y : P(y | 기록) >= τ_k},  τ_k = 기록 길이 k 에서 cal 그룹으로 보정한 값   utils.compute_upper_bound_formula
     같은 추정에서 나온 경험적 엔트로피(IP 기준)도 함께 기록해 두 기준의 선택이 같았는지 본다
  3. 고른 질문에 테스트 환자가 기록을 보고 run_voa_medqa.py 처럼 --answer_type 에 따라 문장으로 답한다
     (mean_tf: Yes, ... / No, ... / 'No, that is not in my record.',  tf: Yes, ... / No ...)   mediq_conformal.MediQ.get_query_answer
     est 환자(2번)도 같은 환자 프롬프트로 자기 기록을 보고 답한다 (est / test 의 응답 형식이 같아야 추정이 맞는다)
  4. 질문 후보가 떨어지거나 max_turn(= n_iterations) 번 물으면 끝. 최종 답 = 마지막 사후확률의 argmax (논문 Algorithm 4)
  보정 τ_k: test 실험 이전에 미리, 길이 k 마다 cal 그룹에서 200건을 복원추출하고, 각 건의 context k 개(복원추출)를 기록으로 주어
           정답 라벨의 점수 -P(정답) 의 (1-alpha) 분위수를 구한다   mediq_conformal_thresholds.MediQCalibration.compute_threshold_for_length_k
           결과는 results/cip_thresholds/ 에 두고 같은 설정의 다음 실행에서 다시 쓴다 (--calibrate_only 로 이 단계만 돌릴 수 있다)

분위수와 conformal prediction (Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction ...")
  점수 s_i = -P(정답_i | 기록_i) (논문의 1 - f(X_i)_{Y_i} 와 상수 1 차이), q̂ = 점수 n 개 중 ⌈(n+1)(1-alpha)⌉ 번째로 작은 값,
  C(X) = {y : f(X)_y >= τ}, τ = -q̂.  →  P(Y_test ∈ C(X_test)) >= 1 - alpha (보정·테스트 점수가 교환 가능할 때).
  C-IP 공식 코드는 np.quantile(scores, 1-alpha, method='higher') 를 쓴다. (1-alpha)·n 이 정수이면 (기본 n=200 에서 모든 alpha)
  이 값은 ⌈(n+1)(1-alpha)⌉ 번째 값과 정확히 같다. 두 값을 모두 저장하고 --quantile 로 고른다 (기본 cip = 공식 코드 값).

확률 (C-IP 방식): assistant 턴을 {"answer": " 로 시작시키고 다음 토큰의 전체 어휘 logit 중 선택지 글자 토큰만 softmax.
  전체 logit 이 필요해 predictor(--model)는 로컬 모델만 된다. 환자(--patient_model)는 API 모델도 된다.
프롬프트: predictor 는 voa_prompts.py 의 cip_predictor_* (C-IP 공식 프롬프트를 옮긴 것, VoA 의 logit 방식과 같은 프롬프트).
  대화 기록은 VoA 와 같이 "Doctor's Question: ... / Patient's Answer: ..." 로 적는다 (환자가 Yes/No 로 답하므로 질문이 있어야 뜻이 통한다).
  보정에 쓰는 기록(context 문장)은 질문이 없으므로 공식 코드처럼 "Patient's Fact: ..." 줄로 적는다.
  질문 후보 생성(QUESTION_TO_FACT)은 C-IP 의 prompts.py, 환자 응답은 medqa_prompts.simulator_prologue(_tf) (VoA 와 같음).

원본 코드에서 바꾼 곳: 원본 파일은 고치지 않고, 모델·데이터에 묶인 메서드만 하위 클래스에서 덮어쓴다
  setup_models        모델을 따로 올리지 않는다 (hf_client / llm_client 호출기를 쓴다)
  compute_posteriors  Llama-3.1 전용으로 적힌 부분(모델 id 검사, 끝 10글자 자르기, 토큰 id 32~35, .to('cuda'))을
                      hf_client.class_token_probs 로 일반화. 계산은 같다 (prefill 뒤 첫 토큰 logit → 선택지 토큰 softmax).
                      원본은 매 턴 400 토큰짜리 설명도 생성해 기록만 하는데(답은 사후확률 argmax) 결과에 쓰이지 않아 생략한다
  sample_data / sample_cal_data   CSV 문자열을 eval 하던 부분 → 케이스 dict. 정답 라벨을 A~D 고정 대신 선택지 순서로
  get_query_answer    원본의 3인칭 사실 문장 응답(QUERY_ANSWERER, temperature 0.7) → VoA 의 환자 프롬프트(--answer_type).
                      est 환자는 --est_temperature(0.5) 로 표본 추출, 테스트 환자는 --patient_temperature(0, VoA 기본)
  sample_length_k_history   원본은 zip(queries, query_answers) 때문에 사실 수가 k 보다 적은 케이스의 기록이 k 보다 짧아진다.
                      여기서는 항상 k 개(복원추출)를 기록으로 준다. 난수를 쓰는 순서는 원본과 같다
  compute_upper_bound_formula     estimate_entropy 가 label_sizes=4 로 고정해 부르는 것을 선택지 수로 바꿔 원본 함수를 부른다.
                                  CUDA 가 없으면 원본 안의 .cuda() 를 그대로 통과시킨다
  난수                원본은 실행마다 seed 를 한 번 정한다. 여기서는 케이스마다 (seed, id) 로 다시 정해 --limit / --resume 과
                      무관하게 같은 케이스는 같은 결과가 나오게 한다
  k = 0               원본은 τ_1.. 만 구한다. 질문 전(k=0) 예측 집합의 포함률도 보려고 τ_0 을 같은 방식으로 더 구한다 (질문 선택에는 안 쓰임)

결과 (results/<exp>_<시각>/): run.log, dialogues.jsonl (케이스마다 한 줄), summary.json, config.json, thresholds.json (쓴 τ 의 사본),
  cip_debug.log (C-IP 코드가 print 하는 후보별 추정치). 질문 후보는 results/cip_query_bank/, τ 는 results/cip_thresholds/ 에 쌓아 다시 쓴다.
비용: 테스트 케이스 하나에 (턴마다 남은 후보 수의 합) × n_ent_samples 번의 est 환자 응답 생성과 같은 수의 사후확률 계산이 든다
  (사실 8개·8턴이면 36 × 12 = 432번씩). --est_resample case 는 est 환자 12명을 케이스마다 한 번만 뽑고(원본은 턴마다 다시 뽑음),
  --reuse_query_answers 와 함께 쓰면 같은 (est 환자, 질문) 응답을 다시 써서 응답 생성이 (사실 수) × 12 번으로 준다.
"""
from __future__ import annotations

import os

os.environ.setdefault("TQDM_DISABLE", "1")        # C-IP 코드 안의 tqdm 진행 막대를 끈다 (보려면 빈 값: TQDM_DISABLE= python ...)

import argparse                                                # noqa: E402
import contextlib                                              # noqa: E402
import json                                                    # noqa: E402
import math                                                    # noqa: E402
import sys                                                     # noqa: E402
import time                                                    # noqa: E402
import traceback                                               # noqa: E402
import zlib                                                    # noqa: E402
from collections import Counter                                # noqa: E402
from datetime import datetime                                  # noqa: E402
from pathlib import Path                                       # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import llm_client                                              # noqa: E402
import medqa_prompts as MP                                     # noqa: E402
import voa_method as V                                         # noqa: E402
import voa_prompts as P                                        # noqa: E402
from medqa_data import DATA_ROOT, data_tag, folder_tag, load_cases, resolve_data_path   # noqa: E402

CIP_DIR = HERE.parent / "Conformal-IP-master" / "src" / "mediq"
ALPHAS = (0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45)   # scripts/mediq/mediq_conformal_thresholds_*.sh
FACT_ITEM = "Patient's Fact: {a}\n"                # 질문 없는 기록 한 줄 (C-IP utils.format_predictor_messages 와 같은 표기)
CAL_KEYS = ("cal_data", "model", "cal_history", "n_cal_samples", "max_turn", "seed", "n_cal_cases")   # 같아야 τ 를 다시 쓴다
CONFIG_KEYS = ("data", "ids", "est_data", "n_est_cases", "cal_data", "model", "patient_model", "mock", "alpha", "quantile",
               "n_ent_samples", "est_temperature", "est_resample", "reuse_query_answers", "n_cal_samples", "cal_history",
               "max_turn", "seed", "answer_type", "patient_sources", "patient_temperature")   # --resume 할 때 같아야 하는 설정


def parse_args():
    ap = argparse.ArgumentParser(description="Conformal Information Pursuit (C-IP) baseline on MedQA convo data")
    g = ap.add_argument_group("data / output")
    g.add_argument("--data", default="medqa_test",
                   help=f"D_test. 데이터 짧은 이름(python medqa_data.py 로 목록) 또는 파일 경로. 상대 경로는 {DATA_ROOT} 기준")
    g.add_argument("--est_data", default="medqa_train",
                   help="D_est: 후보 질문에 예상 응답을 낼 sample patient 를 뽑는 데이터 (python make_medqa_train.py 로 만든다)")
    g.add_argument("--cal_data", default="medqa_dev", help="D_cal: 길이별 임계값 τ_k 를 보정하는 데이터")
    g.add_argument("--limit", type=int, default=None, help="D_test 의 앞에서 N건만")
    g.add_argument("--ids", nargs="*", default=None, help="D_test 에서 이 id 만 실행")
    g.add_argument("--est_limit", type=int, default=None, help="D_est 의 앞에서 N건만 (점검용)")
    g.add_argument("--cal_limit", type=int, default=None, help="D_cal 의 앞에서 N건만 (점검용)")
    g.add_argument("--out_dir", default=str(HERE / "results"))
    g.add_argument("--exp_name", default=None)
    g.add_argument("--env_file", default=str(HERE / ".env"))
    g.add_argument("--cip_dir", default=str(CIP_DIR), help="Conformal-IP-master/src/mediq 경로")
    g.add_argument("--resume", default=None, metavar="RUN_DIR",
                   help="중단된 실행 폴더를 이어서 돈다 (같은 설정이어야 함. 끝난 케이스는 건너뛰고 실패한 케이스는 다시 돈다)")

    g = ap.add_argument_group("model")
    g.add_argument("--model", default="llama-3.1-8b",
                   help="predictor(사후확률) + 질문 후보 생성 모델. 전체 어휘 logit 이 필요해 로컬 모델만: 별칭(llama-3.1-8b, "
                        "qwen2.5-7b, phi-3-small, qwen3.5-9b), Hugging Face id(org/name) 또는 모델 폴더. 기본은 논문 본문 모델")
    g.add_argument("--patient_model", default=None,
                   help="환자(query answerer) 모델. est 환자와 테스트 환자가 함께 쓴다. 기본은 --model 과 같음. API 모델도 가능")
    g.add_argument("--reasoning_effort", default=None, help="API 환자 모델: 기본 UOT_REASONING_EFFORT 또는 none")
    g.add_argument("--backend", choices=["auto", "api", "hf"], default="auto",
                   help="auto: 모델 이름이 별칭·org/name·폴더이면 로컬(hf), 아니면 API")
    g.add_argument("--device", default=None, help="로컬 모델: cuda, cuda:0, mps, cpu, auto. 기본은 cuda > mps > cpu")
    g.add_argument("--dtype", default=None, help="로컬 모델: bfloat16, float16, float32. 기본은 cuda 에서 bfloat16")
    g.add_argument("--trust_remote_code", action="store_true", help="로컬 모델: Phi-3-small 에 필요")
    g.add_argument("--attn_implementation", default=None, help="로컬 모델: 예) flash_attention_2, eager")
    g.add_argument("--seed", type=int, default=0, help="C-IP 의 seed (원본 스크립트 기본 0). 케이스마다 (seed, id) 로 다시 정한다")
    g.add_argument("--test_turn_idx", type=int, default=0,
                   help="같은 설정을 여러 번 반복할 때 몇 번째 반복인지 (1부터. run_shell.sh 의 TEST_TURN 반복이 넘긴다). "
                        "결과 폴더 이름에 _t<번호> 가 붙고 seed 는 --seed + (번호 - 1) 이 된다. 0 이면 반복 표시 없음"
                        " (seed 가 달라지면 τ 보정도 그 seed 로 다시 한다)")
    g.add_argument("--max_calls_per_case", type=int, default=0, help="역할별 케이스당 호출 상한 (0 = 없음)")
    g.add_argument("--mock", action="store_true", help="가짜 LLM 으로 실행 (GPU·API 키 불필요. torch 는 필요)")

    g = ap.add_argument_group("C-IP 질문 선택 (기본값 = 논문 / scripts/mediq/*.sh, est 온도만 0.5)")
    g.add_argument("--alpha", type=float, default=0.2,
                   help="원하는 coverage 가 1-alpha. 논문 본문: Internal Medicine·Pediatrics 0.2, Neurology 0.3")
    g.add_argument("--n_ent_samples", type=int, default=12, help="질문마다 엔트로피를 추정할 est 환자 수 (논문 G.6: 12)")
    g.add_argument("--est_temperature", type=float, default=0.5,
                   help="est 환자 응답을 표본 추출하는 temperature (do_sample). C-IP 공식 코드는 0.7")
    g.add_argument("--est_resample", choices=["turn", "case"], default="turn",
                   help="turn: 턴마다 est 환자를 새로 뽑는다 (원본) / case: 테스트 케이스마다 한 번만 뽑아 모든 턴에 쓴다")
    g.add_argument("--reuse_query_answers", action="store_true",
                   help="케이스 안에서 같은 (est 환자, 질문) 의 응답을 한 번만 생성해 다시 쓴다. 원본은 매번 새로 생성하므로 기본은 끔. "
                        "--est_resample case 와 함께 쓰면 est 응답 생성이 (사실 수) × n_ent_samples 번으로 준다")
    g.add_argument("--max_turn", "--n_iterations", dest="max_turn", type=int, default=10,
                   help="최대 질문 수 (원본 n_iterations, 스크립트 기본 10)")

    g = ap.add_argument_group("보정 (τ_k)")
    g.add_argument("--n_cal_samples", type=int, default=200, help="기록 길이마다 보정에 쓸 cal 표본 수 (논문 G.7: 200)")
    g.add_argument("--cal_history", choices=["context", "atomic_facts"], default="context",
                   help="보정 기록으로 줄 문장: context = context[1:] 의 문장 (context[0] 은 초기 정보로 이미 준다) / "
                        "atomic_facts = atomic_facts 의 사실 문장 (C-IP 공식 코드의 facts)")
    g.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS),
                   help="τ 를 구해 둘 alpha 목록 (--alpha 는 자동으로 포함)")
    g.add_argument("--quantile", choices=["cip", "conformal"], default="cip",
                   help="cip: 공식 코드의 np.quantile(scores, 1-alpha, 'higher') / conformal: ⌈(n+1)(1-alpha)⌉ 번째로 작은 점수 "
                        "(Angelopoulos & Bates). (1-alpha)·n_cal_samples 가 정수이면 두 값은 같다")
    g.add_argument("--thresholds", default=None, metavar="PATH",
                   help="τ 파일. 기본: <out_dir>/cip_thresholds/<cal>__<model>__<cal_history>_n<표본>_k<max_turn>_seed<seed>.json. "
                        "있으면 다시 쓰고 없으면 구해 저장한다")
    g.add_argument("--recalibrate", action="store_true", help="저장된 τ 가 있어도 다시 구한다")
    g.add_argument("--calibrate_only", action="store_true", help="τ 만 구하고 끝낸다 (test 는 돌리지 않음)")

    g = ap.add_argument_group("환자 (run_voa_medqa.py 와 같은 옵션)")
    g.add_argument("--answer_type", choices=["tf", "mean_tf"], default="mean_tf",
                   help="mean_tf: Yes, ... / No, ... / 기록에 없으면 'No, that is not in my record.' / tf: Yes, ... / No ...")
    g.add_argument("--patient_sources", nargs="+", choices=["facts_old", "atomic_facts", "context0"],
                   default=["facts_old"],
                   help="환자가 답할 때 보는 정보. facts_old 가 없는 데이터(medqa_test, medqa_train)는 atomic_facts, "
                        "그것도 없으면 context[1:] 을 쓴다 (medqa_data.normalize_record)")
    g.add_argument("--patient_temperature", type=float, default=0.0, help="테스트 환자의 temperature (VoA 기본 0)")
    args = ap.parse_args()
    args.alphas = sorted(set(args.alphas) | {args.alpha})
    return args


# ====================================================================== 프롬프트 / 환자
def cip_messages(init_info: str, question: str, options: dict, history) -> list:
    """predictor 메시지 (system + user). voa_method.cip_predictor_messages 와 같은 문자열을 만든다.
    history = [(질문, 응답)]. 질문이 None 인 항목(보정 기록의 context 문장)은 "Patient's Fact: ..." 로 적는다."""
    letters = list(options)
    if history:
        log = P.cip_history_head + "".join(P.cip_history_item.format(q=q, a=a) if q else FACT_ITEM.format(a=a)
                                           for q, a in history)
    else:
        log = P.cip_history_empty
    slash = "/".join(letters)
    option_lines = "\n".join(P.cip_option_line.format(letter=k, text=v) for k, v in options.items())
    return [
        {"role": "system", "content": P.cip_predictor_system_prompt.format(first=letters[0], last=letters[-1],
                                                                           letters=slash)},
        {"role": "user", "content": P.cip_predictor_prompt.format(init_info=init_info, history_lst=log,
                                                                  question=question, options=option_lines,
                                                                  letters=slash)},
    ]


def patient_record(case: dict, sources) -> list:
    """환자가 답할 때 보는 정보 (voa_method.VoATask.patient_facts 와 같은 규칙. 같은 문장은 한 번만)."""
    src = {"facts_old": case.get("facts_old") or [], "atomic_facts": case["facts"],
           "context0": [case["initial_info"]] if case["initial_info"] else []}
    out, seen = [], set()
    for name in sources:
        for f in src[name]:
            key = V._norm(f)
            if key and key not in seen:
                seen.add(key)
                out.append(f)
    return out


def patient_reply(client, record, question: str, answer_type: str, temperature: float, tag: str) -> str:
    """환자 응답 한 번 (voa_method.get_patient_response 와 같은 프롬프트·재요청 규칙). 기록이 비어 있으면 호출하지 않는다."""
    tf = answer_type == "tf"
    empty = "No." if tf else MP.NO_INFO_REPLY
    if not record:
        return empty
    facts = "\n".join(f"- {f}" for f in record)
    system = (MP.simulator_prologue_tf.format(facts=facts) if tf
              else MP.simulator_prologue.format(facts=facts, no_info_reply=MP.NO_INFO_REPLY))
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    ans = (client.chat(msgs, max_tokens=300, temperature=temperature, tag=tag) or "").strip()
    if ans and V.answer_label(ans, answer_type) == "other":           # Yes/No 로 시작하지 않으면 한 번 더 요청
        msgs += [{"role": "assistant", "content": ans}, {"role": "user", "content": MP.patient_format_reminder}]
        ans = (client.chat(msgs, max_tokens=300, temperature=temperature, tag=tag) or "").strip() or ans
    return " ".join((ans or empty).split())                           # 원본 get_query_answer 처럼 줄바꿈을 없앤다


# ====================================================================== C-IP 원본 모듈 불러오기 + 덮어쓰기
class TextPipeline:
    """C-IP 코드가 부르는 transformers pipeline('text-generation') 자리 (mediq_convert 의 사실 → 질문 변환).

    pipeline(messages, max_new_tokens=...) 로 불리면 호출기(hf_client / mock)의 chat 으로 보내고, pipeline 과 같은 모양
    [{'generated_text': messages + [assistant 응답]}] 을 돌려준다. do_sample 을 주지 않는 호출은 greedy 로 만든다."""

    def __init__(self, client, tag: str):
        self.client, self.tag = client, tag

    def __call__(self, messages, max_new_tokens: int = 256, do_sample: bool = False, temperature=None, **_):
        temp = (1.0 if temperature is None else float(temperature)) if do_sample else 0.0
        text = self.client.chat(list(messages), max_tokens=int(max_new_tokens), temperature=temp, tag=self.tag)
        return [{"generated_text": list(messages) + [{"role": "assistant", "content": (text or "").strip()}]}]


def import_cip(cip_dir: Path):
    """Conformal-IP-master/src/mediq 의 모듈을 고치지 않고 불러온다. 원본이 'import utils', 'import prompts' 로 서로를 부르므로
    그 폴더를 검색 경로 앞쪽에 넣는다."""
    cip_dir = cip_dir.expanduser().resolve()
    if not (cip_dir / "mediq_conformal.py").is_file():
        raise SystemExit(f"C-IP 코드를 찾지 못했습니다: {cip_dir}  (--cip_dir 로 Conformal-IP-master/src/mediq 경로를 주세요)")
    sys.path.insert(1, str(cip_dir))
    try:
        import mediq_conformal as CF
        import mediq_conformal_thresholds as CT
        import mediq_convert as CV
        import utils as U
    except ImportError as exc:
        raise SystemExit(f"C-IP 원본 모듈을 불러오지 못했습니다: {exc}\n"
                         "  pip install -r requirements.txt   (torch, transformers, datasets, pandas, tqdm 필요)") from exc
    if Path(U.__file__).resolve().parent != cip_dir:
        raise SystemExit(f"'utils' 가 C-IP 의 utils.py 가 아닌 {U.__file__} 로 불러와졌습니다")
    original = U.compute_upper_bound_formula

    def upper_bound(posteriors, labels, alpha, qhat, label_sizes):
        """estimate_entropy 가 부르는 utils.compute_upper_bound_formula 자리. 원본 함수를 그대로 부르되
        원본이 label_sizes=4 로 고정해 넘기는 값을 선택지 수(사후확률 열 수)로 바꾼다. 선택지가 4개이면 원본과 같다.
        CUDA 가 없으면(로컬 점검) 원본 안의 torch.tensor([0.]).cuda() 가 실패하므로 그 동안만 .cuda() 를 그대로 통과시킨다."""
        import torch
        n_classes = int(posteriors.shape[1])
        if torch.cuda.is_available():
            return original(posteriors, labels, alpha, qhat, label_sizes=n_classes)
        to_cuda = torch.Tensor.cuda
        torch.Tensor.cuda = lambda self, *a, **k: self
        try:
            return original(posteriors, labels, alpha, qhat, label_sizes=n_classes)
        finally:
            torch.Tensor.cuda = to_cuda

    CF.compute_upper_bound_formula = upper_bound          # mediq_conformal.MediQ.estimate_entropy 가 이 이름으로 부른다
    return CF, CT, CV, U


def make_classes(CF, CT, CV):
    """원본 클래스의 하위 클래스. 모델·데이터에 묶인 메서드만 덮어쓰고 나머지(질문 선택, 엔트로피 상한, 분위수)는 원본 그대로 쓴다."""
    import numpy as np
    import torch

    label_of = lambda c: list(c["options"]).index(c["answer_idx"])     # 라벨 = 선택지 순서에서 정답의 위치

    class Posteriors:
        """compute_posteriors (MediQ / MediQCalibration 공통). 반환 모양은 원본과 같다: (사후확률 [n, 선택지 수], 응답 목록)."""
        predictor = None
        last_outputs: list = []
        last_posteriors = None

        def compute_posteriors(self, histories, questions, options, init_infos, max_new_tokens=1):
            posteriors, outs = [], []
            for history, question, option, init_info in zip(histories, questions, options, init_infos):
                out = self.predictor.class_token_probs(cip_messages(init_info, question, option, history),
                                                       P.CIP_ANSWER_PREFILL, list(option), tag="cip_posterior",
                                                       meta={"n_history": len(history)})
                posteriors.append(torch.tensor([[out["probs"][k] for k in option]], dtype=torch.float32))
                outs.append(out)
            self.last_outputs = outs
            self.last_posteriors = torch.vstack(posteriors)
            return self.last_posteriors, [""] * len(outs)    # 원본은 max_new_tokens>1 이면 설명 문장을 생성해 기록만 한다 (생략)

    class Game(Posteriors, CF.MediQ):
        """mediq_conformal.MediQ: get_next_query / estimate_entropy / get_query_answers 는 원본 그대로."""

        def __init__(self, predictor, patient, est_cases, thresholds, args):
            self.predictor, self.patient = predictor, patient
            self.answer_type = args.answer_type
            self.patient_temperature, self.est_temperature = args.patient_temperature, args.est_temperature
            self.est_resample = args.est_resample
            self.answer_cache = {} if args.reuse_query_answers else None
            self._est_mode, self._case_idx, self.est_log = False, None, []
            super().__init__(predictor_model_id=predictor.model, querier_model_id=predictor.model,
                             query_answerer_model_id=patient.model, n_ent_samples=args.n_ent_samples,
                             n_iterations=args.max_turn, train_dataset=est_cases, thresholds=thresholds,
                             alpha=args.alpha, seed=args.seed)

        def setup_models(self):
            pass                                     # 모델은 호출기(predictor / patient)가 이미 들고 있다

        def start_case(self):
            self._case_idx, self.est_log = None, []
            if self.answer_cache is not None:
                self.answer_cache.clear()            # 질문은 케이스마다 달라 케이스 사이에는 다시 쓸 응답이 없다

        def sample_data(self, n_ent_samples):
            """est 환자 n 명 (복원추출). 원본과 같은 반환: (questions, options, facts, init_infos, labels).
            facts 자리에 그 환자가 답할 때 보는 기록(record)을 넣는다."""
            if self.est_resample == "case":
                if self._case_idx is None:
                    self._case_idx = np.random.choice(len(self.train_dataset), n_ent_samples, replace=True)
                idx = self._case_idx
            else:
                idx = np.random.choice(len(self.train_dataset), n_ent_samples, replace=True)
            rows = [self.train_dataset[int(i)] for i in idx]
            self.est_log.append([r["id"] for r in rows])
            return ([r["question"] for r in rows], [r["options"] for r in rows], [r["record"] for r in rows],
                    [r["initial_info"] for r in rows], [label_of(r) for r in rows])

        def get_query_answers(self, facts_lst, queries):
            self._est_mode = True                    # estimate_entropy 가 부른다: est 환자들의 응답
            try:
                return super().get_query_answers(facts_lst, queries)
            finally:
                self._est_mode = False

        def get_query_answer(self, facts, query):
            """환자 응답 (--answer_type). est 환자: est_temperature 로 표본 추출 / 테스트 환자: patient_temperature."""
            if not self._est_mode:
                return patient_reply(self.patient, facts, query, self.answer_type, self.patient_temperature, "cip_answer")
            key = (tuple(facts), query)
            if self.answer_cache is not None and key in self.answer_cache:
                return self.answer_cache[key]
            ans = patient_reply(self.patient, facts, query, self.answer_type, self.est_temperature, "cip_est_answer")
            if self.answer_cache is not None:
                self.answer_cache[key] = ans
            return ans

    class Calibration(Posteriors, CT.MediQCalibration):
        """mediq_conformal_thresholds.MediQCalibration: compute_threshold_for_length_k (점수·분위수) 는 원본 그대로."""

        def __init__(self, predictor, cal_cases, args):
            self.predictor, self.last_labels = predictor, []
            super().__init__(predictor_model_id=predictor.model, query_answerer_model_id=predictor.model,
                             n_iterations=args.max_turn, n_cal_samples=args.n_cal_samples, cal_dataset=cal_cases,
                             seed=args.seed)

        def setup_models(self):
            pass                                     # 보정에는 텍스트 생성이 없다 (기록 = context 문장 그대로)

        def sample_cal_data(self, n_cal_samples):
            idx = np.random.choice(len(self.cal_dataset), n_cal_samples, replace=True)
            rows = [self.cal_dataset[int(i)] for i in idx]
            self.last_labels = [label_of(r) for r in rows]
            return ([r["question"] for r in rows], [r["options"] for r in rows], [r["pool"] for r in rows],
                    [r["initial_info"] for r in rows], self.last_labels, [None] * len(rows))

        def sample_length_k_history(self, n_cal_samples, n_queries_to_sample):
            """cal 케이스 n 건(복원추출)마다 기록 문장 k 개(복원추출) → 길이 k 의 기록.
            원본은 zip(queries, query_answers) 로 묶어 문장 수가 k 보다 적은 케이스의 기록이 k 보다 짧아진다. 여기서는 항상 k 개."""
            questions, options, pools, init_infos, labels, _ = self.sample_cal_data(n_cal_samples)
            histories = []
            for pool in pools:
                idx = np.random.choice(len(pool), n_queries_to_sample, replace=True)
                histories.append([(None, pool[int(i)]) for i in idx])
            return histories, questions, options, pools, init_infos, labels

    class Converter(CV.MediQ):
        """mediq_convert.MediQ: generate_question / run_one_sample 은 원본 그대로."""

        def __init__(self, client, seed):
            self.client = client
            super().__init__(predictor_model_id=client.model, seed=seed)

        def setup_models(self):
            self.predictor_pipeline = TextPipeline(self.client, "cip_convert")

    return Game, Calibration, Converter


# ====================================================================== 모델
def make_clients(args, patient_name: str, log):
    loaded = llm_client.load_env(args.env_file)
    if args.mock:
        from mock_llm import CIPMockLLM
        mock = CIPMockLLM()
        return mock, mock, {"predictor": "mock", "patient": "mock"}
    import hf_client
    is_local = lambda m: args.backend == "hf" or (args.backend == "auto" and hf_client.is_local_model(m))
    effort = args.reasoning_effort if args.reasoning_effort is not None else os.getenv(
        "UOT_REASONING_EFFORT", llm_client.DEFAULT_REASONING_EFFORT)

    def mk(name, temperature):
        if is_local(name):                           # 같은 모델 id 면 한 벌만 올려 역할끼리 공유 (C-IP 와 같음)
            shared = hf_client.get_shared_model(name, args.device, args.dtype, args.trust_remote_code,
                                                args.attn_implementation)
            return hf_client.HFChatClient(shared, temperature=temperature, max_calls_per_case=args.max_calls_per_case)
        return llm_client.LLMClient(model=name, reasoning_effort=effort, temperature=temperature,
                                    max_calls_per_case=args.max_calls_per_case)

    predictor = mk(args.model, 0.0)
    patient = mk(patient_name, args.patient_temperature)   # 실제 온도는 호출마다 준다 (est 0.5 / 테스트 환자 0)
    if isinstance(patient, llm_client.LLMClient):
        log(f"[env] {args.env_file}: {'loaded ' + str(sorted(loaded)) if loaded else '없음/비어 있음'} | "
            f"OPENAI_API_KEY: {'****' + patient.api_key[-4:] if patient.api_key else 'MISSING'}")
        _ = patient.client                           # 키/패키지 문제를 시작할 때 바로 알림
    import transformers
    for shared in {id(c.shared): c.shared for c in (predictor, patient) if hasattr(c, "shared")}.values():
        shared.load()                                # 케이스를 시작하기 전에 모델부터 올린다
        log(f"[hf] {shared.name} | device={shared.device} | transformers {transformers.__version__}")
    return predictor, patient, {"predictor": "hf", "patient": getattr(patient, "backend", "api")}


# ====================================================================== 준비 단계 1: 보정 (τ_k)
def conformal_qhat(scores, alpha: float) -> float:
    """⌈(n+1)(1-alpha)⌉ 번째로 작은 점수 (Angelopoulos & Bates 의 q̂). 그 순위가 n 을 넘으면 모든 라벨을 넣는 0 (τ = 0)."""
    n = len(scores)
    rank = math.ceil(round((n + 1) * (1 - alpha), 9))
    return float(sorted(scores)[rank - 1]) if rank <= n else 0.0


def cip_qhat(scores, alpha: float) -> float:
    """C-IP 공식 코드(compute_threshold_for_length_k)와 같은 식. 저장된 점수에서 새 alpha 의 τ 를 구할 때만 쓴다."""
    import numpy as np
    return float(np.quantile(np.asarray(scores, dtype=np.float32), 1 - alpha, method="higher"))


def calibrate(Calibration, predictor, cal_cases, args, meta: dict, log) -> dict:
    """D_cal 로 길이별 τ 를 구한다 (mediq_conformal_thresholds.py 의 main 과 같은 순서, k = 0 을 더함).
    thresholds[k][alpha] = qhat (= -τ) 는 원본 함수가 계산한 값 그대로다."""
    t0 = time.time()
    cal = Calibration(predictor, cal_cases, args)    # 원본 __init__ 이 set_seed(seed) 를 한다
    predictor.start_case()
    out = {"meta": meta, "thresholds": {}, "thresholds_conformal": {}, "cal": {}}
    for k in range(0, args.max_turn + 1):
        qhats = cal.compute_threshold_for_length_k(args.n_cal_samples, k, args.alphas)     # 원본: 점수 → 분위수
        post, labels = cal.last_posteriors, cal.last_labels
        gold = [float(post[i, y]) for i, y in enumerate(labels)]
        scores = [-p for p in gold]
        out["thresholds"][str(k)] = {str(a): float(q) for a, q in qhats.items()}
        out["thresholds_conformal"][str(k)] = {str(a): conformal_qhat(scores, a) for a in args.alphas}
        out["cal"][str(k)] = {"gold_probs": gold,      # 표본마다 P(정답 | 길이 k 기록). 다른 alpha 의 τ 를 여기서 다시 구할 수 있다
                              "accuracy": V._r(sum(int(post[i].argmax()) == y for i, y in enumerate(labels)) / len(labels)),
                              "mean_gold_prob": V._r(sum(gold) / len(gold))}
        log(f"[calibrate] k={k:>2}: τ(alpha={args.alpha}) = {-qhats[args.alpha]:.4f} | cal 정답률 "
            f"{out['cal'][str(k)]['accuracy']:.3f} | 정답 확률 평균 {out['cal'][str(k)]['mean_gold_prob']:.3f} "
            f"({time.time() - t0:.0f}s)")
    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    return out


def load_thresholds(path: Path, meta: dict, args, log):
    """저장된 τ 파일을 읽는다. 설정이 다르면 멈추고, 없는 alpha 는 저장된 점수에서 같은 식으로 구해 더한다."""
    data = json.loads(path.read_text(encoding="utf-8"))
    diff = [k for k in CAL_KEYS if data.get("meta", {}).get(k) != meta[k]]
    if diff:
        raise SystemExit(f"저장된 τ 가 지금 설정과 다릅니다 ({', '.join(diff)}): {path}\n"
                         "  --recalibrate 로 다시 구하거나 --thresholds 로 다른 파일을 지정하세요")
    added = False
    for k, by_alpha in data["thresholds"].items():
        scores = [-p for p in data["cal"][k]["gold_probs"]]
        for a in args.alphas:
            if str(a) not in by_alpha:
                by_alpha[str(a)] = cip_qhat(scores, a)
                data["thresholds_conformal"][k][str(a)] = conformal_qhat(scores, a)
                added = True
    if added:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[calibrate] 저장된 τ 사용: {path}")
    return data


def report_thresholds(data: dict, args, log) -> dict:
    """쓸 τ 를 고르고(--quantile) 두 분위수 정의가 다른 곳을 알린다. 반환: 원본 코드가 읽는 모양 {k: {alpha: qhat}}."""
    a = str(args.alpha)
    cip, conf = data["thresholds"], data["thresholds_conformal"]
    differ = [k for k in cip if abs(cip[k][a] - conf[k][a]) > 1e-9]
    if differ:
        log(f"[calibrate] 주의: (1-alpha)·n 이 정수가 아니어서 k={','.join(differ)} 에서 공식 코드의 분위수와 "
            f"⌈(n+1)(1-alpha)⌉ 번째 값이 다릅니다. --quantile {args.quantile} 값을 씁니다")
    use = cip if args.quantile == "cip" else conf
    log(f"[calibrate] τ_k (alpha={args.alpha}, quantile={args.quantile}): "
        + " ".join(f"k{k}={-use[k][a]:.3f}" for k in sorted(use, key=int)))
    probs = data["cal"]
    cover = " ".join(f"k{k}={sum(p >= -use[k][a] for p in probs[k]['gold_probs']) / len(probs[k]['gold_probs']):.3f}"
                     for k in sorted(use, key=int))
    log(f"[calibrate] cal 표본에서 정답이 예측 집합에 든 비율 (목표 >= {1 - args.alpha:.2f}): {cover}")
    return use


# ====================================================================== 준비 단계 2: 질문 후보
def build_query_bank(cases, converter, client, path: Path, log, dbg) -> None:
    """mediq_convert.py 와 같은 단계: 케이스마다 기록의 사실 하나당 질문 하나를 만든다 (case['queries']).
    결과는 path 에 쌓아 두고 다음 실행에서 다시 쓴다 (같은 데이터·같은 모델이면 다시 만들지 않음)."""
    bank = {}
    if path.is_file():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    bank[str(row["id"])] = row
    t0, made = time.time(), 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as out:
        for i, c in enumerate(cases, 1):
            row = bank.get(str(c["id"]))
            if row is None or row.get("facts") != c["facts"]:
                client.start_case()
                with contextlib.redirect_stdout(dbg):
                    res = converter.run_one_sample({"facts": repr(c["facts"])})     # 원본은 CSV 의 facts 문자열을 eval 한다
                row = {"id": c["id"], "facts": res["facts"], "questions": res["questions"]}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                bank[str(c["id"])] = row
                made += 1
                if made % 50 == 0:
                    log(f"[convert] {i}/{len(cases)} ({time.time() - t0:.0f}s)")
            c["queries"] = list(row["questions"])
    log(f"[convert] 질문 후보: 저장된 것 {len(cases) - made}건, 새로 만든 것 {made}건 ({time.time() - t0:.0f}s) → {path}")


def case_seed(seed: int, case_id) -> int:
    return (int(seed) * 1_000_003 + zlib.crc32(str(case_id).encode("utf-8"))) % (2 ** 31)


# ====================================================================== 한 케이스
def conf_from(out: dict, letters) -> dict:
    """class_token_probs 결과 → voa_method._conf_record 가 받는 모양 (예상 정답 = 사후확률 argmax, 동률이면 앞 선택지)."""
    probs = {k: float(out["probs"][k]) for k in letters}
    pred = max(letters, key=lambda k: probs[k])
    return {"mode": "logit", "pred": pred, "confidence": probs[pred], "entropy": V.compute_entropy(probs),
            "probs": probs, "option_conf": dict(probs), "option_mass": out.get("mass"), "missing": [],
            "class_logits": out.get("logits"), "class_ranks": out.get("ranks")}


def converse_cip(game, case: dict, record: list, thresholds: dict, args, U, log, dbg) -> dict:
    """한 테스트 케이스. mediq_conformal.MediQ.run_one_sample 과 같은 순서로 돈다."""
    alpha = args.alpha
    gold, letters = case["answer_idx"], list(case["options"])
    question, options, init_info = case["question"], case["options"], case["initial_info"]
    queries = list(case["queries"])                  # get_next_query 가 고른 질문을 이 목록에서 뺀다 (원본과 같음)
    n_iterations = min(len(queries), game.n_iterations) + 1
    history, trace, turns = [], [], []
    for k in range(n_iterations):
        posterior, _ = game.compute_posteriors([history], [question], [options], [init_info], max_new_tokens=1)
        conf = conf_from(game.last_outputs[0], letters)
        step = dict(turn=k, **V._conf_record(conf, gold))
        if str(k) in thresholds:                     # 길이 k 의 예측 집합 (utils.compute_predict_sets: P(y) >= -qhat_k)
            in_set = U.compute_predict_sets(posterior, thresholds[str(k)][str(alpha)])[0].tolist()
            step["pred_set"] = [y for y, flag in zip(letters, in_set) if flag]
            step["gold_in_set"] = gold in step["pred_set"]
        trace.append(step)
        tail = (f"  |C|={len(step['pred_set'])} {'정답 포함' if step['gold_in_set'] else '정답 없음'}"
                if "pred_set" in step else "")
        log(f"  {'[0]' if k == 0 else '     →'} 예상 정답 {conf['pred']!r} (confidence {conf['confidence']:.3f})  "
            f"{V._fmt_conf(conf)}{tail}")
        if k == n_iterations - 1:
            break
        candidates = list(queries)
        with contextlib.redirect_stdout(dbg):        # 원본이 후보별 추정치를 print 한다
            query, bound, _, bounds, emps = game.get_next_query(history, queries)
        answer = game.get_query_answer(record, query)                 # 테스트 환자의 응답
        label = V.answer_label(answer, args.answer_type)
        cip_i = min(range(len(bounds)), key=bounds.__getitem__)     # torch.argmin 과 같이 동률이면 앞
        ip_i = min(range(len(emps)), key=emps.__getitem__)
        n_tied = sum(abs(b - bounds[cip_i]) < 1e-9 for b in bounds)  # 상한이 최솟값과 같은 후보 수 (1 이면 동률 없음)
        turns.append({
            "turn": k + 1, "n_candidates": len(candidates), "est_ids": game.est_log[-1] if game.est_log else [],
            "candidates": [{"question": q, "entropy_bound": V._r(b), "entropy_emp": V._r(e)}
                           for q, b, e in zip(candidates, bounds, emps)],
            "selected": {"question": query, "answer": answer, "label": label, "entropy_bound": V._r(bound),
                         "entropy_emp": V._r(emps[cip_i]), "n_tied": n_tied,
                         "ip_choice": candidates[ip_i], "ip_agrees": ip_i == cip_i},
        })
        history.append((query, answer))
        log(f"  [{k + 1}] 후보 {len(candidates)}개 → 상한 {bound:.3f} (최솟값 동률 {n_tied}개, IP 기준 {emps[cip_i]:.3f}, "
            f"{'IP 도 같은 질문' if ip_i == cip_i else 'IP 는 다른 질문'})")
        log(f"        Q: {query}")
        log(f"        A: {answer}  [{label}]")

    if not case["queries"]:
        stop = "no_queries"
    elif len(history) >= game.n_iterations:
        stop = "max_turn"
    else:
        stop = "queries_exhausted"                   # 사실(질문 후보)이 max_turn 보다 적음
    selected = [dict(turn=t["turn"], **t["selected"],
                     answer_changed=trace[t["turn"]]["pred"] != trace[t["turn"] - 1]["pred"]) for t in turns]
    labels = Counter(s["label"] for s in selected)
    masses = [s["option_mass"] for s in trace if s.get("option_mass") is not None]
    prediction = trace[-1]["pred"]
    rec = {
        "method": "conformal_ip", "alpha": alpha, "n_ent_samples": game.n_ent_samples, "max_turn": game.n_iterations,
        "answer_type": args.answer_type,
        "initial_info": init_info, "question": question, "options": options, "answer_idx": gold, "target": case["answer"],
        "queries": list(case["queries"]),
        "turns": turns, "selected_qa": selected, "confidence_trace": trace,
        "stop_reason": stop, "n_turns": len(turns), "n_selected": len(history), "n_patient_questions": len(history),
        "n_yes": labels["yes"], "n_no": labels["no"], "n_not_recorded": labels["not_recorded"], "n_other": labels["other"],
        # 최종 답 = 마지막 기록에서 predictor 사후확률의 argmax (논문 Algorithm 4 의 ŷ)
        "prediction": prediction, "correct": prediction == gold,
        "n_answer_changes": sum(s["answer_changed"] for s in selected),
        "ip_agreement": (sum(s["ip_agrees"] for s in selected) / len(selected)) if selected else None,
        "initial_confidence": trace[0]["confidence"], "final_confidence": trace[-1]["confidence"],
        "initial_gold_prob": trace[0].get("gold_prob"), "final_gold_prob": trace[-1].get("gold_prob"),
        "min_option_mass": V._r(min(masses)) if masses else None,
    }
    log(f"  stop={stop}  turns={len(turns)}  (yes {rec['n_yes']} / no {rec['n_no']} / not_recorded {rec['n_not_recorded']})  "
        f"최종 답={prediction}  gold={gold}  {'O' if rec['correct'] else 'X'}")
    return rec


# ====================================================================== 요약
def summarize(records, max_turn: int) -> dict:
    """run_voa_medqa.summarize 와 같은 이름에 C-IP 지표(턴별 정답률·포함률·집합 크기, IP 일치율, 동률)를 더한다."""
    n = max(len(records), 1)
    ok = [r for r in records if "error" not in r]
    mean = lambda key: sum(r.get(key, 0) or 0 for r in records) / n

    def mean_known(key):
        vals = [r[key] for r in records if r.get(key) is not None]
        return (sum(vals) / len(vals)) if vals else None

    acc_at, cov_at, size_at, single_at = [], [], [], []
    for k in range(max_turn + 1):
        # 턴 k 의 정답률. 질문이 먼저 끝난 케이스는 마지막 예측을 이어 쓴다 (논문 부록 G.9). 실패 케이스는 오답
        acc_at.append(V._r(sum(r["confidence_trace"][min(k, len(r["confidence_trace"]) - 1)]["pred"] == r["answer_idx"]
                               for r in ok) / n))
        steps = [r["confidence_trace"][k] for r in ok
                 if len(r["confidence_trace"]) > k and "pred_set" in r["confidence_trace"][k]]
        cov_at.append(V._r(sum(s["gold_in_set"] for s in steps) / len(steps)) if steps else None)   # 논문 부록 G.11
        size_at.append(V._r(sum(len(s["pred_set"]) for s in steps) / len(steps)) if steps else None)
        single_at.append(V._r(sum(len(s["pred_set"]) == 1 for s in steps) / len(steps)) if steps else None)
    picks = [s for r in ok for s in r.get("selected_qa", [])]
    multi = [t["selected"] for r in ok for t in r.get("turns", []) if t["n_candidates"] > 1]   # 후보가 둘 이상이던 선택
    return {
        "n_cases": len(records), "n_errors": len(records) - len(ok),
        "accuracy": mean("correct"),                 # 최종 답 = 마지막 사후확률의 argmax
        "mean_answer_changes": mean("n_answer_changes"),
        "mean_turns": mean("n_turns"), "mean_selected_questions": mean("n_selected"),
        "mean_patient_questions": mean("n_patient_questions"),
        "mean_yes": mean("n_yes"), "mean_no": mean("n_no"), "mean_not_recorded": mean("n_not_recorded"),
        "mean_other": mean("n_other"),               # Yes/No 로 시작하지 않은 환자 응답 수
        "mean_initial_confidence": mean_known("initial_confidence"),
        "mean_final_confidence": mean_known("final_confidence"),
        "mean_initial_gold_prob": mean_known("initial_gold_prob"),
        "mean_final_gold_prob": mean_known("final_gold_prob"),
        "ip_agreement": (sum(s["ip_agrees"] for s in picks) / len(picks)) if picks else None,
        # 후보가 둘 이상인 선택 중 상한의 최솟값이 동률이던 비율 (동률이면 목록의 앞 질문이 뽑힌다)
        "tie_rate": (sum(s["n_tied"] > 1 for s in multi) / len(multi)) if multi else None,
        "accuracy_at_turn": acc_at, "coverage_at_turn": cov_at, "mean_set_size_at_turn": size_at,
        "singleton_rate_at_turn": single_at,
        "min_option_mass": min((r["min_option_mass"] for r in ok if r.get("min_option_mass") is not None), default=None),
        "stop_reasons": dict(Counter(r.get("stop_reason") for r in records)),
    }


# ====================================================================== 실행
def main():
    args = parse_args()
    args.seed += max(args.test_turn_idx - 1, 0)      # 반복마다 다른 seed (τ 파일 이름과 케이스별 seed 에 그대로 반영된다)
    import hf_client
    if not args.mock and not (args.backend == "hf" or (args.backend == "auto" and hf_client.is_local_model(args.model))):
        raise SystemExit(f"C-IP 의 확률은 전체 어휘 logit 에서 구하므로 predictor(--model)는 로컬 모델이어야 합니다: {args.model}\n"
                         "  예) --model llama-3.1-8b / qwen2.5-7b / phi-3-small.  환자(--patient_model)는 API 모델도 됩니다.")
    data_path = resolve_data_path(args.data)                 # 결과 폴더를 만들기 전에 파일부터 확인
    cal_path = resolve_data_path(args.cal_data)
    try:
        est_path = None if args.calibrate_only else resolve_data_path(args.est_data)
    except FileNotFoundError as exc:
        raise SystemExit(f"{exc}\n  D_est 는 python make_medqa_train.py 로 만듭니다") from exc

    cases = load_cases(str(data_path), args.limit, args.ids)
    if not cases:
        raise SystemExit("D_test 에 실행할 케이스가 없습니다 (--limit / --ids 확인)")
    letters = list(cases[0]["options"])
    same_options = lambda c: list(c["options"]) == letters

    cal_all = load_cases(str(cal_path), args.cal_limit)
    pool_of = (lambda c: c["context"][1:]) if args.cal_history == "context" else (lambda c: c["facts"])
    cal_cases = [dict(c, pool=pool_of(c)) for c in cal_all if c["initial_info"] and same_options(c) and pool_of(c)]
    if not cal_cases:
        raise SystemExit(f"D_cal 에 쓸 수 있는 케이스가 없습니다: {cal_path}")

    est_cases, est_all = [], []
    if not args.calibrate_only:
        est_all = load_cases(str(est_path), args.est_limit)
        est_cases = [dict(c, record=patient_record(c, args.patient_sources)) for c in est_all
                     if c["initial_info"] and same_options(c)]
        if not est_cases:
            raise SystemExit(f"D_est 에 쓸 수 있는 케이스가 없습니다 (선택지가 D_test 와 같은 {'/'.join(letters)} 이어야 함): {est_path}")

    CF, CT, CV, U = import_cip(Path(args.cip_dir))
    Game, Calibration, Converter = make_classes(CF, CT, CV)

    patient_name = args.patient_model or args.model
    model_tag = "mock" if args.mock else hf_client.short_name(args.model)
    out_dir = Path(args.out_dir)
    th_path = Path(args.thresholds).expanduser() if args.thresholds else (
        out_dir / "cip_thresholds" / f"{data_tag(args.cal_data)}{f'-first{args.cal_limit}' if args.cal_limit else ''}"
                                     f"__{model_tag}__{args.cal_history}_n{args.n_cal_samples}_k{args.max_turn}"
                                     f"_seed{args.seed}.json")
    cal_meta = {"cal_data": str(cal_path), "model": "mock" if args.mock else args.model, "cal_history": args.cal_history,
                "n_cal_samples": args.n_cal_samples, "max_turn": args.max_turn, "seed": args.seed,
                "n_cal_cases": len(cal_cases), "alphas": args.alphas, "created": f"{datetime.now():%Y-%m-%d %H:%M:%S}"}
    config = {"data": str(data_path), "ids": [str(c["id"]) for c in cases], "est_data": str(est_path),
              "n_est_cases": len(est_cases), "cal_data": str(cal_path), "model": args.model,
              "patient_model": patient_name, "mock": args.mock, "alpha": args.alpha, "quantile": args.quantile,
              "n_ent_samples": args.n_ent_samples, "est_temperature": args.est_temperature,
              "est_resample": args.est_resample, "reuse_query_answers": args.reuse_query_answers,
              "n_cal_samples": args.n_cal_samples, "cal_history": args.cal_history, "max_turn": args.max_turn,
              "seed": args.seed, "answer_type": args.answer_type, "patient_sources": list(args.patient_sources),
              "patient_temperature": args.patient_temperature}

    # ---- 결과 폴더 / 로그
    if args.calibrate_only:
        exp, run_dir = None, None
        th_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(th_path.with_suffix(".log"), "a", encoding="utf-8")
    elif args.resume:
        run_dir = Path(args.resume).expanduser()
        saved_path = run_dir / "config.json"
        if not saved_path.is_file():
            raise SystemExit(f"이어 갈 실행 폴더가 아닙니다 (config.json 없음): {run_dir}")
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
        diff = [k for k in CONFIG_KEYS if saved.get(k) != config[k]]
        if diff:
            raise SystemExit(f"--resume: 처음 실행과 설정이 다릅니다: {', '.join(diff)} ({saved_path})")
        exp = saved["exp_name"]
        log_fh = open(run_dir / "run.log", "a", encoding="utf-8")
    else:
        # 결과 폴더: <모델>/cip/cip_<데이터>_<answer_type>_a<alpha>_e<표본>_t<max_turn>_<모델>[_t<반복>]_<시각>
        exp = args.exp_name or (f"{folder_tag(model_tag)}/cip/"
                                f"cip_{data_tag(args.data)}_{args.answer_type}_a{args.alpha}_e{args.n_ent_samples}"
                                f"_t{args.max_turn}_{model_tag}")
        turn_tag = f"_t{args.test_turn_idx}" if args.test_turn_idx else ""
        run_dir = out_dir / f"{exp}{turn_tag}_{datetime.now():%Y%m%d_%H%M%S}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps({"exp_name": exp, **config}, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
        log_fh = open(run_dir / "run.log", "a", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    if args.resume:
        log(f"\n[resume] {datetime.now():%Y-%m-%d %H:%M:%S} 이어서 실행")
    predictor, patient, backend = make_clients(args, patient_name, log)
    clients = list({id(c): c for c in (predictor, patient)}.values())
    log(f"[data] D_test {data_path} ({len(cases)}건)")
    log(f"[data] D_cal  {cal_path} ({len(cal_cases)}건 사용 / {len(cal_all)}건: 보정 기록 = {args.cal_history}, "
        f"기록 문장이 없는 케이스는 뺌)")
    if not args.calibrate_only:
        log(f"[data] D_est  {est_path} ({len(est_cases)}건 사용 / {len(est_all)}건: 초기 정보(context[0])가 없는 케이스는 뺌)")
        if est_path == data_path or cal_path == data_path:
            log("[주의] D_est 또는 D_cal 이 D_test 와 같은 파일입니다. 테스트 케이스가 추정·보정에 섞여 결과가 낙관적으로 나옵니다")
    if not args.mock:                                # C-IP 방식: 어떤 토큰의 logit 을 읽는지 남긴다
        ids = {k: predictor.shared.class_token_id(P.CIP_ANSWER_PREFILL, k) for k in letters}
        log(f"[hf] C-IP 방식 확률: prefill {P.CIP_ANSWER_PREFILL!r} 뒤 선택지 글자 토큰 id {ids}")

    # ---- 준비 1: τ_k (test 이전에 미리)
    if th_path.is_file() and not args.recalibrate:
        th_data = load_thresholds(th_path, cal_meta, args, log)
    else:
        log(f"[calibrate] D_cal {len(cal_cases)}건에서 길이 k = 0..{args.max_turn} 마다 {args.n_cal_samples}건 복원추출 "
            f"(기록 = {args.cal_history} 문장 k 개 복원추출, seed={args.seed})")
        th_data = calibrate(Calibration, predictor, cal_cases, args, cal_meta, log)
        th_path.parent.mkdir(parents=True, exist_ok=True)
        th_path.write_text(json.dumps(th_data, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"[calibrate] 저장: {th_path}")
    thresholds = report_thresholds(th_data, args, log)
    if args.calibrate_only:
        log_fh.close()
        return
    (run_dir / "thresholds.json").write_text(json.dumps(
        {"source": str(th_path), "quantile": args.quantile, "meta": th_data["meta"], "thresholds": thresholds},
        ensure_ascii=False, indent=1), encoding="utf-8")

    dbg = open(run_dir / "cip_debug.log", "a", encoding="utf-8")
    log(f"[run] {exp} | predictor={predictor.model} patient={patient.model} | cases={len(cases)} | alpha={args.alpha} "
        f"n_ent_samples={args.n_ent_samples} (T={args.est_temperature}, resample={args.est_resample}"
        f"{', reuse' if args.reuse_query_answers else ''}) max_turn={args.max_turn} | answer_type={args.answer_type} "
        f"patient_sources={'+'.join(args.patient_sources)} (T={args.patient_temperature}) | seed={args.seed}")

    # ---- 준비 2: 질문 후보 (테스트 케이스만 필요하다)
    converter = Converter(predictor, args.seed)      # 원본도 질문 후보를 predictor 와 같은 모델로 만든다
    build_query_bank(cases, converter, predictor,
                     out_dir / "cip_query_bank" / f"{data_tag(args.data)}__{model_tag}.jsonl", log, dbg)

    # ---- test
    dpath = run_dir / "dialogues.jsonl"
    records = []
    if dpath.is_file():                              # --resume: 끝난 케이스는 두고, 실패한 케이스는 다시 돈다
        with open(dpath, encoding="utf-8") as f:
            records = [r for r in (json.loads(line) for line in f if line.strip()) if "error" not in r]
        dpath.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        log(f"[resume] 끝난 기록 {len(records)}건은 건너뜀")
    done = {str(r["id"]) for r in records}

    game = Game(predictor, patient, est_cases, thresholds, args)
    t0 = time.time()
    with open(dpath, "a", encoding="utf-8") as out:
        for i, case in enumerate(cases, 1):
            if str(case["id"]) in done:
                continue
            record = patient_record(case, args.patient_sources)
            log(f"\n=== [{i}/{len(cases)}] id={case['id']} | {case['initial_info']}")
            log(f"  question: {case['question']}")
            log(f"  options: {case['options']}  (gold: {case['answer_idx']}. {case['answer']})")
            log(f"  질문 후보 {len(case['queries'])}개 (기록의 사실 {len(case['facts'])}개, 환자가 보는 문장 {len(record)}개)")
            for c in clients:
                c.start_case()
                if hasattr(c, "set_case"):
                    c.set_case(case)
            game.start_case()
            CF.set_seed(case_seed(args.seed, case["id"]))
            tc = time.time()
            try:
                rec = {"id": case["id"], **converse_cip(game, case, record, thresholds, args, U, log, dbg)}
            except (Exception, llm_client.BudgetExceeded) as e:   # 한 케이스 실패가 전체를 멈추지 않게
                log(f"  !! 실패: {type(e).__name__}: {e}")
                dbg.write(traceback.format_exc())
                rec = {"id": case["id"], "method": "conformal_ip", "answer_idx": case["answer_idx"],
                       "target": case["answer"], "error": f"{type(e).__name__}: {e}", "stop_reason": "error",
                       "prediction": None, "correct": False, "selected_qa": []}
            rec.update(llm_calls=sum(c.case_calls for c in clients), elapsed_sec=round(time.time() - tc, 1))
            log(f"  ({rec['elapsed_sec']}s, LLM 호출 {rec['llm_calls']}회)")
            records.append(rec)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()

    stats = {k: sum(c.stats()[k] for c in clients) for k in ("calls", "prompt_tokens", "completion_tokens")}
    a = str(args.alpha)
    summary = {"exp_name": exp, "run_dir": str(run_dir), "data_path": str(data_path), "est_data_path": str(est_path),
               "cal_data_path": str(cal_path), "n_est_cases": len(est_cases), "n_cal_cases": len(cal_cases),
               "model": predictor.model, "patient_model": patient.model, "backend": backend, "method": "conformal_ip",
               "alpha": args.alpha, "quantile": args.quantile, "n_ent_samples": args.n_ent_samples,
               "est_temperature": args.est_temperature, "est_resample": args.est_resample,
               "n_cal_samples": args.n_cal_samples, "cal_history": args.cal_history, "max_turn": args.max_turn,
               "answer_type": args.answer_type,
               **summarize(records, args.max_turn),
               # 길이별 τ_k (예측 집합에 들어갈 최소 확률 = -qhat), k = 0..max_turn
               "thresholds": [V._r(-thresholds[str(k)][a]) for k in range(args.max_turn + 1)],
               "thresholds_path": str(th_path),
               "llm": stats, "llm_by_role": {"predictor": predictor.stats(), "patient": patient.stats()}
               if patient is not predictor else None,
               "elapsed_sec": round(time.time() - t0, 1), "args": vars(args)}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    log("\n================ summary ================")
    skip = {"exp_name", "run_dir", "data_path", "est_data_path", "cal_data_path", "model", "patient_model", "method",
            "args", "llm_by_role", "thresholds_path"}
    for k, v in summary.items():
        if k not in skip:
            log(f"{k:>34}: {v}")
    log(f"결과 폴더: {run_dir}")
    log_fh.close()
    dbg.close()


if __name__ == "__main__":
    main()
