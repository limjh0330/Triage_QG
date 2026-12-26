#!/usr/bin/env python
"""MedQA 대화형 샘플(medqa_dev_convo_sample8.jsonl)로 Value_of_answer(VoA) 를 돌리는 실행기.

    cd Triage-QG/sample_test
    python run_voa_medqa.py                      # gpt-6-luna (reasoning.effort=none), question_type=close
    python run_voa_medqa.py --question_type open # doctor_llm, sub_answer_llm 에게 선택지를 보여 주지 않음
    python run_voa_medqa.py --mock               # API 없이 코드 경로만 점검
    python run_voa_medqa.py --model llama-3.1-8b # 로컬 모델 (doctor / patient / sub_answer 가 한 모델을 공유, C-IP 방식 확률)
    python run_voa_medqa.py --use_answer guess   # 환자에게 묻기 전에 Yes / No / Not_record 를 가정한 delta 의 평균으로 질문을 고름
    python run_voa_medqa.py --use_answer q_prob  # 가정 응답의 delta 를 patient_llm 이 대화만 보고 낸 응답 확률로 가중
    python run_voa_medqa.py --use_answer sampling --sampling_k 10   # 대화와 비슷한 sampling_data 환자 10명의 응답 비율로 가중
    python run_voa_medqa.py --confidence_metric js_surprise         # 논문별 지표: 선택지 확률의 변화량으로 질문을 고름 (아래 목록)
    python run_voa_medqa.py --data medqa_test --n_parallel 16       # 케이스 16개를 동시에 진행 (아래 "병렬 실행")
    python run_voa_medqa.py --n_parallel 1 --n_inner 1              # 예전과 같은 순차 실행

데이터·환자·모델 호출은 run_uot_medqa.py 와 같고, 다음 질문을 고르는 방식만 다르다 (voa_method.py).

병렬 실행 (run_cases_async)
  --n_parallel N  케이스 N개를 동시에 진행한다 (asyncio). 케이스마다 VoATask 와 호출기 한 벌을 따로 쓰고, 결과와 로그는
                  케이스 순서대로 기록한다. 기본: API 모델·mock 은 8, 로컬 모델이 하나라도 있으면 4
  --n_inner K     한 케이스 안에서 서로 독립인 LLM 호출 K개를 동시에 보낸다 (새 질문들의 환자 응답, 후보들의 확신도,
                  가정 응답, sampling 의 표본 환자 응답). 기본: API 모델·mock 은 4 (sampling 은 8), 로컬 모델은 1
  API 모델  : 동시에 나가는 요청은 최대 N × K 개. rate limit 에 걸리면 서버가 알려 준 시간만큼 모든 요청이 함께 쉰다
  로컬 모델 : 동시에 진행하는 케이스들의 생성 요청(의사 질문, 환자 응답)을 최대 N개씩 묶어 배치로 디코딩한다
              (hf_client 의 배치 생성. 배치 연산은 bs=1 과 수치가 조금 달라 순차 실행과 출력이 같지는 않다).
              선택지 확률(logit)은 묶지 않고 한 번에 하나씩 계산하므로 순차 실행과 같은 값이다
  mock      : 순차 실행과 같은 결과가 나온다 (호출 순서에 의존하지 않는다)

결과 폴더 (--out_dir 아래. 모델별 → use_answer 별)
  <모델>/<use_answer>/voa_<confidence_metric>_<confidence_mode>_<answer_type>_<데이터>_<question_type>_<n_sub_q>[_inclNR][_t<반복>]_<시각>/
  <모델> 은 의사 모델 (mock 은 mock), <use_answer> 는 patient / guess / q_prob / sampling<k>.
  --test_turn_idx 를 주면 (run_shell.sh 가 같은 설정을 TEST_TURN 번 반복할 때 1, 2, 3 ... 을 넘긴다) 폴더 이름에 _t<반복> 이
  붙고 로컬 모델의 seed 가 --seed + (반복 - 1) 이 된다. --exp_name 을 주면 위 경로 대신 <out_dir>/<exp_name>_<시각>/.

한 케이스의 흐름
  1. context[0] + question 으로 시작한다 (close 이면 doctor_llm 과 sub_answer_llm 이 선택지도 본다)
  2. 매 턴 doctor_llm 이 판단하기 충분하면 답하고, 아니면 새 질문을 (n_sub_q - 이월된 answered_q 수)개 만든다
  3. 새 질문마다 patient_llm 이 기록을 보고 답한다 (mean_tf: yes / no / not_recorded)
     not_recorded 질문은 no_recorded 목록에 넣어 다음 질문 생성 때 doctor_llm 에게 알려 준다
  4. yes/no 응답을 받은 질문마다 sub_answer_llm 으로 정답 확신도를 구해
     delta_of_confidence = t_after_confidence - t_before_confidence 가 최대인 질문을 채택한다
     (확신도: close = 선택지 글자의 확률, open = 선택지 없이 생성한 답의 토큰 평균 확률)
     close 의 기본 지표 switch_margin 은 예상 정답이 t-1 시점과 달라진 후보에 대해
     t 시점 답의 확신도 + (t-1 예상 정답의 확신도가 줄어든 양) 을 delta 로 쓴다
     (confidence_mode=entropy 이면 H = 선택지별 p·log p 의 평균으로 같으면 H_t - H_{t-1},
      달라지면 H_t - [y_t 의 t-1 시점 p·log p - y_t 의 t 시점 p·log p])
  5. 채택되지 않은 yes/no 질문(answered_q)은 다음 턴에 다시 비교한다. not_recorded 질문은 이월하지 않는다
  6. doctor_llm 이 충분하다고 하거나 max_turn 에 닿으면 멈추고, 마지막 정보에서 sub_answer_llm 이 낸 예상 정답을
     최종 답으로 확정한다

--confidence_metric 의 논문별 지표 (4 단계의 delta 를 선택지 확률 P_{t-1} → P_t 의 변화량으로 계산한다. close 전용.
어느 --confidence_mode 에서나 같은 확률 p 로 계산하고 mode 는 p 를 읽는 방식만 정한다. 식은 voa_method.confidence_delta)
  bayes_surprise  KL(P_t ‖ P_{t-1})                              Itti & Baldi (NIPS 2005) 의 Bayesian surprise
  js_surprise     Jensen-Shannon divergence                      SPIKE-RL (ICLR 2026) 이 쓴 유계 surprise
  prob_gain       max P_t - max P_{t-1}                          Nelson (2005) 의 probability gain
  impact          선택지별 확률 변화의 절댓값 합                 Nelson (2005) 의 impact
  bs_shift        예상 정답이 바뀐 후보만 KL, 그대로면 0         AutoDiscovery (NeurIPS 2025) 의 BS under belief shift
  belief_change   t-1 예상 정답의 확률 변화의 절댓값             AutoDiscovery 개정판 부록, Agarwal 외 (2026)
  recon_js        JS 중 t-1 예상 정답의 하락과 다른 선택지의 상승이 만든 부분 (선택지별 부호 분해)
  margin_js       recon_js × t-1 예상 정답의 여유(1위와 2위의 확률 차)가 깎인 비율
  state_js        t-1 분포가 불확실하면 엔트로피 감소, 확신 상태이면 margin_js (--state_tau, --state_scale, --js_floor)

--use_answer (3~5 단계에서 후보 질문의 delta 를 어떤 응답으로 계산하는가. 결과 폴더 이름에도 들어간다)
  patient  (기본) 위 흐름 그대로: 후보마다 환자의 실제 응답을 먼저 받아 그 응답으로 delta 를 계산한다
  guess    환자에게 묻지 않고 응답이 Yes / No / Not_record 인 경우를 각각 가정해 sub_answer_llm 의 확률로 delta 를 구하고,
           그 평균을 질문의 delta 로 쓴다
  q_prob   가정 응답별 delta 를 answerability 로 가중 평균한다. answerability = patient_llm 의 프롬프트에서 환자 기록 대신
           지금까지의 대화(초기 정보 + 채택된 질문/응답)만 주고 이 질문을 했을 때 응답 종류별로 답할 확률
  sampling 가정 응답별 delta 를 answerability 로 가중 평균한다. answerability = --sampling_data 에서 지금까지의 대화와 같은
           단어가 가장 많이 겹치는 환자 --sampling_k 명에게 이 질문을 물었을 때 응답 종류별 비율
  guess / q_prob / sampling 은 delta 가 가장 큰 질문 하나만 환자에게 실제로 묻고 그 응답을 정보에 더한다 (턴당 환자 질문 1개,
  answered_q 이월 없음). 자세한 계산은 voa_method.py 머리의 설명과 converse_voa_expected 참고.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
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
    from voa_method import METRICS, unsupported_setting
    ap = argparse.ArgumentParser(description="Value_of_answer on MedQA convo samples")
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
                   help="doctor_llm 모델. 기본 UOT_MODEL 또는 gpt-6-luna. 로컬 모델은 별칭(llama-3.1-8b, qwen2.5-7b, "
                        "phi-3-small, qwen3.5-9b), Hugging Face id(org/name) 또는 모델 폴더")
    g.add_argument("--patient_model", default=None, help="patient_llm 모델. 기본은 --model 과 같음")
    g.add_argument("--sub_answer_model", default=None, help="sub_answer_llm 모델. 기본은 --model 과 같음")
    g.add_argument("--reasoning_effort", default=None, help="기본 UOT_REASONING_EFFORT 또는 none. ''이면 보내지 않음")
    g.add_argument("--doctor_temperature", type=float, default=0.5)
    g.add_argument("--patient_temperature", type=float, default=0.0)
    g.add_argument("--sub_answer_temperature", type=float, default=0.0)
    g.add_argument("--max_calls_per_case", type=int, default=400, help="모델(역할)별 케이스당 호출 상한")
    g.add_argument("--n_parallel", type=int, default=None,
                   help="동시에 진행할 케이스 수. 기본: API 모델·mock 은 8, 로컬 모델이 하나라도 있으면 4 "
                        "(로컬 모델은 생성 요청을 이 수만큼 묶어 배치로 디코딩). 1 이면 케이스를 차례로 진행")
    g.add_argument("--n_inner", type=int, default=None,
                   help="한 케이스 안에서 동시에 보낼 LLM 호출 수 (새 질문들의 환자 응답, 후보들의 확신도 등 서로 독립인 호출). "
                        "기본: API 모델·mock 은 4 (--use_answer sampling 은 8), 로컬 모델은 1. API 모델은 요청이 최대 "
                        "n_parallel × n_inner 개까지 동시에 나간다")
    g.add_argument("--backend", choices=["auto", "api", "hf"], default="auto",
                   help="auto: 모델 이름이 별칭·org/name·폴더이면 로컬(hf), 아니면 API / api, hf: 세 역할 모두 그 방식")
    g.add_argument("--device", default=None,
                   help="로컬 모델: cuda, cuda:0, mps, cpu, 또는 auto(여러 GPU 에 나눠 올림). 기본은 cuda > mps > cpu")
    g.add_argument("--dtype", default=None, help="로컬 모델: bfloat16, float16, float32. 기본은 cuda 에서 bfloat16")
    g.add_argument("--trust_remote_code", action="store_true",
                   help="로컬 모델: 모델 저장소의 코드를 실행해 불러옴 (Phi-3-small 에 필요)")
    g.add_argument("--attn_implementation", default=None, help="로컬 모델: 예) flash_attention_2, eager")
    g.add_argument("--seed", type=int, default=0, help="로컬 모델의 표본 추출 seed")
    g.add_argument("--test_turn_idx", type=int, default=0,
                   help="같은 설정을 여러 번 반복할 때 몇 번째 반복인지 (1부터. run_shell.sh 의 TEST_TURN 반복이 넘긴다). "
                        "결과 폴더 이름에 _t<번호> 가 붙고 로컬 모델의 seed 는 --seed + (번호 - 1) 이 된다. 0 이면 반복 표시 없음")
    g.add_argument("--mock", action="store_true", help="가짜 LLM 으로 실행 (API 키 불필요)")
    g.add_argument("--mock_no_logprobs", action="store_true", help="--mock 에서 logprobs 미지원 상황을 흉내 냄")
    g.add_argument("--mock_delay", type=float, default=0.0,
                   help="--mock 에서 호출마다 쉬는 시간(초). API 의 응답 지연을 흉내 내 병렬 실행의 속도를 점검할 때")

    g = ap.add_argument_group("Value_of_answer")
    g.add_argument("--max_turn", type=int, default=10)
    g.add_argument("--n_sub_q", "--n_question", dest="n_sub_q", type=int, default=3,
                   help="한 턴에 비교할 질문 수 K. 새로 만드는 질문 수 = K - 이월된 answered_q 수")
    g.add_argument("--question_type", choices=["close", "open"], default="close",
                   help="close: doctor_llm 과 sub_answer_llm 이 선택지를 봄 / "
                        "open: 둘 다 선택지를 보지 않음 (최종 답을 채점할 때만 선택지와 맞춤)")
    g.add_argument("--min_turn", type=int, default=0,
                   help="질문을 이 개수만큼 채택하기 전에는 doctor_llm 의 답변(조기 종료)을 허용하지 않음")

    g.add_argument("--use_answer", choices=["patient", "guess", "q_prob", "sampling"], default="patient",
                   help="후보 질문의 delta 를 계산할 때 쓰는 응답. "
                        "patient: 후보마다 환자의 실제 응답을 먼저 받아 계산 (기존 방식) / "
                        "guess: 묻지 않고 Yes / No / Not_record 를 각각 가정한 delta 의 평균 / "
                        "q_prob: 가정 응답별 delta 를, patient_llm 이 환자 기록 없이 지금까지의 대화만 보고 낸 응답 확률로 가중 평균 "
                        "(로컬 모델은 teacher forcing 으로 정확히, API 모델은 top_logprobs 에서 근사) / "
                        "sampling: 가정 응답별 delta 를, 대화와 비슷한 --sampling_data 환자 --sampling_k 명의 응답 비율로 가중 평균. "
                        "guess / q_prob / sampling 은 delta 가 가장 큰 질문 하나만 환자에게 실제로 묻는다 (tf 는 Yes / No 둘만 가정)")
    g.add_argument("--sampling_data", default="medqa_train",
                   help="--use_answer sampling: 표본 환자를 뽑을 데이터 (짧은 이름 또는 경로). 각 환자의 context 전체가 그 환자의 기록")
    g.add_argument("--sampling_k", type=int, default=10,
                   help="--use_answer sampling: 지금까지의 대화와 같은 단어가 가장 많이 겹치는 환자 수. "
                        "질문 하나에 환자 응답을 이만큼 생성한다")
    g.add_argument("--sampling_max_df", type=float, default=0.2,
                   help="--use_answer sampling: sampling_data 환자 중 이 비율보다 많은 환자에게 나오는 단어(year, old, physician 같은 "
                        "증례 상투어)는 겹친 단어 수를 셀 때 뺀다. 1.0 이면 빼지 않는다")
    g.add_argument("--sampling_limit", type=int, default=None, help="--use_answer sampling: sampling_data 의 앞에서 N건만 (점검용)")

    g = ap.add_argument_group("정답 확신도 (sub_answer_llm)")
    g.add_argument("--confidence_metric", choices=list(METRICS), default=None,
                   help="확신도 변화량(delta)을 계산하는 방식. delta 가 가장 큰 질문을 채택한다. "
                        "기본: close 는 switch_margin, open 은 max. "
                        "switch_margin: 예상 정답이 t-1 과 같으면 max 와 같고, 달라지면 "
                        "t 답의 확신도 + t-1 예상 정답의 확신도 감소량. --confidence_mode entropy 이면 "
                        "H = 선택지별 p·log p 의 평균으로, 같으면 H_t - H_{t-1}, 달라지면 "
                        "H_t - [c_{t-1}(y_t) - c_t(y_t)] (y_t = t 예상 정답) (close 전용) / "
                        "max: 각 시점 예상 정답의 확신도 (close: 선택지 글자 확률, open: 답 토큰 평균 확률) / "
                        "mean: 선택지별 confidence 평균의 t-1 → t 변화 (close + --confidence_mode entropy 전용. "
                        "다른 모드는 확률 합이 1 이라 평균이 항상 1/선택지 수) "
                        "| 아래는 선택지 확률 P_{t-1} → P_t 의 변화를 직접 재는 논문별 지표다 (close 전용. 어느 "
                        "--confidence_mode 에서나 같은 확률 p 로 계산하고 mode 는 p 를 읽는 방식만 정한다. a* = t-1 예상 정답) / "
                        "bayes_surprise: KL(P_t ‖ P_{t-1}). Itti & Baldi (NIPS 2005) 의 Bayesian surprise / "
                        "js_surprise: Jensen-Shannon divergence (확률 0 에서도 정의되고 log 2 이하). SPIKE-RL (ICLR 2026) / "
                        "prob_gain: max P_t - max P_{t-1}. Nelson (2005) 의 probability gain / "
                        "impact: 선택지별 확률 변화의 절댓값 합. Nelson (2005) 의 impact / "
                        "bs_shift: 예상 정답이 바뀐 후보만 KL, 그대로면 0. AutoDiscovery (NeurIPS 2025) 의 "
                        "Bayesian surprise under belief shift / "
                        "belief_change: a* 의 확률 변화의 절댓값. AutoDiscovery 개정판 부록과 Agarwal 외 (2026) 의 평균 믿음 변화 / "
                        "recon_js: JS 중 a* 의 하락과 다른 선택지의 상승이 만든 부분 (선택지별 부호 분해) / "
                        "margin_js: recon_js × a* 의 여유(1위와 2위의 확률 차)가 깎인 비율 (0 ~ 1, 답이 바뀌면 1) / "
                        "state_js: w × 엔트로피 감소 + (1 - w) × margin_js. w 는 t-1 분포가 불확실할수록 1 에 가깝다 "
                        "(--state_tau, --state_scale, --js_floor)")
    g.add_argument("--confidence_mode", choices=["logit", "logprob", "verbalized", "entropy"], default=None,
                   help="선택지별 confidence 를 정하는 방식. "
                        "logit: C-IP 방식. assistant 턴을 {\"answer\": \" 로 시작시키고 선택지 글자 토큰의 logit 만 softmax "
                        "(로컬 모델, close 전용) / logprob: sub_answer_llm 답 토큰의 logprobs / "
                        "verbalized: 확률을 JSON 으로 말하게 함 / "
                        "entropy: 선택지 확률 p 로 선택지별 confidence = p·log p "
                        "(-p·log p 의 부호를 뒤집어 클수록 확신. close 전용). p 는 로컬 모델이면 logit 과 같은 softmax 확률, "
                        "API 모델이면 logprob 과 같은 답 글자 토큰의 top_logprobs 확률 / "
                        "기본: sub_answer_llm 이 로컬 모델이고 close 이면 logit, 그 외에는 logprob "
                        "(logprobs 를 거부하는 모델은 verbalized 를 직접 지정)")
    g.add_argument("--state_tau", type=float, default=0.5,
                   help="state_js: t-1 분포의 정규화 엔트로피 h = H / log(선택지 수) 가 이 값보다 크면 불확실한 상태로 보고 "
                        "엔트로피 감소에, 작으면 확신 상태로 보고 margin_js 에 가중치를 준다")
    g.add_argument("--state_scale", type=float, default=0.1,
                   help="state_js: 상태 가중 w = sigmoid((h - state_tau) / state_scale) 의 폭. 작을수록 두 상태의 경계가 날카롭다")
    g.add_argument("--js_floor", type=float, default=0.0,
                   help="state_js: JS(P_{t-1}, P_t) 가 이 값보다 작은 후보는 delta 를 0 으로 둔다 "
                        "(같은 입력을 다시 읽어도 생기는 정도의 변화를 빼는 용도)")
    g.add_argument("--top_logprobs", type=int, default=5,
                   help="위치마다 읽을 상위 토큰 수. gpt-6-luna 는 5 까지 (모델 상한을 넘으면 상한으로 줄여 다시 요청)")

    g = ap.add_argument_group("환자")
    g.add_argument("--answer_type", choices=["tf", "mean_tf"], default="mean_tf",
                   help="mean_tf: yes/no/not_recorded (not_recorded 는 후보에서 빼고 no_recorded 목록으로) / "
                        "tf: yes/no (기록에 없는 내용도 No → 후보가 됨)")
    g.add_argument("--patient_sources", nargs="+", choices=["facts_old", "atomic_facts", "context0"],
                   default=["facts_old"], help="환자가 답할 때 보는 정보")
    g.add_argument("--include_not_record", "--include-not-record", dest="include_not_record", action="store_true",
                   help="mean_tf: 기록에 없다는 응답(not_recorded)을 받은 질문도 그 턴의 후보로 넣어 확신도 변화를 비교하고, "
                        "채택되면 그 응답을 정보에 넣어 예상 정답·최종 답을 계산한다. 채택되지 않은 not_recorded 질문은 "
                        "다음 턴으로 이월하지 않는다 (이월은 yes/no 질문만). tf 에서는 not_recorded 가 없어 효과 없음")
    args = ap.parse_args()
    if args.sampling_k < 1:
        ap.error("--sampling_k 는 1 이상이어야 합니다")
    if args.n_parallel is not None and args.n_parallel < 1:
        ap.error("--n_parallel 은 1 이상이어야 합니다")
    if args.n_inner is not None and args.n_inner < 1:
        ap.error("--n_inner 는 1 이상이어야 합니다")
    if args.test_turn_idx < 0:
        ap.error("--test_turn_idx 는 0 이상이어야 합니다")
    if args.state_scale <= 0:
        ap.error("--state_scale 은 0 보다 커야 합니다")
    if args.confidence_metric is None:
        args.confidence_metric = "switch_margin" if args.question_type == "close" else "max"
    if args.confidence_mode is not None:                      # 기본값은 모델을 알아야 정해지므로 main 에서 고른다
        problem = unsupported_setting(args.question_type, args.confidence_metric, args.confidence_mode)
        if problem:
            ap.error(problem)
    return args


def summarize(records):
    n = max(len(records), 1)
    mean = lambda key: sum(r.get(key, 0) or 0 for r in records) / n

    def mean_known(key):                                     # 값이 있는 케이스만 평균 (open 에서는 없는 값이 있다)
        vals = [r[key] for r in records if r.get(key) is not None]
        return (sum(vals) / len(vals)) if vals else None

    deltas = [s["delta_of_confidence"] for r in records for s in r.get("selected_qa", [])]
    # --use_answer guess / q_prob / sampling: 묻기 전에 계산한 delta 의 기댓값과, 실제로 물어본 질문들 (asked)
    expected = [s["expected_delta_of_confidence"] for r in records for s in r.get("selected_qa", [])
                if s.get("expected_delta_of_confidence") is not None]
    asked = [t["asked"] for r in records for t in r.get("turns", []) if t.get("asked")]
    return {
        "n_cases": len(records), "n_errors": sum("error" in r for r in records),
        "accuracy": mean("correct"),                         # 최종 답 = 마지막 정보에서 sub_answer_llm 의 예상 정답
        # doctor_llm 이 ANSWER 로 낸 글자가 최종 답과 같았던 비율 (close 에서 doctor_llm 이 답을 낸 케이스만. 비교용)
        "doctor_agreement": mean_known("doctor_agrees"),
        "mean_answer_changes": mean("n_answer_changes"),     # 채택한 질문으로 예상 정답이 바뀐 횟수
        "mean_turns": mean("n_turns"), "mean_selected_questions": mean("n_selected"),
        "mean_patient_questions": mean("n_patient_questions"),
        "mean_yes": mean("n_yes"), "mean_no": mean("n_no"), "mean_not_recorded": mean("n_not_recorded"),
        "mean_selected_not_recorded": mean("n_selected_not_recorded"),   # --include_not_record 로 채택된 not_recorded 질문 수
        "mean_initial_confidence": mean_known("initial_confidence"),
        "mean_final_confidence": mean_known("final_confidence"),
        "mean_initial_gold_prob": mean_known("initial_gold_prob"),      # close 전용
        "mean_final_gold_prob": mean_known("final_gold_prob"),
        "mean_delta_of_confidence_selected": (sum(deltas) / len(deltas)) if deltas else None,
        # 아래 셋은 --use_answer guess / q_prob / sampling 전용 (patient 는 None)
        #   채택된 질문의 delta 기댓값 평균 (위 값은 실제 응답으로 계산한 delta)
        "mean_expected_delta_of_confidence_selected": (sum(expected) / len(expected)) if expected else None,
        #   실제로 나온 응답 종류에 줬던 가중치의 평균 (응답 종류 예측이 맞은 정도. guess 는 1 / 응답 종류 수)
        "mean_weight_on_real_label": (sum(a["weight_on_real_label"] for a in asked) / len(asked)) if asked else None,
        #   물어본 질문 중 채택되지 않은(기록에 없던) 비율
        "asked_not_adopted_rate": (sum(not a["adopted"] for a in asked) / len(asked)) if asked else None,
        "min_option_mass": min((r["min_option_mass"] for r in records if r.get("min_option_mass") is not None),
                               default=None),                           # close 전용
        "stop_reasons": dict(Counter(r.get("stop_reason") for r in records)),
    }


async def run_cases_async(slots, cases, run_case, emit, progress=None):
    """케이스를 len(slots) 개씩 동시에 진행한다.

    slots = 케이스 하나를 진행하는 데 쓰는 묶음(VoATask + 호출기 한 벌)의 목록. 케이스는 빈 묶음을 하나 받아 작업 스레드에서
    run_case(slot, 번호, case, log) 를 돈다 (LLM 호출기가 동기식이고 로컬 모델은 GPU 를 스레드로 나눠 쓸 수 없어, 이벤트 루프는
    케이스의 시작·끝과 기록 순서만 맡는다). 케이스가 끝나면 그 묶음으로 다음 케이스를 시작하고, 끝난 케이스는
    emit(run_case 의 반환값, 로그 줄 목록) 으로 케이스 순서대로 넘긴다 (먼저 끝난 뒤쪽 케이스는 메모리에서 차례를 기다린다).
    progress(끝난 수, 케이스 번호, run_case 의 반환값) 는 케이스가 끝나는 즉시 불린다.
    run_case 가 올린 예외(설정 오류 등)는 그 케이스 차례에 그대로 다시 올리고, 남은 케이스는 시작하지 않는다."""
    import hf_client
    loop = asyncio.get_running_loop()
    free: asyncio.Queue = asyncio.Queue()
    for k, slot in enumerate(slots):
        free.put_nowait((k, slot))
    n_done = 0

    async def one(i, case):
        nonlocal n_done
        k, slot = await free.get()
        fut = loop.create_future()

        def work():
            lines: list = []
            hf_client.register_worker()               # 로컬 모델의 배치 생성기가 진행 중인 케이스 수를 알도록
            try:
                out = ("ok", run_case(slot, i + 1, case, lines.append), lines)
            except BaseException as exc:              # noqa: BLE001  이벤트 루프 쪽에서 다시 올린다
                out = ("error", exc, lines)
            finally:
                hf_client.unregister_worker()
            try:
                loop.call_soon_threadsafe(fut.set_result, out)
            except RuntimeError:                      # 실행이 이미 중단되어 이벤트 루프가 닫힌 뒤
                pass

        threading.Thread(target=work, name=f"voa-case-{k:03d}", daemon=True).start()
        try:
            out = await fut
        finally:
            free.put_nowait((k, slot))
        n_done += 1
        if progress is not None and out[0] == "ok":
            progress(n_done, i + 1, out[1])
        return out

    jobs = [asyncio.ensure_future(one(i, case)) for i, case in enumerate(cases)]
    try:
        for job in jobs:
            status, payload, lines = await job
            if status == "error":
                emit(None, lines)
                raise payload
            emit(payload, lines)
    finally:
        for job in jobs:
            job.cancel()


def main():
    args = parse_args()
    data_path = resolve_data_path(args.data)                 # 결과 폴더를 만들기 전에 파일부터 확인
    sampling_path = resolve_data_path(args.sampling_data) if args.use_answer == "sampling" else None
    loaded = llm_client.load_env(args.env_file)
    model = args.model or os.getenv("UOT_MODEL") or llm_client.DEFAULT_MODEL
    effort = args.reasoning_effort if args.reasoning_effort is not None else os.getenv(
        "UOT_REASONING_EFFORT", llm_client.DEFAULT_REASONING_EFFORT)
    patient_model = args.patient_model or os.getenv("UOT_PATIENT_MODEL") or model
    sub_answer_model = args.sub_answer_model or os.getenv("VOA_SUB_ANSWER_MODEL") or model

    import hf_client
    is_local = lambda m: args.backend == "hf" or (args.backend == "auto" and hf_client.is_local_model(m))
    model_tag = hf_client.short_name(model) if is_local(model) else model      # 폴더 이름에 '/' 가 들어가지 않게
    if args.confidence_mode is None:                          # 기본: 로컬 sub_answer_llm + close 이면 logit, 그 외에는 logprob
        local_sub = not args.mock and is_local(sub_answer_model)
        args.confidence_mode = "logit" if (local_sub and args.question_type == "close") else "logprob"
        from voa_method import unsupported_setting
        problem = unsupported_setting(args.question_type, args.confidence_metric, args.confidence_mode)
        if problem:
            raise SystemExit(f"설정 오류: {problem}")
    # 동시 실행 기본값: 로컬 모델은 GPU 하나를 나눠 쓰므로 케이스 수를 적게, 케이스 안의 호출은 차례로
    any_local = not args.mock and any(is_local(m) for m in (model, patient_model, sub_answer_model))
    if args.n_parallel is None:
        args.n_parallel = 4 if any_local else 8
    if args.n_inner is None:
        args.n_inner = 1 if any_local else (8 if args.use_answer == "sampling" else 4)
    seed = args.seed + max(args.test_turn_idx - 1, 0)         # 반복마다 다른 seed (로컬 모델의 표본 추출)
    # 결과 폴더: <모델>/<use_answer>/voa_<지표>_<모드>_<answer_type>_<데이터>_<question_type>_<n_sub_q>[_inclNR][_t<반복>]_<시각>
    #   use_answer 자리: patient / guess / q_prob / sampling<k>
    use_tag = args.use_answer + (str(args.sampling_k) if args.use_answer == "sampling" else "")
    exp = args.exp_name or (f"{'mock' if args.mock else folder_tag(model_tag)}/{use_tag}/"
                            f"voa_{args.confidence_metric}_{args.confidence_mode}_{args.answer_type}_"
                            f"{data_tag(args.data)}_{args.question_type}_{args.n_sub_q}"
                            f"{'_inclNR' if args.include_not_record else ''}")
    if args.use_answer == "sampling":                         # 질문마다 표본 환자 sampling_k 명에게 묻는다 (재요청 여유 2배)
        need = 2 * args.n_sub_q * args.sampling_k * args.max_turn + 100
        if 0 < args.max_calls_per_case < need:
            args.max_calls_per_case = need
    turn_tag = f"_t{args.test_turn_idx}" if args.test_turn_idx else ""
    run_dir = Path(args.out_dir) / f"{exp}{turn_tag}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_fh = open(run_dir / "run.log", "w", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    # ---- 호출기. 케이스를 동시에 진행하려면 케이스 묶음(slot)마다 호출기가 따로 있어야 한다 (케이스별 호출 수, mock 의 현재 케이스)
    if args.mock:
        from mock_llm import MockLLM

        def make_roles():
            c = MockLLM(no_logprobs=args.mock_no_logprobs, delay=args.mock_delay)
            return c, c, c
    else:
        api_base = {}                                         # 모델 → 처음 만든 API 호출기. 그 뒤는 clone() (연결·제약을 공유)

        def mk(m, temp):                                      # 역할마다 temperature 가 달라 따로 만든다
            if is_local(m):                                   # 로컬 모델: 같은 모델 id 면 한 벌만 올려 역할끼리 공유 (C-IP 와 같음)
                shared = hf_client.get_shared_model(m, args.device, args.dtype, args.trust_remote_code,
                                                    args.attn_implementation)
                return hf_client.HFChatClient(shared, temperature=temp, max_calls_per_case=args.max_calls_per_case)
            if m not in api_base:
                api_base[m] = llm_client.LLMClient(model=m, reasoning_effort=effort, temperature=temp,
                                                   max_calls_per_case=args.max_calls_per_case)
                return api_base[m]
            return api_base[m].clone(temperature=temp)

        def make_roles():
            return (mk(model, args.doctor_temperature), mk(patient_model, args.patient_temperature),
                    mk(sub_answer_model, args.sub_answer_temperature))
    doctor, patient, sub_answer = make_roles()
    if not args.mock:
        api_clients = [c for c in (doctor, patient, sub_answer) if isinstance(c, llm_client.LLMClient)]
        if api_clients:
            log(f"[env] {args.env_file}: {'loaded ' + str(sorted(loaded)) if loaded else '없음/비어 있음'} | "
                f"OPENAI_API_KEY: {'****' + api_clients[0].api_key[-4:] if api_clients[0].api_key else 'MISSING'}")
            _ = api_clients[0].client                         # 키/패키지 문제를 시작할 때 바로 알림
        local_models = {id(c.shared): c.shared for c in (doctor, patient, sub_answer) if hasattr(c, "shared")}
        if local_models:
            try:
                import transformers
            except ImportError:
                raise SystemExit("로컬 모델에는 torch 와 transformers 가 필요합니다:  pip install -r requirements.txt")
            transformers.set_seed(seed)
            for shared in local_models.values():              # 케이스를 시작하기 전에 모델부터 올린다
                shared.load()
                log(f"[hf] {shared.name} | device={shared.device} | transformers {transformers.__version__}")
    else:
        local_models = {}
    roles = {"doctor": doctor, "patient": patient, "sub_answer": sub_answer}
    backends = {r: getattr(c, "backend", "mock" if args.mock else "api") for r, c in roles.items()}

    import voa_method
    try:
        task = voa_method.VoATask(args, doctor, patient, sub_answer)
    except ValueError as e:                                   # 쓸 수 없는 설정 조합 (예: API 모델에 logit)
        raise SystemExit(f"설정 오류: {e}")
    cases = load_cases(str(data_path), args.limit, args.ids)
    n_par = max(1, min(args.n_parallel, len(cases)))          # 실제로 동시에 진행하는 케이스 수
    slots = [task] + [voa_method.VoATask(args, *make_roles()) for _ in range(n_par - 1)]
    if n_par > 1:
        for shared in local_models.values():
            shared.enable_batching(n_par)
            log(f"[hf] 배치 생성: 케이스 {n_par}개를 동시에 진행하고 생성 요청을 최대 {n_par}개씩 묶어 디코딩")
    log(f"[data] {data_path}")
    if args.use_answer == "sampling":
        sampler = voa_method.PatientSampler(load_cases(str(sampling_path), args.sampling_limit), str(sampling_path),
                                            max_df=args.sampling_max_df)
        for slot in slots:                                    # 읽기만 하므로 케이스 묶음들이 함께 쓴다
            slot.sampler = sampler
        if not len(task.sampler):
            raise SystemExit(f"sampling_data 에 context 가 있는 케이스가 없습니다: {sampling_path}")
        log(f"[sampling] {sampling_path} ({len(task.sampler)}명) | sampling_k={args.sampling_k} | 비교에서 뺀 흔한 단어 "
            f"{len(task.sampler.common)}개 (max_df={args.sampling_max_df}) | 케이스당 호출 상한 {args.max_calls_per_case}")
        if sampling_path == data_path:
            log("[sampling] sampling_data 가 테스트 데이터와 같은 파일입니다: 첫 문장이 같은 환자(본인)는 표본에서 뺍니다")
    log(f"[run] {exp}{turn_tag} | doctor={doctor.model} (T={args.doctor_temperature}) patient={patient.model} "
        f"(T={args.patient_temperature}) sub_answer={sub_answer.model} (T={args.sub_answer_temperature}) "
        f"reasoning_effort={(effort or '-') if 'api' in backends.values() else '-'} | cases={len(cases)} | "
        f"question_type={args.question_type} "
        f"n_sub_q={args.n_sub_q} max_turn={args.max_turn} min_turn={args.min_turn} "
        f"answer_type={args.answer_type} use_answer={use_tag} confidence={args.confidence_metric}/{task.confidence_mode}"
        + (f"(p: {task.entropy_source})" if task.confidence_mode == "entropy" else "")
        + (f" state_tau={args.state_tau} state_scale={args.state_scale} js_floor={args.js_floor}"
           if args.confidence_metric == "state_js" else "")
        + (" include_not_record=True" if args.include_not_record else "")
        + f" | n_parallel={n_par} n_inner={task.n_inner}"
        + (f" test_turn_idx={args.test_turn_idx}" if args.test_turn_idx else "")
        + (f" seed={seed}" if local_models else ""))
    uses_logit = task.confidence_mode == "logit" or (task.confidence_mode == "entropy" and task.entropy_source == "logit")
    if uses_logit and cases:                                  # C-IP 방식: 어떤 토큰의 logit 을 읽는지 남긴다
        import voa_prompts
        ids = {k: sub_answer.shared.class_token_id(voa_prompts.CIP_ANSWER_PREFILL, k) for k in cases[0]["options"]}
        log(f"[hf] C-IP 방식 확률: prefill {voa_prompts.CIP_ANSWER_PREFILL!r} 뒤 선택지 글자 토큰 id {ids}")

    def run_case(slot, i, case, log):
        """한 케이스 → (기록, 오류 추적 문자열). 케이스 안의 오류는 기록으로 남기고 다음 케이스로 넘어간다.
        모든 케이스에서 반복될 설정 문제(UseAnswerUnavailable)만 그대로 올려 실행을 멈춘다."""
        log(f"\n=== [{i}/{len(cases)}] id={case['id']} | {case['initial_info']}")
        log(f"  question: {case['question']}")
        log(f"  options: {case['options']}  (gold: {case['answer_idx']}. {case['answer']})")
        try:
            return voa_method.converse_voa(slot, case, log), ""
        except voa_method.UseAnswerUnavailable as e:
            log(f"  !! 설정 오류: {e}")
            raise
        except (Exception, llm_client.BudgetExceeded) as e:   # 한 케이스 실패가 전체를 멈추지 않게
            log(f"  !! 실패: {type(e).__name__}: {e}")
            return {"id": case["id"], "method": "value_of_answer", "target": case["answer"],
                    "answer_idx": case["answer_idx"], "error": f"{type(e).__name__}: {e}",
                    "stop_reason": "error", "correct": False,
                    "selected_qa": [], "notes": list(slot.notes)}, traceback.format_exc()

    t0, records = time.time(), []
    with open(run_dir / "dialogues.jsonl", "w", encoding="utf-8") as out:
        def save(rec, tb):
            if tb:
                log_fh.write(tb)
            records.append(rec)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()

        try:
            if n_par == 1:                                    # 케이스를 차례로 (로그를 진행하는 대로 바로 찍는다)
                for i, case in enumerate(cases, 1):
                    save(*run_case(task, i, case, log))
            else:
                def emit(result, lines):                      # 케이스 순서대로 run.log / dialogues.jsonl 에 기록
                    for line in lines:
                        log(line)
                    if result is not None:
                        save(*result)

                def progress(n_done, i, result):              # 끝나는 대로 화면에만 (기록은 위에서 순서대로)
                    rec, sec = result[0], time.time() - t0
                    left = sec / n_done * (len(cases) - n_done)
                    print(f"  [진행 {n_done}/{len(cases)}] 케이스 {i} (id={rec.get('id')}) "
                          f"{'오류' if 'error' in rec else 'O' if rec.get('correct') else 'X'} | "
                          f"{sec / 60:.1f}분 지남, 남은 시간 약 {left / 60:.1f}분", flush=True)

                asyncio.run(run_cases_async(slots, cases, run_case, emit, progress))
        except voa_method.UseAnswerUnavailable as e:          # 모든 케이스에서 반복될 설정 문제 → 바로 멈춘다
            raise SystemExit(f"설정 오류: {e}")

    uniq = list({id(c): c for slot in slots for c in slot.clients()}.values())
    stats = {k: sum(c.stats()[k] for c in uniq) for k in ("calls", "prompt_tokens", "completion_tokens")}
    by_role = {}
    for r in roles:                                           # 역할별 합계 (케이스 묶음마다 호출기가 따로 있다)
        by_role[r] = {}
        for c in {id(getattr(slot, r + "_llm")): getattr(slot, r + "_llm") for slot in slots}.values():
            for k, v in c.stats().items():
                by_role[r][k] = by_role[r].get(k, 0) + v
    dropped = {r: sorted(getattr(c, "_disabled", ())) for r, c in roles.items() if getattr(c, "_disabled", None)}
    batching = {s.name: s.batcher.stats() for s in local_models.values() if s.batcher is not None}
    elapsed = time.time() - t0
    summary = {"exp_name": exp, "run_dir": str(run_dir), "data_path": str(data_path),
               "model": doctor.model, "patient_model": patient.model, "sub_answer_model": sub_answer.model,
               "backend": backends,
               "reasoning_effort": effort, "method": "value_of_answer",
               "question_type": args.question_type, "use_answer": args.use_answer,
               "sampling_data_path": str(sampling_path) if sampling_path else None,
               "sampling_k": args.sampling_k if args.use_answer == "sampling" else None,
               "confidence_metric": args.confidence_metric,
               "confidence_mode_used": task.confidence_mode,
               # 논문별 지표(선택지 확률의 변화량)의 설정값. 그 밖의 지표는 None
               "metric_params": task.metric_params if args.confidence_metric in voa_method.PROB_METRICS else None,
               # entropy 모드에서 선택지 확률 p 를 읽은 방식 (로컬: logit, API: logprob). 다른 모드는 None
               "entropy_prob_source": task.entropy_source if task.confidence_mode == "entropy" else None,
               # 실제로 쓴 top_logprobs (모델 상한에 걸리면 줄어듦), 토큰 logprobs 를 받으려고 늘린 출력 토큰 한도 (0 = 늘리지 않음)
               "top_logprobs_used": min(args.top_logprobs, getattr(sub_answer, "max_top_logprobs", None) or args.top_logprobs),
               "logprob_min_tokens": getattr(sub_answer, "logprob_min_tokens", 0),
               **summarize(records),
               "llm": stats, "llm_by_role": by_role if not args.mock else None,
               "dropped_params": dropped,                     # 모델이 거부해 빼고 호출한 파라미터 (temperature 등)
               # 동시 실행: 케이스 수, 케이스 안의 호출 수, 반복 번호(0 = 반복 표시 없음), 로컬 모델의 seed, 배치 생성 통계
               "n_parallel": n_par, "n_inner": task.n_inner,
               "test_turn_idx": args.test_turn_idx, "seed_used": seed,
               **({"hf_batching": batching} if batching else {}),
               "elapsed_sec": round(elapsed, 1),
               "sec_per_case": round(elapsed / len(records), 2) if records else None,
               "args": vars(args)}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log("\n================ summary ================")
    skip = {"exp_name", "run_dir", "data_path", "model", "patient_model", "sub_answer_model", "reasoning_effort",
            "method", "args", "llm_by_role"}
    for k, v in summary.items():
        if k not in skip:
            log(f"{k:>34}: {v}")
    if dropped:
        log(f"[주의] 모델이 거부해 빼고 호출한 파라미터: {dropped}")
    if summary["n_errors"]:
        log(f"[주의] 오류로 끝난 케이스 {summary['n_errors']}건은 오답으로 집계됩니다 (run.log 의 '!! 실패' 참고)")
    log(f"결과 폴더: {run_dir}")
    log_fh.close()


if __name__ == "__main__":
    main()
