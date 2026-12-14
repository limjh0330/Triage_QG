#!/usr/bin/env python
"""C-IP(Conformal Information Pursuit, NeurIPS 2025) 원본 방식을 이 저장소의 데이터로 돌리는 실행기.

    cd Triage-QG/sample_test
    python run_cip_medqa.py                                   # llama-3.1-8b, 논문 설정 (alpha 0.2, est 12건, cal 200건, 최대 10턴)
    python run_cip_medqa.py --model qwen2.5-7b --data medqa_dig --limit 30
    python run_cip_medqa.py --patient_model gpt-6-luna         # 환자(query answerer)만 API 모델로
    python run_cip_medqa.py --mock --limit 6                  # GPU·API 없이 코드 경로만 점검
    python run_cip_medqa.py --resume results/cip_<...>        # 중단된 실행을 이어서 (끝난 케이스는 건너뜀)

VoA(run_voa_medqa.py)와 비교할 기준으로, C-IP 공식 코드(Conformal-IP-master/src/mediq)를 모듈로 불러
질문 후보 생성·질문 선택·확률 계산을 그대로 쓴다.

한 테스트 케이스의 흐름 (mediq_conformal.MediQ.run_one_sample 과 같은 순서)
  0. 질문 후보 Q = 환자 기록(atomic facts)의 사실마다 만든 질문 하나씩         mediq_convert.MediQ.run_one_sample
  1. context[0] + question + 선택지로 시작한다. 매 턴 predictor 의 사후확률 P(Y | 기록) 을 구한다
  2. 후보 질문마다 est 그룹에서 뽑은 환자 12명의 응답을 생성하고(do_sample, temperature 0.7), 그 응답을 기록에 더했을 때의
     예측 집합 크기로 엔트로피 상한을 추정해 가장 작은 질문을 고른다         mediq_conformal.MediQ.get_next_query / estimate_entropy
       예측 집합 C_k = {y : P(y | 기록) >= τ_k},  τ_k = 기록 길이 k 에서 cal 그룹으로 보정한 값   utils.compute_upper_bound_formula
     같은 추정에서 나온 경험적 엔트로피(IP 기준)도 함께 기록해 두 기준의 선택이 같았는지 본다
  3. 고른 질문에 테스트 환자가 기록을 보고 3인칭 사실 문장으로 답한다       mediq_conformal.MediQ.get_query_answer
  4. 질문 후보가 떨어지거나 max_turn(= n_iterations) 번 물으면 끝. 최종 답 = 마지막 사후확률의 argmax (논문 Algorithm 4)
  보정 τ_k: 길이 k 마다 cal 그룹에서 200건을 복원추출하고, 각 건의 사실 k 개(복원추출)를 기록으로 주어
           -P(정답) 의 (1-alpha) 분위수를 구한다   mediq_conformal_thresholds.MediQCalibration.compute_threshold_for_length_k

확률 (C-IP 방식): assistant 턴을 {"answer": " 로 시작시키고 다음 토큰의 전체 어휘 logit 중 선택지 글자 토큰만 softmax.
  전체 logit 이 필요해 predictor(--model)는 로컬 모델만 된다. 환자(--patient_model)는 API 모델도 된다.
프롬프트: predictor 는 voa_prompts.py 의 cip_predictor_* (C-IP 공식 프롬프트를 옮긴 것, VoA 의 logit 방식과 같은 프롬프트).
  대화 기록은 C-IP 공식 코드처럼 환자 응답만 'Patient's Fact: ...' 줄로 적는다 (voa_prompts.cip_history_fact_item).
  질문 후보 생성(QUESTION_TO_FACT)과 환자 응답(QUERY_ANSWERER) 프롬프트는 C-IP 의 prompts.py 를 그대로 쓴다.

데이터 나누기 (논문 5.1 의 3-fold 에 est / cal 교차를 더함)
  전체 케이스를 --split_seed 로 섞어 같은 크기의 세 그룹 G1, G2, G3 로 나눈다 (splits.json).
    split01: test=G1, (est=G2, cal=G3) 와 (est=G3, cal=G2)
    split02: test=G2, (est=G1, cal=G3) 와 (est=G3, cal=G1)
    split03: test=G3, (est=G1, cal=G2) 와 (est=G2, cal=G1)
  split 성능 = 두 배정의 성능 평균, 최종 성능 = split01~03 성능의 평균 (summary.json).
  τ 는 cal 그룹마다 한 번만 구해 thresholds/cal-G?.json 에 둔다 (한 그룹이 두 split 에서 cal 로 쓰인다).

원본 코드에서 바꾼 곳: 원본 파일은 고치지 않고, 모델·데이터에 묶인 메서드만 하위 클래스에서 덮어쓴다
  setup_models        모델을 따로 올리지 않고 hf_client / llm_client 호출기를 transformers pipeline 모양(TextPipeline)으로 넣는다
  compute_posteriors  Llama-3.1 전용으로 적힌 부분(모델 id 검사, 끝 10글자 자르기, 토큰 id 32~35, .to('cuda'))을
                      hf_client.class_token_probs 로 일반화. 계산은 같다 (prefill 뒤 첫 토큰 logit → 선택지 토큰 softmax).
                      원본은 매 턴 400 토큰짜리 설명도 생성해 기록만 하는데(답은 사후확률 argmax) 결과에 쓰이지 않아 생략한다
  sample_data / sample_cal_data   CSV 문자열을 eval 하던 부분 → 케이스 dict. 정답 라벨을 A~D 고정 대신 선택지 순서로
  compute_upper_bound_formula     estimate_entropy 가 label_sizes=4 로 고정해 부르는 것을 선택지 수로 바꿔 원본 함수를 부른다
                                  (triage 처럼 선택지가 5개인 데이터). CUDA 가 없으면 원본 안의 .cuda() 를 그대로 통과시킨다
  난수                원본은 실행마다 seed 를 한 번 정한다. 여기서는 케이스마다 (seed, id) 로 다시 정해 --limit / --resume 과
                      무관하게 같은 케이스는 같은 결과가 나오게 한다

결과 (results/<exp>_<시각>/): run.log, dialogues.jsonl (케이스 × 배정마다 한 줄), summary.json, splits.json, config.json,
  thresholds/cal-G?.json, cip_debug.log (C-IP 코드가 print 하는 내용). 질문 후보는 results/cip_query_bank/ 에 모델별로 쌓아 다시 쓴다.
비용: 테스트 케이스 하나에 (턴마다 남은 후보 수의 합) × n_ent_samples 번의 환자 응답 생성이 든다 (사실 12개·10턴이면 약 900번).
  모든 케이스가 두 번(est / cal 교차) 평가된다. --limit, --max_turn, --n_ent_samples, --reuse_query_answers 로 줄일 수 있다.
"""
from __future__ import annotations

import os

os.environ.setdefault("TQDM_DISABLE", "1")        # C-IP 코드 안의 tqdm 진행 막대를 끈다 (보려면 빈 값: TQDM_DISABLE= python ...)

import argparse                                                # noqa: E402
import contextlib                                              # noqa: E402
import json                                                    # noqa: E402
import random                                                  # noqa: E402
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
import voa_method as V                                         # noqa: E402
import voa_prompts as P                                        # noqa: E402
from medqa_data import DATA_ROOT, DEFAULT_DATA, data_tag, load_cases, resolve_data_path   # noqa: E402

CIP_DIR = HERE.parent / "Conformal-IP-master" / "src" / "mediq"
ALPHAS = (0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45)   # scripts/mediq/mediq_conformal_thresholds_*.sh
GROUPS = ("G1", "G2", "G3")
CANNOT_ANSWER = "cannot answer"     # C-IP 환자 프롬프트: 기록에 없으면 "The patient cannot answer the question about ..."
CONFIG_KEYS = ("data", "ids", "model", "patient_model", "mock", "alpha", "alphas", "n_ent_samples", "n_cal_samples",
               "max_turn", "split_seed", "seed", "reuse_query_answers")   # --resume 할 때 같아야 하는 설정


def parse_args():
    ap = argparse.ArgumentParser(description="Conformal Information Pursuit (C-IP) on MedQA convo samples")
    g = ap.add_argument_group("data / output")
    g.add_argument("--data", default=DEFAULT_DATA,
                   help=f"데이터 짧은 이름(sample8, medqa_dig, mediq_test 등. python medqa_data.py 로 목록) 또는 "
                        f"파일 경로. 상대 경로는 {DATA_ROOT} 기준 (절대 경로도 가능)")
    g.add_argument("--limit", type=int, default=None, help="앞에서 N건만 (세 그룹으로 나누기 전에 자른다)")
    g.add_argument("--ids", nargs="*", default=None, help="이 id 만 실행")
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
                   help="환자(query answerer) 모델. 기본은 --model 과 같음 (C-IP 와 같음). API 모델도 가능")
    g.add_argument("--reasoning_effort", default=None, help="API 환자 모델: 기본 UOT_REASONING_EFFORT 또는 none")
    g.add_argument("--backend", choices=["auto", "api", "hf"], default="auto",
                   help="auto: 모델 이름이 별칭·org/name·폴더이면 로컬(hf), 아니면 API")
    g.add_argument("--device", default=None, help="로컬 모델: cuda, cuda:0, mps, cpu, auto. 기본은 cuda > mps > cpu")
    g.add_argument("--dtype", default=None, help="로컬 모델: bfloat16, float16, float32. 기본은 cuda 에서 bfloat16")
    g.add_argument("--trust_remote_code", action="store_true", help="로컬 모델: Phi-3-small 에 필요")
    g.add_argument("--attn_implementation", default=None, help="로컬 모델: 예) flash_attention_2, eager")
    g.add_argument("--seed", type=int, default=0, help="C-IP 의 seed (원본 스크립트 기본 0). 케이스마다 (seed, id) 로 다시 정한다")
    g.add_argument("--max_calls_per_case", type=int, default=0, help="역할별 케이스당 호출 상한 (0 = 없음)")
    g.add_argument("--mock", action="store_true", help="가짜 LLM 으로 실행 (GPU·API 키 불필요)")

    g = ap.add_argument_group("C-IP (기본값 = 논문 / scripts/mediq/*.sh)")
    g.add_argument("--alpha", type=float, default=0.2,
                   help="원하는 coverage 가 1-alpha. 논문 본문: Internal Medicine·Pediatrics 0.2, Neurology 0.3")
    g.add_argument("--n_ent_samples", type=int, default=12, help="질문마다 엔트로피를 추정할 est 환자 수 (논문 G.6: 12)")
    g.add_argument("--n_cal_samples", type=int, default=200, help="기록 길이마다 보정에 쓸 cal 표본 수 (논문 G.7: 200)")
    g.add_argument("--max_turn", "--n_iterations", dest="max_turn", type=int, default=10,
                   help="최대 질문 수 (원본 n_iterations, 스크립트 기본 10)")
    g.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS),
                   help="τ 를 구해 둘 alpha 목록 (--alpha 는 자동으로 포함)")
    g.add_argument("--reuse_query_answers", action="store_true",
                   help="같은 (환자 기록, 질문) 의 응답을 한 번만 생성해 다시 쓴다. 원본은 매번 새로 생성(temperature 0.7)하므로 "
                        "기본은 끔. 켜면 est 환자 응답 생성이 크게 줄어 빨라진다")

    g = ap.add_argument_group("split")
    g.add_argument("--split_seed", type=int, default=0, help="세 그룹으로 나눌 때 섞는 seed")
    g.add_argument("--splits", type=int, nargs="+", choices=[1, 2, 3], default=[1, 2, 3],
                   help="돌릴 split (기본 1 2 3). 일부만 돌리면 최종 성능은 돌린 split 의 평균")
    args = ap.parse_args()
    args.alphas = sorted(set(args.alphas) | {args.alpha})
    args.splits = sorted(set(args.splits))
    return args


# ====================================================================== C-IP 원본 모듈 불러오기 + 덮어쓰기
class TextPipeline:
    """C-IP 코드가 부르는 transformers pipeline('text-generation') 자리.

    pipeline(messages, max_new_tokens=..., do_sample=..., temperature=...) 로 불리면 호출기(hf_client / llm_client / mock)의
    chat 으로 보내고, pipeline 과 같은 모양 [{'generated_text': messages + [assistant 응답]}] 을 돌려준다.
    do_sample 을 주지 않는 호출(mediq_convert 의 사실 → 질문 변환)은 greedy 로 만든다."""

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
    """원본 클래스의 하위 클래스. 모델·데이터에 묶인 메서드만 덮어쓰고 나머지(질문 선택, 응답, 보정)는 원본 그대로 쓴다."""
    import numpy as np
    import torch

    def case_lists(rows):
        """원본 sample_data 가 돌려주는 (questions, options, facts, init_infos, labels). 라벨 = 선택지 순서의 정답 위치."""
        return ([c["question"] for c in rows], [c["options"] for c in rows], [c["facts"] for c in rows],
                [c["initial_info"] for c in rows], [list(c["options"]).index(c["answer_idx"]) for c in rows])

    class Posteriors:
        """compute_posteriors (MediQ / MediQCalibration 공통). 반환 모양은 원본과 같다: (사후확률 [n, 선택지 수], 응답 목록)."""
        predictor = None
        last_outputs: list = []

        def compute_posteriors(self, histories, questions, options, init_infos, max_new_tokens=1):
            posteriors, responses, outs = [], [], []
            for history, question, option, init_info in zip(histories, questions, options, init_infos):
                messages = V.cip_messages(init_info, question, option, history, item=P.cip_history_fact_item)
                out = self.predictor.class_token_probs(messages, P.CIP_ANSWER_PREFILL, list(option),
                                                       tag="cip_posterior", meta={"n_history": len(history)})
                posteriors.append(torch.tensor([[out["probs"][k] for k in option]], dtype=torch.float32))
                responses.append("")                 # 원본은 max_new_tokens>1 이면 설명 문장을 생성해 기록만 한다 (생략)
                outs.append(out)
            self.last_outputs = outs
            return torch.vstack(posteriors), responses

    class Game(Posteriors, CF.MediQ):
        """mediq_conformal.MediQ: get_next_query / estimate_entropy / get_query_answer(s) 는 원본 그대로."""

        def __init__(self, predictor, patient, est_cases, thresholds, args, answer_cache=None):
            self.predictor, self.patient, self.answer_cache = predictor, patient, answer_cache
            super().__init__(predictor_model_id=predictor.model, querier_model_id=predictor.model,
                             query_answerer_model_id=patient.model, n_ent_samples=args.n_ent_samples,
                             n_iterations=args.max_turn, train_dataset=est_cases, thresholds=thresholds,
                             alpha=args.alpha, seed=args.seed)

        def setup_models(self):
            self.predictor_pipeline = TextPipeline(self.patient, "cip_answer")   # 원본 get_response → 환자 응답 생성

        def sample_data(self, n_ent_samples):
            idx = np.random.choice(len(self.train_dataset), n_ent_samples, replace=True)
            return case_lists([self.train_dataset[int(i)] for i in idx])

        def get_query_answer(self, facts, query):
            if self.answer_cache is None:
                return super().get_query_answer(facts, query)
            key = (tuple(facts), query)
            if key not in self.answer_cache:
                self.answer_cache[key] = super().get_query_answer(facts, query)
            return self.answer_cache[key]

    class Calibration(Posteriors, CT.MediQCalibration):
        """mediq_conformal_thresholds.MediQCalibration: sample_length_k_history / compute_threshold_for_length_k 는 원본 그대로."""

        def __init__(self, predictor, cal_cases, args):
            self.predictor = predictor
            super().__init__(predictor_model_id=predictor.model, query_answerer_model_id=predictor.model,
                             n_iterations=args.max_turn, n_cal_samples=args.n_cal_samples, cal_dataset=cal_cases,
                             seed=args.seed)

        def setup_models(self):
            pass                                     # 보정에는 텍스트 생성이 없다 (기록 = 기록의 사실 문장 그대로)

        def sample_cal_data(self, n_cal_samples):
            idx = np.random.choice(len(self.cal_dataset), n_cal_samples, replace=True)
            rows = [self.cal_dataset[int(i)] for i in idx]
            return (*case_lists(rows), [c["queries"] for c in rows])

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
    patient = mk(patient_name, 0.7)                  # 실제 온도는 원본 get_response 가 넘기는 0.7
    if isinstance(patient, llm_client.LLMClient):
        log(f"[env] {args.env_file}: {'loaded ' + str(sorted(loaded)) if loaded else '없음/비어 있음'} | "
            f"OPENAI_API_KEY: {'****' + patient.api_key[-4:] if patient.api_key else 'MISSING'}")
        _ = patient.client                           # 키/패키지 문제를 시작할 때 바로 알림
    import transformers
    for shared in {id(c.shared): c.shared for c in (predictor, patient) if hasattr(c, "shared")}.values():
        shared.load()                                # 케이스를 시작하기 전에 모델부터 올린다
        log(f"[hf] {shared.name} | device={shared.device} | transformers {transformers.__version__}")
    return predictor, patient, {"predictor": "hf", "patient": getattr(patient, "backend", "api")}


# ====================================================================== 준비 단계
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
                if made % 20 == 0:
                    log(f"[convert] {i}/{len(cases)} ({time.time() - t0:.0f}s)")
            c["queries"] = list(row["questions"])
    log(f"[convert] 질문 후보: 저장된 것 {len(cases) - made}건, 새로 만든 것 {made}건 ({time.time() - t0:.0f}s) → {path}")


def calibrate(Calibration, predictor, cal_cases, args, path: Path, name: str, log, dbg) -> dict:
    """cal 그룹의 τ (mediq_conformal_thresholds.py 와 같은 계산·저장 모양: {길이 k: {alpha: qhat}}, qhat = -τ)."""
    if path.is_file():
        thresholds = json.loads(path.read_text(encoding="utf-8"))
        log(f"[calibrate] cal={name}: 저장된 τ 사용 ({path.name})")
        return thresholds
    usable = [c for c in cal_cases if c["facts"]]    # 원본은 사실이 없는 케이스에서 복원추출하다 멈춘다
    if not usable:
        raise SystemExit(f"cal={name} 에 사실(facts)이 있는 케이스가 없습니다")
    if len(usable) < len(cal_cases):
        log(f"[calibrate] cal={name}: 사실이 없는 {len(cal_cases) - len(usable)}건은 보정에서 뺍니다")
    t0 = time.time()
    cal = Calibration(predictor, usable, args)
    predictor.start_case()
    out = {}
    with contextlib.redirect_stdout(dbg):
        for k in range(1, args.max_turn + 1):
            out[k] = cal.compute_threshold_for_length_k(args.n_cal_samples, k, args.alphas)
    thresholds = json.loads(json.dumps(out))          # 원본이 저장하는 JSON 과 같은 키 (문자열)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    taus = " ".join(f"k{k}={-thresholds[str(k)][str(args.alpha)]:.3f}" for k in range(1, args.max_turn + 1))
    log(f"[calibrate] cal={name} ({len(usable)}건에서 길이마다 {args.n_cal_samples}건 복원추출, {time.time() - t0:.0f}s) "
        f"τ(alpha={args.alpha}): {taus}")
    return thresholds


def make_groups(cases, split_seed: int) -> dict:
    """케이스를 섞어 같은 크기(±1)의 세 그룹으로 나눈다. 값은 cases 의 위치 (그룹 안에서는 원래 순서)."""
    order = list(range(len(cases)))
    random.Random(split_seed).shuffle(order)
    n = len(order)
    return {g: sorted(order[i * n // 3:(i + 1) * n // 3]) for i, g in enumerate(GROUPS)}


def case_seed(seed: int, case_id) -> int:
    return (int(seed) * 1_000_003 + zlib.crc32(str(case_id).encode("utf-8"))) % (2 ** 31)


# ====================================================================== 한 케이스
def conf_from(out: dict, letters) -> dict:
    """class_token_probs 결과 → voa_method._conf_record 가 받는 모양 (예상 정답 = 사후확률 argmax, 동률이면 앞 선택지)."""
    probs = {k: float(out["probs"][k]) for k in letters}
    pred = max(letters, key=lambda k: probs[k])
    return {"mode": "logit", "pred": pred, "confidence": probs[pred], "entropy": V.compute_entropy(probs),
            "probs": probs, "option_mass": out.get("mass"), "missing": [],
            "class_logits": out.get("logits"), "class_ranks": out.get("ranks")}


def converse_cip(game, case: dict, thresholds: dict, alpha: float, U, log, dbg) -> dict:
    """한 테스트 케이스. mediq_conformal.MediQ.run_one_sample 과 같은 순서로 돈다."""
    gold, letters = case["answer_idx"], list(case["options"])
    question, options, facts, init_info = case["question"], case["options"], case["facts"], case["initial_info"]
    queries = list(case["queries"])                  # get_next_query 가 고른 질문을 이 목록에서 뺀다 (원본과 같음)
    n_iterations = min(len(queries), game.n_iterations) + 1
    history, trace, turns = [], [], []
    for k in range(n_iterations):
        posterior, _ = game.compute_posteriors([history], [question], [options], [init_info], max_new_tokens=1)
        conf = conf_from(game.last_outputs[0], letters)
        step = dict(turn=k, **V._conf_record(conf, gold))
        if k >= 1:                                   # 길이 k 의 예측 집합 (utils.compute_predict_sets: P(y) >= -qhat_k)
            in_set = U.compute_predict_sets(posterior, thresholds[str(k)][str(alpha)])[0].tolist()
            step["pred_set"] = [y for y, flag in zip(letters, in_set) if flag]
            step["gold_in_set"] = gold in step["pred_set"]
        trace.append(step)
        tail = (f"  |C|={len(step['pred_set'])} {'정답 포함' if step['gold_in_set'] else '정답 없음'}" if k else "")
        log(f"  {'[0]' if k == 0 else '     →'} 예상 정답 {conf['pred']!r} (confidence {conf['confidence']:.3f})  "
            f"{V._fmt_conf(conf)}{tail}")
        if k == n_iterations - 1:
            break
        candidates = list(queries)
        with contextlib.redirect_stdout(dbg):        # 원본이 후보별 추정치를 print 한다
            query, bound, _, bounds, emps = game.get_next_query(history, queries)
        answer = game.get_query_answer(facts, query)
        cip_i = min(range(len(bounds)), key=bounds.__getitem__)     # torch.argmin 과 같이 동률이면 앞
        ip_i = min(range(len(emps)), key=emps.__getitem__)
        turns.append({
            "turn": k + 1, "n_candidates": len(candidates),
            "candidates": [{"question": q, "entropy_bound": V._r(b), "entropy_emp": V._r(e)}
                           for q, b, e in zip(candidates, bounds, emps)],
            "selected": {"question": query, "answer": answer, "entropy_bound": V._r(bound),
                         "entropy_emp": V._r(emps[cip_i]), "ip_choice": candidates[ip_i], "ip_agrees": ip_i == cip_i,
                         "not_recorded": CANNOT_ANSWER in answer.lower()},
        })
        history.append((query, answer))
        log(f"  [{k + 1}] 후보 {len(candidates)}개 → 상한 {bound:.3f} (IP 기준 {emps[cip_i]:.3f}, "
            f"{'IP 도 같은 질문' if ip_i == cip_i else 'IP 는 다른 질문'})")
        log(f"        Q: {query}")
        log(f"        A: {answer}")

    if len(history) >= game.n_iterations:
        stop = "max_turn"
    elif not case["queries"]:
        stop = "no_queries"
    else:
        stop = "queries_exhausted"                   # 사실(질문 후보)이 max_turn 보다 적음
    selected = [dict(turn=t["turn"], **t["selected"],
                     answer_changed=trace[t["turn"]]["pred"] != trace[t["turn"] - 1]["pred"]) for t in turns]
    masses = [s["option_mass"] for s in trace if s.get("option_mass") is not None]
    prediction = trace[-1]["pred"]
    rec = {
        "method": "conformal_ip", "alpha": alpha, "n_ent_samples": game.n_ent_samples, "max_turn": game.n_iterations,
        "initial_info": init_info, "question": question, "options": options, "answer_idx": gold, "target": case["answer"],
        "queries": list(case["queries"]),
        "turns": turns, "selected_qa": selected, "confidence_trace": trace,
        "stop_reason": stop, "n_turns": len(turns), "n_selected": len(history), "n_patient_questions": len(history),
        "n_not_recorded": sum(s["not_recorded"] for s in selected),
        # 최종 답 = 마지막 기록에서 predictor 사후확률의 argmax (논문 Algorithm 4 의 ŷ)
        "prediction": prediction, "correct": prediction == gold,
        "n_answer_changes": sum(s["answer_changed"] for s in selected),
        "ip_agreement": (sum(s["ip_agrees"] for s in selected) / len(selected)) if selected else None,
        "initial_confidence": trace[0]["confidence"], "final_confidence": trace[-1]["confidence"],
        "initial_gold_prob": trace[0].get("gold_prob"), "final_gold_prob": trace[-1].get("gold_prob"),
        "min_option_mass": V._r(min(masses)) if masses else None,
    }
    log(f"  stop={stop}  turns={len(turns)}  (cannot answer {rec['n_not_recorded']})  "
        f"최종 답={prediction}  gold={gold}  {'O' if rec['correct'] else 'X'}")
    return rec


# ====================================================================== 요약
def summarize(records, max_turn: int) -> dict:
    """한 배정(est / cal)의 결과. run_voa_medqa.summarize 와 같은 이름에 C-IP 지표를 더한다."""
    n = max(len(records), 1)
    ok = [r for r in records if "error" not in r]
    mean = lambda key: sum(r.get(key, 0) or 0 for r in records) / n

    def mean_known(key):
        vals = [r[key] for r in records if r.get(key) is not None]
        return (sum(vals) / len(vals)) if vals else None

    acc_at, cov_at, size_at = [], [], []
    for k in range(max_turn + 1):
        # 턴 k 의 정답률. 질문이 먼저 끝난 케이스는 마지막 예측을 이어 쓴다 (논문 부록 G.9). 실패 케이스는 오답
        acc_at.append(V._r(sum(r["confidence_trace"][min(k, len(r["confidence_trace"]) - 1)]["pred"] == r["answer_idx"]
                               for r in ok) / n))
        steps = [r["confidence_trace"][k] for r in ok if len(r["confidence_trace"]) > k and "pred_set" in r["confidence_trace"][k]]
        cov_at.append(V._r(sum(s["gold_in_set"] for s in steps) / len(steps)) if steps else None)   # 논문 부록 G.11
        size_at.append(V._r(sum(len(s["pred_set"]) for s in steps) / len(steps)) if steps else None)
    picks = [s for r in ok for s in r.get("selected_qa", [])]
    return {
        "n_cases": len(records), "n_errors": len(records) - len(ok),
        "accuracy": mean("correct"),                 # 최종 답 = 마지막 사후확률의 argmax
        "mean_answer_changes": mean("n_answer_changes"),
        "mean_turns": mean("n_turns"), "mean_selected_questions": mean("n_selected"),
        "mean_patient_questions": mean("n_patient_questions"),
        "mean_not_recorded": mean("n_not_recorded"), # 환자가 '답할 수 없음' 으로 답한 질문 수
        "mean_initial_confidence": mean_known("initial_confidence"),
        "mean_final_confidence": mean_known("final_confidence"),
        "mean_initial_gold_prob": mean_known("initial_gold_prob"),
        "mean_final_gold_prob": mean_known("final_gold_prob"),
        "ip_agreement": (sum(s["ip_agrees"] for s in picks) / len(picks)) if picks else None,
        "accuracy_at_turn": acc_at, "coverage_at_turn": cov_at, "mean_set_size_at_turn": size_at,
        "min_option_mass": min((r["min_option_mass"] for r in ok if r.get("min_option_mass") is not None), default=None),
        "stop_reasons": dict(Counter(r.get("stop_reason") for r in records)),
    }


def average(results) -> dict:
    """같은 지표의 평균 (숫자, 숫자 목록은 위치별). 값이 없는(None) 것은 빼고 평균한다.
    min_option_mass 는 최솟값, 개수 사전(stop_reasons)은 평균하지 않는다."""
    out = {}
    for key in results[0]:
        vals = [r.get(key) for r in results]
        if key == "min_option_mass":
            nums = [v for v in vals if v is not None]
            out[key] = min(nums) if nums else None
        elif all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in vals):
            nums = [v for v in vals if v is not None]
            out[key] = (sum(nums) / len(nums)) if nums else None
        elif all(isinstance(v, list) for v in vals):
            cols = []
            for col in zip(*vals):
                nums = [v for v in col if v is not None]
                cols.append(V._r(sum(nums) / len(nums)) if nums else None)
            out[key] = cols
    return out


# ====================================================================== 실행
def main():
    args = parse_args()
    import hf_client
    if not args.mock and not (args.backend == "hf" or (args.backend == "auto" and hf_client.is_local_model(args.model))):
        raise SystemExit(f"C-IP 의 확률은 전체 어휘 logit 에서 구하므로 predictor(--model)는 로컬 모델이어야 합니다: {args.model}\n"
                         "  예) --model llama-3.1-8b / qwen2.5-7b / phi-3-small.  환자(--patient_model)는 API 모델도 됩니다.")
    data_path = resolve_data_path(args.data)                 # 결과 폴더를 만들기 전에 파일부터 확인
    cases = load_cases(str(data_path), args.limit, args.ids)
    if len(cases) < 3:
        raise SystemExit(f"세 그룹(test / est / cal)으로 나누려면 케이스가 3건 이상 필요합니다 (지금 {len(cases)}건)")
    CF, CT, CV, U = import_cip(Path(args.cip_dir))
    Game, Calibration, Converter = make_classes(CF, CT, CV)

    patient_name = args.patient_model or args.model
    model_tag = "mock" if args.mock else hf_client.short_name(args.model)
    config = {"data": str(data_path), "ids": [str(c["id"]) for c in cases], "model": args.model,
              "patient_model": patient_name, "mock": args.mock, "alpha": args.alpha, "alphas": args.alphas,
              "n_ent_samples": args.n_ent_samples, "n_cal_samples": args.n_cal_samples, "max_turn": args.max_turn,
              "split_seed": args.split_seed, "seed": args.seed, "reuse_query_answers": args.reuse_query_answers}
    if args.resume:
        run_dir = Path(args.resume).expanduser()
        saved_path = run_dir / "config.json"
        if not saved_path.is_file():
            raise SystemExit(f"이어 갈 실행 폴더가 아닙니다 (config.json 없음): {run_dir}")
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
        diff = [k for k in CONFIG_KEYS if saved.get(k) != config[k]]
        if diff:
            raise SystemExit(f"--resume: 처음 실행과 설정이 다릅니다: {', '.join(diff)} ({saved_path})")
        exp = saved["exp_name"]
    else:
        exp = args.exp_name or (f"cip_{data_tag(args.data)}_a{args.alpha}_e{args.n_ent_samples}_t{args.max_turn}_"
                                f"{model_tag}")
        run_dir = Path(args.out_dir) / f"{exp}_{datetime.now():%Y%m%d_%H%M%S}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps({"exp_name": exp, **config}, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    log_fh = open(run_dir / "run.log", "a", encoding="utf-8")
    dbg = open(run_dir / "cip_debug.log", "a", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    if args.resume:
        log(f"\n[resume] {datetime.now():%Y-%m-%d %H:%M:%S} 이어서 실행")
    groups = make_groups(cases, args.split_seed)
    (run_dir / "splits.json").write_text(json.dumps({
        "split_seed": args.split_seed,
        "groups": {g: [cases[i]["id"] for i in idx] for g, idx in groups.items()},
        "splits": {f"split{s:02d}": {"test": GROUPS[s - 1],
                                     "runs": [f"est-{a}_cal-{b}" for a, b in pairs(GROUPS[s - 1])]} for s in (1, 2, 3)},
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    predictor, patient, backend = make_clients(args, patient_name, log)
    clients = list({id(c): c for c in (predictor, patient)}.values())
    log(f"[data] {data_path}")
    log(f"[run] {exp} | predictor={predictor.model} patient={patient.model} | cases={len(cases)} "
        f"(G1 {len(groups['G1'])} / G2 {len(groups['G2'])} / G3 {len(groups['G3'])}, split_seed={args.split_seed}) | "
        f"splits={' '.join(f'split{s:02d}' for s in args.splits)} | alpha={args.alpha} n_ent_samples={args.n_ent_samples} "
        f"n_cal_samples={args.n_cal_samples} max_turn={args.max_turn} seed={args.seed}"
        + (" | reuse_query_answers" if args.reuse_query_answers else ""))
    if not args.mock:                                # C-IP 방식: 어떤 토큰의 logit 을 읽는지 남긴다
        ids = {k: predictor.shared.class_token_id(P.CIP_ANSWER_PREFILL, k) for k in cases[0]["options"]}
        log(f"[hf] C-IP 방식 확률: prefill {P.CIP_ANSWER_PREFILL!r} 뒤 선택지 글자 토큰 id {ids}")

    converter = Converter(predictor, args.seed)      # 원본도 질문 후보를 predictor 와 같은 모델로 만든다
    build_query_bank(cases, converter, predictor,
                     Path(args.out_dir) / "cip_query_bank" / f"{data_tag(args.data)}__{model_tag}.jsonl", log, dbg)

    dpath = run_dir / "dialogues.jsonl"
    records = []
    if dpath.is_file():                              # --resume: 끝난 케이스는 두고, 실패한 케이스는 다시 돈다
        with open(dpath, encoding="utf-8") as f:
            records = [r for r in (json.loads(line) for line in f if line.strip()) if "error" not in r]
        dpath.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        log(f"[resume] 끝난 기록 {len(records)}건은 건너뜀")
    done = {(r["split"], r["run"], str(r["id"])) for r in records}

    answer_cache = {} if args.reuse_query_answers else None
    thresholds = {}
    total = sum(2 * len(groups[GROUPS[s - 1]]) for s in args.splits)
    count, t0 = 0, time.time()
    with open(dpath, "a", encoding="utf-8") as out:
        for s in args.splits:
            split, test_g = f"split{s:02d}", GROUPS[s - 1]
            log(f"\n################ {split}: test={test_g} ({len(groups[test_g])}건)")
            for est_g, cal_g in pairs(test_g):
                run = f"est-{est_g}_cal-{cal_g}"
                if cal_g not in thresholds:
                    thresholds[cal_g] = calibrate(Calibration, predictor, [cases[i] for i in groups[cal_g]], args,
                                                  run_dir / "thresholds" / f"cal-{cal_g}.json", cal_g, log, dbg)
                game = Game(predictor, patient, [cases[i] for i in groups[est_g]], thresholds[cal_g], args, answer_cache)
                log(f"\n---- {split} {run}: est={est_g} ({len(groups[est_g])}건), cal={cal_g} ({len(groups[cal_g])}건)")
                for i in groups[test_g]:
                    count += 1
                    case = cases[i]
                    if (split, run, str(case["id"])) in done:
                        continue
                    log(f"\n=== [{count}/{total}] {split} {run} | id={case['id']} | {case['initial_info']}")
                    log(f"  question: {case['question']}")
                    log(f"  options: {case['options']}  (gold: {case['answer_idx']}. {case['answer']})")
                    log(f"  질문 후보 {len(case['queries'])}개 (기록의 사실 {len(case['facts'])}개)")
                    for c in clients:
                        c.start_case()
                        if hasattr(c, "set_case"):
                            c.set_case(case)
                    CF.set_seed(case_seed(args.seed, case["id"]))
                    tc = time.time()
                    head = {"id": case["id"], "split": split, "run": run, "test_group": test_g, "est_group": est_g,
                            "cal_group": cal_g}
                    try:
                        rec = {**head, **converse_cip(game, case, thresholds[cal_g], args.alpha, U, log, dbg)}
                    except (Exception, llm_client.BudgetExceeded) as e:   # 한 케이스 실패가 전체를 멈추지 않게
                        log(f"  !! 실패: {type(e).__name__}: {e}")
                        dbg.write(traceback.format_exc())
                        rec = {**head, "method": "conformal_ip", "answer_idx": case["answer_idx"], "target": case["answer"],
                               "error": f"{type(e).__name__}: {e}", "stop_reason": "error", "prediction": None,
                               "correct": False}
                    rec.update(llm_calls=sum(c.case_calls for c in clients), elapsed_sec=round(time.time() - tc, 1))
                    log(f"  ({rec['elapsed_sec']}s, LLM 호출 {rec['llm_calls']}회)")
                    records.append(rec)
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
                run_recs = [r for r in records if r["split"] == split and r["run"] == run]
                log(f"\n[{split}] {run}: accuracy {summarize(run_recs, args.max_turn)['accuracy']:.4f} ({len(run_recs)}건)")

    # ---- split 별 = 두 배정의 평균, 최종 = split 평균
    split_out = {}
    for s in args.splits:
        split, test_g = f"split{s:02d}", GROUPS[s - 1]
        runs = {}
        for est_g, cal_g in pairs(test_g):
            run = f"est-{est_g}_cal-{cal_g}"
            recs = [r for r in records if r["split"] == split and r["run"] == run]
            if recs:
                runs[run] = summarize(recs, args.max_turn)
        if runs:
            split_out[split] = {"test_group": test_g, **average(list(runs.values())), "runs": runs}
    final = average([{k: v for k, v in m.items() if k not in ("test_group", "runs")} for m in split_out.values()])
    uniq = list({id(c): c for c in clients}.values())
    stats = {k: sum(c.stats()[k] for c in uniq) for k in ("calls", "prompt_tokens", "completion_tokens")}
    summary = {"exp_name": exp, "run_dir": str(run_dir), "data_path": str(data_path),
               "model": predictor.model, "patient_model": patient.model, "backend": backend, "method": "conformal_ip",
               "alpha": args.alpha, "n_ent_samples": args.n_ent_samples, "n_cal_samples": args.n_cal_samples,
               "max_turn": args.max_turn, "split_seed": args.split_seed,
               "groups": {g: len(idx) for g, idx in groups.items()},
               **final,                              # split01~03 의 평균 (각 split = est / cal 교차 두 배정의 평균)
               "n_cases": len({str(r["id"]) for r in records}), "n_records": len(records),
               "n_errors": sum("error" in r for r in records),
               "stop_reasons": dict(Counter(r.get("stop_reason") for r in records)),
               "splits": split_out,
               # cal 그룹별 τ_k (예측 집합에 들어갈 최소 확률 = -qhat), alpha 기준
               "thresholds": {g: {k: V._r(-v[str(args.alpha)]) for k, v in th.items()} for g, th in thresholds.items()},
               "llm": stats, "llm_by_role": {"predictor": predictor.stats(), "patient": patient.stats()}
               if patient is not predictor else None,
               "elapsed_sec": round(time.time() - t0, 1), "args": vars(args)}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    log("\n================ splits ================")
    for split, m in split_out.items():
        parts = " | ".join(f"{run} {r['accuracy']:.4f}" for run, r in m["runs"].items())
        log(f"  {split} (test={m['test_group']}, {m['n_cases']:.0f}건): {parts} → {m['accuracy']:.4f}")
    log("\n================ summary ================")
    skip = {"exp_name", "run_dir", "data_path", "model", "patient_model", "method", "splits", "thresholds", "args",
            "llm_by_role"}
    for k, v in summary.items():
        if k not in skip:
            log(f"{k:>34}: {v}")
    log(f"결과 폴더: {run_dir}")
    log_fh.close()
    dbg.close()


def pairs(test_g: str):
    """test 그룹을 뺀 두 그룹의 (est, cal) 배정 두 가지 (교차)."""
    a, b = [g for g in GROUPS if g != test_g]
    return [(a, b), (b, a)]


if __name__ == "__main__":
    main()
