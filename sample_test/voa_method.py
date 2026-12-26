"""Value_of_answer (VoA): 환자의 실제 응답을 받아 본 뒤, 정답 확신도를 가장 크게 올린 질문을 그 턴의 질문으로 채택한다.

한 케이스의 흐름 (converse_voa)
  1. 시작 정보 = context[0] + question  (question_type=close 이면 선택지도 본다)
  2. 매 턴 doctor_llm 이 지금까지의 정보를 보고
       - 판단하기 충분하면 답변을 내고 끝낸다
       - 아니면 새 질문을 (n_sub_q - 이월된 answered_q 개수)개 만든다
  3. 새 질문마다 patient_llm 의 응답을 받는다 → t_qa   (환자는 run_uot_medqa 와 같은 프롬프트, 기본 mean_tf)
       - yes / no        → 환자 기록에 정보가 있어 답한 질문. 후보가 된다
       - not_recorded    → no_recorded 목록에 넣고, 다음 질문 생성 때 doctor_llm 에게 알려 다시 묻지 않게 한다
                           --include_not_record 이면 이번 턴에 한해 후보도 된다 (응답 'not in my record' 를 그대로 정보로 씀)
  4. 후보(이월된 answered_q + 이번 턴의 yes/no 질문 [+ not_recorded 질문])마다 sub_answer_llm 으로 정답 확신도를 구한다
       t_before_confidence = 지금까지의 정보만 있을 때의 확신도        (t-1 시점)
       t_after_confidence  = 그 질문/응답을 하나 더했을 때의 확신도    (t 시점)
       delta_of_confidence = t_after_confidence - t_before_confidence
     (기본 지표 switch_margin: 예상 정답이 t-1 과 같으면 위 값 그대로, 달라지면 새 답의 확신도에
      t-1 예상 정답의 확신도가 줄어든 양을 더한 값.
      entropy 모드: 같으면 H_t - H_{t-1}, 달라지면 H_t - [c_{t-1}(y_t) - c_t(y_t)].  H = 선택지별 p·log p 의 평균.
      선택지 확률의 변화를 직접 재는 논문별 지표 bayes_surprise, js_surprise, prob_gain, impact, bs_shift,
      belief_change, recon_js, margin_js, state_js 는 confidence_delta 의 설명 참고)
     delta_of_confidence 가 최대인 질문을 채택해 정보에 더한다
  5. 채택되지 않은 후보는 answered_q 로 남아 다음 턴에 (늘어난 정보 기준으로) 다시 비교된다.
     answered_q 에는 환자 기록에 정보가 있어 답을 받은 질문만 들어간다 (not_recorded 질문은 채택되지 않으면 버린다)
  6. doctor_llm 이 충분하다고 하거나 max_turn 에 닿으면 멈춘다.
     최종 답 = 마지막 정보에서 sub_answer_llm 이 낸 예상 정답 (doctor_llm 은 언제 멈출지만 정한다)

--use_answer : 후보 질문의 delta_of_confidence 를 어떤 응답으로 계산하는가
  patient (기본)  위 흐름 그대로. 후보마다 환자의 실제 응답을 먼저 받아 그 응답으로 delta 를 계산한다 (converse_voa)
  guess / q_prob / sampling   환자에게 묻기 전에 delta 의 기댓값으로 질문을 고른다 (converse_voa_expected)
      응답 종류 a ∈ {yes, no, not_recorded} (tf 는 yes, no) 마다 가정 응답("Yes." / "No." / 'No, that is not in my record.')을
      정보에 더했을 때의 delta_a 를 구하고, 질문의 delta_of_confidence = Σ_a w_a · delta_a  (w = 응답 종류의 가중치, 합 1)
        guess    : w_a = 1 / (응답 종류 수)                      세 경우의 단순 평균
        q_prob   : w_a = patient_llm 이 환자 기록 대신 지금까지의 대화(초기 정보 + 채택된 질문/응답)만 보고
                         이 질문에 그 종류의 응답을 낼 확률        질문의 answerability 를 대화만으로 추정
        sampling : w_a = sampling_data 에서 지금까지의 대화와 같은 단어가 가장 많이 겹치는 환자 sampling_k 명에게
                         이 질문을 물었을 때 그 종류의 응답이 나온 비율 (각 환자는 자기 context 를 기록으로 답한다)
      not_recorded 응답은 --include_not_record 가 아니면 정보에 넣지 않으므로 그 경우의 delta 는 0 이다 (정보가 그대로).
      delta 가 가장 큰 질문 하나만 환자에게 실제로 묻고, 그 실제 응답을 정보에 더한다 (턴당 환자 질문 1개).
      실제 응답이 not_recorded 이면 (--include_not_record 가 아닐 때) 채택하지 않고 no_recorded 목록에 넣는다.
      질문을 묻기 전에 고르므로 answered_q 이월은 없다 (매 턴 n_sub_q 개를 새로 만든다).

동시 호출 (VoATask.n_inner, 실행 인자 --n_inner)
  한 턴 안에서 서로 독립인 LLM 호출은 결과에 영향을 주지 않으므로 스레드로 동시에 보낸다 (VoATask.pmap):
    새 질문들의 환자 응답 / 후보(또는 가정 응답)들의 정답 확신도 / q_prob 의 질문별 응답 확률 / sampling 의 표본 환자 응답
  확신도·표본 응답은 먼저 동시에 계산해 케이스 안의 캐시(_conf_cache, _answer_cache)에 넣어 두고(prefetch_*),
  그 뒤의 계산과 기록은 순차 실행과 같은 코드가 캐시에서 읽는다. n_inner = 1 이면 예전과 같은 순차 호출이다.
  케이스 여러 개를 동시에 진행하는 것은 run_voa_medqa.py 가 맡는다 (케이스마다 VoATask 와 호출기를 따로 쓴다).

정답 확신도 (answer_confidence) — EIG / EIS 참고 코드의 get_log_probs 처럼 sub_answer_llm 의 logprobs 를 읽는다
  prior     = sub_answer 프롬프트 + 지금까지의 정보 + question          → 다음 토큰 분포 (t_before)
  posterior = sub_answer 프롬프트 + 지금까지의 정보 + 후보 QA + question → 다음 토큰 분포 (t_after)
  close : sub_answer_llm 이 선택지를 보고 답 글자 1토큰을 낸다. 그 위치의 분포에서 선택지별 확률 p(A~D | 정보)를 만들고,
          --confidence_mode 에 따라 선택지별 confidence c(k) 를 정한다 (option_conf).
          예상 정답 = p 가 가장 큰 선택지, confidence = c(예상 정답)
            logit      (로컬 모델) : C-IP 와 같은 방식. assistant 턴을 {"answer": " 로 시작시키고 다음 토큰의
                                     전체 어휘 logit 에서 선택지 글자 토큰만 골라 softmax.            c(k) = p(k)
            logprob               : 응답의 top_logprobs 에 보이는 선택지 글자 토큰의 확률을 모아 정규화. c(k) = p(k)
            verbalized            : 선택지별 확률을 JSON 으로 말하게 하고 정규화.                      c(k) = p(k)
            entropy               : 로컬 모델은 logit, API 모델은 logprob 과 같은 p 를 쓰고
                                     c(k) = p(k)·log p(k)  (≤ 0. 선택지 합 = -H)
  open  : sub_answer_llm 이 선택지 없이 짧은 답(진단명 등)을 쓴다. 예상 정답 = 생성된 답,
          confidence = 답 토큰들의 평균 확률 exp(mean log p)  (답 길이를 보정한 값). 선택지별 confidence 는 없다
"""
from __future__ import annotations

import heapq
import json
import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

import medqa_prompts as MP            # 환자 프롬프트 (UoT 실험과 동일)
import voa_prompts as P
from llm_client import LogprobsUnsupported

PARSE_RETRIES = 2                     # 의사 응답에서 질문을 못 읽었을 때 다시 요청하는 횟수
# close: 답 글자 1토큰만 읽지만 출력 한도는 넉넉히 준다. gpt-6-luna 는 한도 3에서 3토큰을 다 쓰고도 보이는 토큰(과 logprobs)을
# 하나도 돌려주지 않았다 (2026-11-18 실행). 모델은 글자를 내고 멈추므로 한도를 늘려도 비용은 같다. 글자가 나오는 첫 위치를 쓴다.
LOGPROB_MAX_TOKENS = 16
OPEN_MAX_TOKENS = 32                  # open: 자유 서술 답의 최대 길이
BASE_METRICS = ("switch_margin", "max", "mean")
# 논문별 지표: 선택지 확률 p(k) 의 t-1 → t 변화를 직접 잰다 (식과 출처는 confidence_delta 참고). close 전용이고,
# 어느 confidence_mode 에서나 같은 p 로 계산한다 (mode 는 p 를 읽는 방식만 정한다)
PROB_METRICS = ("bayes_surprise", "js_surprise", "prob_gain", "impact", "bs_shift", "belief_change",
                "recon_js", "margin_js", "state_js")
METRICS = BASE_METRICS + PROB_METRICS                       # --confidence_metric: 확신도 변화량을 계산하는 방식
# 논문별 지표의 설정값. state_tau / state_scale / js_floor 는 실행 인자(--state_tau 등)로 바꾼다
METRIC_PARAMS = {"state_tau": 0.5,      # state_js: t-1 분포의 정규화 엔트로피 h 가 이보다 크면 '불확실', 작으면 '확신' 상태
                 "state_scale": 0.1,    # state_js: 상태 가중 w = sigmoid((h - state_tau) / state_scale)
                 "js_floor": 0.0,       # state_js: JS 가 이보다 작은 변화는 reader 잡음으로 보고 delta 0
                 "prob_floor": 1e-5}    # KL: 확률을 이 값 이상으로 올린 뒤 다시 정규화 (확률 0 에서 발산하지 않게)
MARGIN_EPS = 1e-9                       # margin_js / state_js: 여유(1위와 2위의 확률 차)가 0 일 때의 분모 하한
MODES = ("logit", "logprob", "verbalized", "entropy")       # --confidence_mode: 선택지별 confidence 를 정하는 방식
OPTION_MODES = ("logit", "entropy")                         # 선택지 글자의 확률이 있어야 하는 방식 (close 전용)
ANSWERED = ("yes", "no")              # 환자 기록에 정보가 있어 답한 응답의 라벨. 이 응답을 받은 질문만 answered_q 로 이월된다
                                      # (후보는 이 둘. --include_not_record 이면 그 턴의 not_recorded 질문도 후보)
USE_ANSWER = ("patient", "guess", "q_prob", "sampling")    # --use_answer: 후보 질문의 delta 를 계산할 때 쓰는 응답
# guess / q_prob / sampling 이 응답 종류마다 가정하는 환자 응답 (환자 프롬프트가 요구하는 형식의 가장 짧은 꼴)
HYPOTHETICAL_ANSWER = {"yes": "Yes.", "no": "No.", "not_recorded": MP.NO_INFO_REPLY}


class UseAnswerUnavailable(RuntimeError):
    """--use_answer 방식에 필요한 것(patient_llm 의 logprobs 등)을 쓸 수 없을 때. 케이스마다 반복될 오류라 실행을 멈춘다."""


# ====================================================================== 설정 묶음 + 현재 케이스 상태
class VoATask:
    def __init__(self, args, doctor_llm, patient_llm, sub_answer_llm):
        self.doctor_llm = doctor_llm
        self.patient_llm = patient_llm
        self.sub_answer_llm = sub_answer_llm
        self.n_sub_q = args.n_sub_q                      # 한 턴에 비교할 질문 수 K
        self.max_turn = args.max_turn
        self.min_turn = args.min_turn                    # 이 개수만큼 질문을 채택하기 전에는 답변을 허용하지 않음
        self.question_type = args.question_type          # close: 의사·sub_answer 가 선택지를 봄 | open: 안 봄
        self.answer_type = args.answer_type              # mean_tf: yes/no/not_recorded | tf: yes/no
        # --include_not_record: not_recorded 응답을 받은 질문도 그 턴의 후보로 비교하고, 채택되면 정보에 넣는다 (이월은 안 함)
        self.include_not_record = bool(getattr(args, "include_not_record", False))
        self.patient_sources = list(args.patient_sources)
        # --use_answer: patient = 환자의 실제 응답으로 후보를 비교 / guess, q_prob, sampling = 묻기 전에 delta 의 기댓값으로 비교
        self.use_answer = getattr(args, "use_answer", None) or "patient"
        if self.use_answer not in USE_ANSWER:
            raise ValueError(f"unknown use_answer: {self.use_answer} (가능한 값: {', '.join(USE_ANSWER)})")
        self.sampling_k = int(getattr(args, "sampling_k", None) or 10)      # sampling: 응답 비율을 셀 환자 수
        self.sampler: Optional["PatientSampler"] = None   # sampling: 실행기가 sampling_data 를 읽어 넣는다
        self._answer_cache: Dict[tuple, object] = {}      # sampling: (표본 환자, 질문) 응답, 턴의 표본 환자 목록
        self.confidence_metric = args.confidence_metric  # METRICS 중 하나
        # 논문별 지표의 설정값 (METRIC_PARAMS 의 키. 실행 인자에 없으면 기본값)
        self.metric_params = {k: float(v if getattr(args, k, None) is None else getattr(args, k))
                              for k, v in METRIC_PARAMS.items()}
        if self.metric_params["state_scale"] <= 0:
            raise ValueError("state_scale 은 0 보다 커야 합니다")
        # 선택지별 confidence 를 정하는 방식: logit | logprob | verbalized | entropy (run_voa_medqa.py 는 이 넷만 받는다).
        # auto 는 test_all_info.py 용으로만 남겨 둔다: 로컬 모델 + close 이면 logit, 그 외에는 logprob 을 쓰고
        # 모델이 거부하면 verbalized 로 넘어간다
        local = hasattr(sub_answer_llm, "class_token_probs")
        mode = args.confidence_mode
        if mode == "auto":
            mode = "logit" if (local and self.question_type == "close") else "logprob"
        if mode == "logit" and not local:
            raise ValueError("confidence_mode=logit 은 전체 logit 을 읽을 수 있는 로컬 모델(sub_answer_llm)에서만 쓸 수 있습니다")
        # entropy 모드에서 선택지 확률 p 를 읽는 방식: 로컬 모델은 logit (C-IP), API 모델은 답 글자 토큰의 logprob
        self.entropy_source = "logit" if local else "logprob"
        self.auto_fallback = args.confidence_mode == "auto" and mode == "logprob"
        self.confidence_mode = mode                      # 실제로 쓰는 방식
        self.top_logprobs = args.top_logprobs
        self.fallback_reason: Optional[str] = None       # auto 에서 logprobs 가 거부된 이유
        # 케이스 안에서 서로 독립인 LLM 호출을 동시에 보내는 스레드 수 (1 = 순차. pmap 참고)
        self.n_inner = max(1, int(getattr(args, "n_inner", None) or 1))
        self._pool = None
        self.case: Optional[dict] = None
        self.notes: List[str] = []
        self._conf_cache: Dict[tuple, dict] = {}
        problem = unsupported_setting(self.question_type, self.confidence_metric, self.confidence_mode)
        if problem:
            raise ValueError(problem)

    @property
    def close(self) -> bool:
        return self.question_type == "close"

    def clients(self) -> list:
        return list({id(c): c for c in (self.doctor_llm, self.patient_llm, self.sub_answer_llm)}.values())

    def pmap(self, fn, items) -> list:
        """items 마다 fn(item) 을 부르고 결과를 같은 순서로 돌려준다. n_inner > 1 이면 스레드로 동시에 부른다.
        fn 안에서 다시 pmap 을 부르지 않는다 (같은 스레드 묶음을 겹쳐 쓰면 서로 기다리게 된다).
        오류가 나면 앞쪽 항목의 오류를 그대로 올린다 (BudgetExceeded 포함)."""
        items = list(items)
        if self.n_inner <= 1 or len(items) <= 1:
            return [fn(x) for x in items]
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(max_workers=self.n_inner, thread_name_prefix="voa-inner")
        return list(self._pool.map(fn, items))

    def start_case(self, case: dict) -> None:
        self.case = case
        self.notes = []
        self._conf_cache = {}
        self._answer_cache = {}
        for c in self.clients():
            c.start_case()
            if hasattr(c, "set_case"):
                c.set_case(case)

    def case_calls(self) -> int:
        return sum(c.case_calls for c in self.clients())

    @property
    def letters(self) -> List[str]:
        return list(self.case["options"].keys())

    def options_str(self) -> str:
        return "\n".join(f"{k}. {v}" for k, v in self.case["options"].items())

    def patient_facts(self) -> List[str]:
        """환자가 답할 때 보는 정보 (기본: facts_old + atomic_facts). 같은 문장은 한 번만. (uot_bridge 와 같은 규칙)"""
        c = self.case
        src = {"facts_old": c.get("facts_old") or [], "atomic_facts": c["facts"],
               "context0": [c["initial_info"]] if c["initial_info"] else []}
        out, seen = [], set()
        for name in self.patient_sources:
            for f in src[name]:
                key = _norm(f)
                if key and key not in seen:
                    seen.add(key)
                    out.append(f)
        return out


def unsupported_setting(question_type: str, metric: str, mode: str) -> Optional[str]:
    """계산할 수 없는 설정 조합이면 그 이유를 돌려준다 (가능하면 None)."""
    if question_type == "open" and metric == "switch_margin":
        return ("question_type=open 에서는 confidence_metric=switch_margin 을 쓸 수 없습니다: "
                "선택지가 없으면 한 시점의 예상 정답(임의의 문자열)의 확률을 다른 시점에서 다시 구할 수 없습니다.")
    if question_type == "open" and metric == "mean":
        return ("question_type=open 에서는 confidence_metric=mean 을 쓸 수 없습니다: "
                "선택지가 없어 선택지별 confidence 의 평균을 낼 수 없습니다.")
    if question_type == "open" and metric in PROB_METRICS:
        return (f"question_type=open 에서는 confidence_metric={metric} 을 쓸 수 없습니다: "
                "선택지별 확률의 변화를 재는 지표라 선택지가 필요합니다.")
    if question_type == "open" and mode in OPTION_MODES:
        return (f"question_type=open 에서는 confidence_mode={mode} 를 쓸 수 없습니다: "
                "선택지 글자의 확률을 읽으므로 선택지가 필요합니다 (open 은 logprob 이나 verbalized 를 쓰세요).")
    if metric == "mean" and mode in ("logit", "logprob", "verbalized", "auto"):
        return (f"confidence_metric=mean 은 confidence_mode={mode} 와 함께 쓸 수 없습니다: "
                "선택지별 confidence 가 합 1 로 정규화된 확률이라 평균이 항상 1/선택지 수가 되어 변화량이 0 입니다. "
                "mean 은 confidence_mode=entropy 와 함께 쓰세요 (평균 = -H / 선택지 수).")
    return None


# ====================================================================== 환자 (run_uot_medqa 와 같은 프롬프트·규칙)
def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def is_no_info(answer: str) -> bool:
    """환자 응답이 '기록에 없음' 인지."""
    a = _norm(answer)
    return (not a) or "not in my record" in a


def answer_label(answer: str, answer_type: str) -> str:
    """mean_tf: yes / no / not_recorded,  tf: yes / no.  Yes/No 로 시작하지 않으면 other."""
    if is_no_info(answer):
        return "not_recorded" if answer_type == "mean_tf" else "no"
    m = re.match(r"\s*['\"]?(yes|no)\b", answer, re.I)
    return m.group(1).lower() if m else "other"


def patient_messages(task: VoATask, question: str, record: List[str]) -> List[Dict[str, str]]:
    """환자 프롬프트 (system = 기록, user = 의사의 질문). record = 환자가 보는 문장 목록."""
    facts = "\n".join(f"- {f}" for f in record)
    system = (MP.simulator_prologue_tf.format(facts=facts) if task.answer_type == "tf"
              else MP.simulator_prologue.format(facts=facts, no_info_reply=MP.NO_INFO_REPLY))
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def get_patient_response(task: VoATask, question: str, record: Optional[List[str]] = None,
                         tag: str = "patient") -> Tuple[str, str]:
    """환자 기록만 보고 Yes/No 로 시작해 답한다. 반환: (응답, 라벨).
    record 를 주면 테스트 환자의 기록 대신 그 문장들을 기록으로 쓴다 (use_answer=sampling 의 표본 환자)."""
    tf = task.answer_type == "tf"
    msgs = patient_messages(task, question, task.patient_facts() if record is None else record)
    ans = task.patient_llm.chat(msgs, max_tokens=300, tag=tag).strip()
    if ans and answer_label(ans, task.answer_type) == "other":        # Yes/No 로 시작하지 않으면 한 번 더 요청
        msgs += [{"role": "assistant", "content": ans}, {"role": "user", "content": MP.patient_format_reminder}]
        ans = task.patient_llm.chat(msgs, max_tokens=300, tag=tag).strip() or ans
    ans = ans or ("No." if tf else MP.NO_INFO_REPLY)
    return ans, answer_label(ans, task.answer_type)


# ====================================================================== 의사: 질문 n 개 생성 또는 답변 결정
def _known(info: List[Tuple[str, str]]) -> str:
    return "\n".join(f"Doctor: {q}\nPatient: {a}" for q, a in info) or P.NOTHING_YET


def _bullets(questions: List[str]) -> str:
    return "\n".join(f"- {q}" for q in questions)


def build_doctor_prompt(task: VoATask, info, answered_q: List[str], no_recorded: List[str],
                        n: int, allow_answer: bool) -> str:
    c = task.case
    decision = (P.decision_ask_only if not allow_answer else P.decision_close if task.close else P.decision_open)
    fmt = "\n".join(f"Question {i}: ...?" for i in range(1, min(n, 2) + 1)) + ("\n..." if n > 2 else "")
    return P.doctor_prompt.format(
        initial_info=c["initial_info"], question=c["question"],
        options=P.doctor_options_block.format(options=task.options_str()) if task.close else "",
        known=_known(info),
        answered_q=P.answered_q_block.format(questions=_bullets(answered_q)) if answered_q else "",
        no_recorded=P.no_recorded_block.format(questions=_bullets(no_recorded)) if no_recorded else "",
        decision=decision.format(n=n), n=n, format_lines=fmt)


_Q_LINE = re.compile(r"^[\s#>*\-]*(?:question|q)\s*\d+\s*\**\s*[:.)]\s*(.+)$", re.I)
_NUM_LINE = re.compile(r"^\s*\d+\s*[.)]\s*(.+\?)\s*$")
_ANSWER_LINE = re.compile(r"^[\s#>*\-]*answer\s*\**\s*[:：]\s*(.*)$", re.I)


def parse_doctor(rsp: str) -> Tuple[List[str], Optional[str]]:
    """의사 응답 → (질문 목록, 'ANSWER:' 뒤의 내용 또는 None)."""
    questions, answer = [], None
    for line in rsp.splitlines():
        s = line.strip()
        if not s:
            continue
        m = _Q_LINE.match(s) or _NUM_LINE.match(s)
        if m:
            q = m.group(1).strip().strip("*").strip()
            if q:
                questions.append(q)
            continue
        m = _ANSWER_LINE.match(s)
        if m and answer is None:
            answer = m.group(1).strip().strip("*").strip()
    return questions, answer


def generate_sub_questions(task: VoATask, info, answered_q: List[str], no_recorded: List[str],
                           n: int, allow_answer: bool) -> dict:
    """doctor_llm 에게 새 질문 n 개를 받거나, 판단하기 충분하다는 답변을 받는다.

    반환: {"answer": 답변 문자열 또는 None, "questions": [새 질문 ...]}
    이미 물어본 질문(채택된 질문, answered_q, no_recorded)과 같은 문장은 버린다."""
    seen = {_norm(q) for q in [q for q, _ in info] + list(answered_q) + list(no_recorded)}
    prompt = build_doctor_prompt(task, info, answered_q, no_recorded, n, allow_answer)
    meta = {"n": n, "known": list(info), "asked": [q for q, _ in info] + list(answered_q) + list(no_recorded),
            "allow_answer": allow_answer, "question_type": task.question_type}
    for _ in range(PARSE_RETRIES + 1):
        rsp = task.doctor_llm.chat([{"role": "user", "content": prompt}], max_tokens=600, tag="voa_generate",
                                   meta=meta)
        questions, answer = parse_doctor(rsp)
        fresh: List[str] = []
        for q in questions:
            key = _norm(q)
            if key and key not in seen and key not in {_norm(x) for x in fresh}:
                fresh.append(q)
        if fresh:
            return {"answer": None, "questions": fresh[:n]}
        if answer is not None and allow_answer and not questions:
            return {"answer": answer, "questions": []}
    task.notes.append("generate: 새 질문을 얻지 못함")
    return {"answer": None, "questions": []}


# ====================================================================== sub_answer_llm: 예상 정답과 확신도
def compute_entropy(probs: Dict[str, float]) -> float:
    """Shannon entropy (EIG 참고 코드의 compute_entropy 와 같은 식)."""
    return -sum(p * math.log(p) for p in probs.values() if p > 0)


def _token_letter(token: str, letters: List[str]) -> Optional[str]:
    """'B' / ' B' / 'B.' / '(B' / '**B' → 'B'. 선택지 글자 하나로 정리되지 않으면 None."""
    t = re.sub(r"[^A-Za-z]", "", token)
    return t if len(t) == 1 and t in letters else None


def _info_text(task: VoATask, info) -> str:
    return "\n".join([task.case["initial_info"]] + [f"Doctor: {q}\nPatient: {a}" for q, a in info])


# ---------------------------------------------------------------------- close: 선택지별 확률
def _make_option_conf(task: VoATask, mass: Dict[str, float], mode: str) -> dict:
    """선택지 글자별 확률 질량 → 선택지 안에서 정규화한 분포."""
    letters = task.letters
    total = sum(mass.get(k, 0.0) for k in letters)
    if total <= 0:
        task.notes.append("confidence: 선택지 확률을 읽지 못함 → 균등 분포")
        probs = {k: 1.0 / len(letters) for k in letters}
    else:
        probs = {k: mass.get(k, 0.0) / total for k in letters}
    pred = max(letters, key=lambda k: probs[k])                    # 동률이면 앞 선택지
    return {"mode": mode, "pred": pred, "confidence": probs[pred], "entropy": compute_entropy(probs),
            "probs": probs, "option_conf": dict(probs),            # 선택지별 confidence c(k). logit/logprob/verbalized 는 확률 그대로
            "option_mass": total,
            "missing": [k for k in letters if mass.get(k, 0.0) <= 0]}   # top_logprobs 안에 없던 선택지 (확률 0 으로 둠)


def _entropy_option_conf(conf: dict) -> dict:
    """confidence_mode=entropy: 선택지 확률 p 로 선택지별 confidence c(k) = p(k)·log p(k) 를 만든다.

    p 는 로컬 모델이면 logit 방식(_close_logit), API 모델이면 logprob 방식(_close_logprob)의 선택지 확률이다
    (prob_source 에 남긴다. logprob 은 top_logprobs 에 없던 선택지가 p = 0 → c = 0).
    -p·log p 는 불확실성(엔트로피 항)이라 부호를 뒤집어 '클수록 확신' 이 되게 한다 (선택지 합 = -H, 각 값 ≤ 0).
    예상 정답은 그대로 p 가 가장 큰 선택지이고, confidence = c(예상 정답)."""
    oc = {k: (p * math.log(p) if p > 0 else 0.0) for k, p in conf["probs"].items()}
    return dict(conf, mode="entropy", prob_source=conf["mode"], option_conf=oc, confidence=oc[conf["pred"]])


def _close_logprob(task: VoATask, info, meta) -> dict:
    """답 글자 1토큰의 top_logprobs → 선택지별 확률 (EIG / EIS 참고 코드의 get_log_probs 방식).

    참고 코드는 max_tokens=1, top_logprobs=20 이지만 gpt-6-luna 는 top_logprobs 가 5 까지이고 출력 한도가 작으면
    토큰을 돌려주지 않아, 한도를 LOGPROB_MAX_TOKENS 로 두고 선택지 글자가 나오는 첫 위치를 읽는다."""
    c = task.case
    prompt = P.sub_answer_prompt.format(info=_info_text(task, info), question=c["question"],
                                        options=task.options_str())
    text, positions = task.sub_answer_llm.chat_logprobs(
        [{"role": "user", "content": prompt}], max_tokens=LOGPROB_MAX_TOKENS, top_logprobs=task.top_logprobs,
        tag="voa_confidence", meta=meta)
    mass: Dict[str, float] = {}
    for pos in positions:                                          # 선택지 글자가 나오는 첫 위치
        for tok, p in pos["top"].items():
            letter = _token_letter(tok, task.letters)
            if letter:
                mass[letter] = mass.get(letter, 0.0) + p           # 'B', ' B' 처럼 같은 글자의 토큰은 합친다
        if mass:
            break
    if not mass:                                                   # top_logprobs 에 글자가 없으면 생성된 글자를 쓴다
        letter = parse_letter(text, c)
        if letter:
            task.notes.append("confidence: top_logprobs 에 선택지 글자가 없어 생성된 글자를 확률 1 로 사용")
            mass = {letter: 1.0}
    return _make_option_conf(task, mass, "logprob")


def cip_predictor_messages(task: VoATask, info) -> List[Dict[str, str]]:
    """C-IP 공식 코드의 format_predictor_messages 와 같은 system + user 메시지 (assistant prefill 은 호출 쪽에서 붙인다)."""
    c = task.case
    letters = task.letters
    if info:
        history = P.cip_history_head + "".join(P.cip_history_item.format(q=q, a=a) for q, a in info)
    else:
        history = P.cip_history_empty
    slash = "/".join(letters)
    options = "\n".join(P.cip_option_line.format(letter=k, text=v) for k, v in c["options"].items())
    return [
        {"role": "system", "content": P.cip_predictor_system_prompt.format(first=letters[0], last=letters[-1],
                                                                           letters=slash)},
        {"role": "user", "content": P.cip_predictor_prompt.format(init_info=c["initial_info"], history_lst=history,
                                                                  question=c["question"], options=options,
                                                                  letters=slash)},
    ]


def _close_logit(task: VoATask, info, meta) -> dict:
    """C-IP 와 같은 확률 계산 (로컬 모델): P(y | 정보) = exp(z_y) / Σ_{y'} exp(z_{y'}).

    z 는 assistant 턴을 '{"answer": "' 로 시작시켰을 때 다음 토큰의 logit 이고, 합은 선택지 글자 토큰에 대해서만 낸다.
    전체 어휘 logit 을 읽으므로 top-K 밖이라 안 보이는 선택지가 없다. 함께 기록하는 값
      option_mass  : 전체 어휘 확률 중 선택지 글자 토큰이 차지하는 합 (낮으면 모델이 글자 대신 다른 토큰을 내려는 것)
      class_logits : 선택지별 원래 logit
      class_ranks  : 전체 어휘에서 선택지 글자 토큰의 순위 (top-5 / top-20 접근을 사후에 흉내 낼 때 사용)"""
    out = task.sub_answer_llm.class_token_probs(cip_predictor_messages(task, info), P.CIP_ANSWER_PREFILL,
                                                task.letters, tag="voa_confidence_logit", meta=meta)
    conf = _make_option_conf(task, out["probs"], "logit")
    conf.update(option_mass=out["mass"], missing=[], class_logits=out["logits"], class_ranks=out["ranks"])
    return conf


def _json_objects(rsp: str):
    for m in re.finditer(r"\{[^{}]*\}", rsp or "", re.S):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield obj


def _close_verbalized(task: VoATask, info, meta) -> dict:
    """logprobs 를 쓸 수 없을 때: 선택지별 확률을 JSON 으로 말하게 한다."""
    c = task.case
    letters = task.letters
    example = json.dumps({k: round(1.0 / len(letters), 2) for k in letters})
    prompt = P.sub_answer_verbalized_prompt.format(info=_info_text(task, info), question=c["question"],
                                                   options=task.options_str(), example=example)
    rsp = task.sub_answer_llm.chat([{"role": "user", "content": prompt}], max_tokens=120,
                                   tag="voa_confidence_verbalized", meta=meta)
    mass: Dict[str, float] = {}
    for obj in _json_objects(rsp):
        for k, v in obj.items():
            letter = _token_letter(str(k), letters)
            try:
                if letter:
                    mass[letter] = max(float(v), 0.0)
            except (TypeError, ValueError):
                continue
        if mass:
            break
    return _make_option_conf(task, mass, "verbalized")


# ---------------------------------------------------------------------- open: 자유 서술 답의 토큰 확률
def _first_line(text: str) -> str:
    lines = (text or "").strip().splitlines()
    return lines[0].strip().rstrip(".").strip() if lines else ""


def _open_logprob(task: VoATask, info, meta) -> dict:
    """선택지 없이 짧은 답을 생성시키고 답 토큰들의 확률을 읽는다.

    confidence       = 답 토큰들의 평균 확률 exp(mean log p)   (답 길이를 보정한 값)
    answer_prob      = 답 토큰 확률의 곱 (답 전체의 확률)                       — 기록용
    first_token_prob = 답 첫 토큰의 확률 (EIG 참고 코드가 읽는 위치)            — 기록용
    entropy          = 답 토큰 위치마다의 top_logprobs 엔트로피의 평균
    답의 첫 줄만 쓰고, 공백·문장부호만 있는 토큰은 뺀다."""
    c = task.case
    prompt = P.sub_answer_open_prompt.format(info=_info_text(task, info), question=c["question"])
    text, positions = task.sub_answer_llm.chat_logprobs(
        [{"role": "user", "content": prompt}], max_tokens=OPEN_MAX_TOKENS, top_logprobs=task.top_logprobs,
        tag="voa_confidence_open", meta=meta)
    line = []
    for pos in positions:
        if "\n" in pos["token"] and line:                          # 첫 줄까지만
            break
        line.append(pos)
    toks = [pos for pos in line if any(ch.isalnum() for ch in pos["token"])]
    answer = _first_line(text)
    if not toks:
        task.notes.append("confidence(open): 답 토큰을 읽지 못함 → 확신도 0")
        return {"mode": "logprob", "pred": answer, "confidence": 0.0, "entropy": 0.0, "probs": None,
                "option_conf": None, "answer_prob": 0.0, "first_token_prob": 0.0, "tokens": []}
    logs = [math.log(max(pos["prob"], 1e-12)) for pos in toks]
    return {"mode": "logprob", "pred": answer,
            "confidence": math.exp(sum(logs) / len(logs)),
            "entropy": sum(compute_entropy(pos["top"]) for pos in toks) / len(toks),
            "probs": None, "option_conf": None,
            "answer_prob": math.exp(sum(logs)), "first_token_prob": toks[0]["prob"],
            "tokens": [(pos["token"], pos["prob"]) for pos in toks]}


def _open_verbalized(task: VoATask, info, meta) -> dict:
    """logprobs 를 쓸 수 없을 때 (open): 답과 그 답이 맞을 확률을 JSON 으로 말하게 한다."""
    c = task.case
    example = json.dumps({"answer": "...", "probability": 0.7})
    prompt = P.sub_answer_open_verbalized_prompt.format(info=_info_text(task, info), question=c["question"],
                                                        example=example)
    rsp = task.sub_answer_llm.chat([{"role": "user", "content": prompt}], max_tokens=120,
                                   tag="voa_confidence_open_verbalized", meta=meta)
    answer, prob = "", None
    for obj in _json_objects(rsp):
        try:
            prob = min(max(float(obj.get("probability")), 0.0), 1.0)
        except (TypeError, ValueError):
            continue
        answer = str(obj.get("answer") or "").strip()
        break
    if prob is None:
        task.notes.append("confidence(open): 확률을 읽지 못함 → 확신도 0")
        answer, prob = _first_line(rsp), 0.0
    return {"mode": "verbalized", "pred": answer, "confidence": prob, "entropy": None, "probs": None,
            "option_conf": None, "answer_prob": None, "first_token_prob": None, "tokens": []}


def answer_confidence(task: VoATask, info) -> dict:
    """정보(초기 정보 + 질문/응답 목록)가 주어졌을 때 sub_answer_llm 의 예상 정답과 확신도.

    공통 : "pred"(예상 정답), "confidence"(예상 정답의 confidence), "entropy"(선택지 분포의 엔트로피), "mode"(계산 방식)
    close: "probs"({글자: 확률}), "option_conf"({글자: confidence}. entropy 모드만 확률과 다름),
           "option_mass"(정규화 전 선택지 글자에 실린 확률 합)
    open : "probs"=None, "option_conf"=None, "answer_prob", "first_token_prob", "tokens"([(토큰, 확률) ...])
    같은 정보에 대해서는 한 번만 계산한다 (턴 t 의 t_before = 턴 t-1 에서 채택된 질문의 t_after)."""
    key = tuple(info)
    if key in task._conf_cache:
        return task._conf_cache[key]
    meta = {"qa": list(info)}
    conf = None
    if task.confidence_mode == "logit":
        conf = _close_logit(task, info, meta)
    elif task.confidence_mode == "entropy":                       # p: 로컬 모델은 logit, API 모델은 logprob
        base = _close_logit if task.entropy_source == "logit" else _close_logprob
        conf = _entropy_option_conf(base(task, info, meta))
    elif task.confidence_mode == "logprob":
        try:
            conf = (_close_logprob if task.close else _open_logprob)(task, info, meta)
        except LogprobsUnsupported as e:
            if not task.auto_fallback:
                raise
            task.confidence_mode = "verbalized"
            task.fallback_reason = str(e)
            print(f"[VoA] 경고: logprobs 를 쓸 수 없어 verbalized 방식으로 바꿉니다: {str(e)[:200]}", flush=True)
            problem = unsupported_setting(task.question_type, task.confidence_metric, task.confidence_mode)
            if problem:
                raise ValueError(problem) from e
    if conf is None:
        conf = (_close_verbalized if task.close else _open_verbalized)(task, info, meta)
    task._conf_cache[key] = conf
    return conf


def prefetch_confidence(task: VoATask, infos) -> None:
    """정보 여러 개의 확신도를 미리 동시에 계산해 캐시에 넣는다 (task.pmap). 그 뒤의 answer_confidence 는 캐시에서 읽는다.
    n_inner = 1 이면 순서대로 한 번씩 계산하므로 호출 순서·횟수가 예전과 같다."""
    todo = [key for key in dict.fromkeys(tuple(i) for i in infos) if key not in task._conf_cache]
    task.pmap(lambda key: answer_confidence(task, list(key)), todo)


# ---------------------------------------------------------------------- 논문별 지표: 선택지 확률의 변화량 (close)
def _floored(probs: Dict[str, float], floor: float) -> Dict[str, float]:
    """확률을 floor 이상으로 올린 뒤 다시 정규화한다 (KL 이 확률 0 에서 발산하지 않게)."""
    raised = {k: max(v, floor) for k, v in probs.items()}
    total = sum(raised.values())
    return {k: v / total for k, v in raised.items()}


def kl_divergence(post: Dict[str, float], prior: Dict[str, float], floor: float = METRIC_PARAMS["prob_floor"]) -> float:
    """KL(post ‖ prior) = Σ_k post(k)·log[post(k) / prior(k)]  (자연로그. 두 분포에 floor 를 적용한 뒤 계산)."""
    q, p = _floored(post, floor), _floored(prior, floor)
    return max(sum(q[k] * math.log(q[k] / p[k]) for k in q), 0.0)


def js_terms(prior: Dict[str, float], post: Dict[str, float]) -> Dict[str, float]:
    """Jensen-Shannon divergence 의 선택지별 항. 각 항은 0 이상이고 합이 JS(prior, post) ≤ log 2 다 (확률 0 에서도 정의됨).

    js_k = ½·[p_k·log(2p_k / (p_k + q_k)) + q_k·log(2q_k / (p_k + q_k))]"""
    out = {}
    for k, p in prior.items():
        q = post[k]
        term = 0.0
        if p > 0:
            term += 0.5 * p * math.log(2 * p / (p + q))
        if q > 0:
            term += 0.5 * q * math.log(2 * q / (p + q))
        out[k] = max(term, 0.0)                                    # 부동소수 오차로 생기는 -1e-17 같은 값을 막는다
    return out


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def prob_change(before: dict, after: dict, params: Optional[dict] = None) -> dict:
    """선택지 확률 P (t-1) → Q (t) 의 변화를 논문별 지표가 쓰는 값으로 정리한다 (close 전용. 식은 confidence_delta 참고).

    entropy 모드에서도 c = p·log p 가 아니라 확률 p ("probs") 로 계산한다."""
    if before.get("probs") is None or after.get("probs") is None:
        raise ValueError("논문별 지표는 선택지별 확률이 있을 때(close)만 계산할 수 있습니다")
    par = dict(METRIC_PARAMS, **(params or {}))
    P, Q = before["probs"], after["probs"]
    prev, new = before["pred"], after["pred"]                      # a* (t-1 예상 정답), â (t 예상 정답)
    log_n = math.log(len(P)) if len(P) > 1 else 1.0
    kl = kl_divergence(Q, P, par["prob_floor"])
    terms = js_terms(P, Q)
    js = sum(terms.values())
    signed = {k: (terms[k] if Q[k] > P[k] else -terms[k]) for k in P}       # d_k = sgn(q_k - p_k)·js_k
    recon = max(-signed[prev], 0.0) + sum(max(signed[k], 0.0) for k in P if k != prev)   # R: a* 의 하락 + 다른 선택지의 상승
    m0 = P[prev] - max((v for k, v in P.items() if k != prev), default=0.0)  # a* 의 여유 (t-1)
    m1 = Q[prev] - max((v for k, v in Q.items() if k != prev), default=0.0)  # a* 의 여유 (t). 0 이하이면 단독 1위가 아님
    used = (m0 - m1) / max(m0, MARGIN_EPS) if m1 < m0 else -(m1 - m0) / max(1.0 - m0, MARGIN_EPS)
    gate = min(1.0, max(0.0, used))                                # κ: 여유가 깎인 비율 (답이 바뀌면 1, 여유가 늘면 0)
    h = compute_entropy(P) / log_n                                 # 정규화 엔트로피 (0 = 한 선택지에 몰림, 1 = 균등)
    w = _sigmoid((h - par["state_tau"]) / par["state_scale"])
    drop = max(compute_entropy(P) - compute_entropy(Q), 0.0) / log_n
    state = 0.0 if js < par["js_floor"] else w * drop + (1.0 - w) * gate * recon / math.log(2)
    return {"prev": prev, "new": new, "changed": new != prev, "p_prev": P[prev], "p_new": Q[new],
            "kl": kl, "js": js, "js_terms": terms, "signed_js": signed, "recon": recon, "consol": js - recon,
            "impact": sum(abs(Q[k] - P[k]) for k in P), "belief_change": abs(Q[prev] - P[prev]),
            "margin_before": m0, "margin_after": m1, "margin_used": used, "gate": gate,
            "h_before": h, "state_weight": w, "entropy_drop": drop, "state": state}


def prob_metric_delta(before: dict, after: dict, metric: str, params: Optional[dict] = None) -> Tuple[float, float, float]:
    """논문별 지표의 (t-1 예상 정답의 확률, t 예상 정답의 확률, delta)."""
    c = prob_change(before, after, params)
    if metric == "bayes_surprise":
        delta = c["kl"]
    elif metric == "js_surprise":
        delta = c["js"]
    elif metric == "prob_gain":
        delta = c["p_new"] - c["p_prev"]
    elif metric == "impact":
        delta = c["impact"]
    elif metric == "bs_shift":
        delta = c["kl"] if c["changed"] else 0.0
    elif metric == "belief_change":
        delta = c["belief_change"]
    elif metric == "recon_js":
        delta = c["recon"]
    elif metric == "margin_js":
        delta = c["gate"] * c["recon"]
    elif metric == "state_js":
        delta = c["state"]
    else:
        raise ValueError(f"unknown confidence_metric: {metric}")
    return c["p_prev"], c["p_new"], delta


def confidence_delta(before: dict, after: dict, metric: str,
                     params: Optional[dict] = None) -> Tuple[float, float, float]:
    """(t_before_confidence, t_after_confidence, delta_of_confidence).  c(k) = 선택지별 confidence (option_conf)

    switch_margin : 예상 정답이 같은지 달라졌는지에 따라 나눠 계산한다  (close 전용, 기본값)
                    (a* = t-1 예상 정답 y_{t-1}, â = t 예상 정답 y_t)
                    logit / logprob / verbalized:
                      같음   → c_after(â) - c_before(a*)                                (= max 와 같음)
                      달라짐 → c_after(â) + [c_before(a*) - c_after(a*)]
                               즉 새 답의 확신도에, QA 를 더하면서 t-1 예상 정답의 확신도가 줄어든 양을 더한 값.
                               항상 c_before(a*) 이상 2 이하다 (같음의 경우는 1 - c_before(a*) 이하)
                    entropy  (H = mean_k c(k) = -엔트로피 / 선택지 수. c(k) = p·log p 라 클수록 확신):
                      같음   → H_after - H_before                                       (= mean 과 같음, 엔트로피 감소)
                      달라짐 → H_after - [c_before(â) - c_after(â)]
                               = [c_after(â) - c_before(â)] - 엔트로피_after / 선택지 수
                               즉 바뀐 답 â 의 확신도 변화가 t 시점의 평균 불확실성보다 크면 delta > 0
    max           : 각 시점 예상 정답의 confidence  c_after(â) - c_before(a*)
                    (close: 선택지 글자 확률 (entropy 모드는 p·log p), open: 답 토큰 평균 확률 / verbalized 확률)
    mean          : 선택지별 confidence 의 평균  mean_k c_after(k) - mean_k c_before(k)   (close + entropy 모드 전용)
                    entropy 모드에서 평균 = -H / 선택지 수 이므로 delta = [H(before) - H(after)] / 선택지 수 (엔트로피 감소)

    논문별 지표 (PROB_METRICS, close 전용): 선택지 확률 P = p_{t-1}, Q = p_t 의 변화를 직접 잰다. 어느 confidence_mode
    에서나 같은 확률로 계산하고 (entropy 모드의 c = p·log p 가 아니라 p), t_before / t_after 자리에는 각 시점 예상 정답의
    확률 p(a*), q(â) 를 돌려준다. 로그는 자연로그, params 는 METRIC_PARAMS 의 키.
      bayes_surprise : KL(Q ‖ P) = Σ_k q_k·log(q_k / p_k)       Itti & Baldi (NIPS 2005) 의 Bayesian surprise
                       (p, q 를 prob_floor 이상으로 올려 다시 정규화한 뒤 계산. top_logprobs 에 없던 선택지의 p = 0 대비)
      js_surprise    : JS(P, Q) = Σ_k js_k  (0 ~ log 2)          SPIKE-RL (ICLR 2026) 이 쓴 유계 surprise
      prob_gain      : max_k q_k - max_k p_k                    Nelson (2005) 의 probability gain
                       (logit / logprob / verbalized 의 max 와 같은 값)
      impact         : Σ_k |q_k - p_k|  (0 ~ 2)                 Nelson (2005) 의 impact
      bs_shift       : â ≠ a* 이면 KL(Q ‖ P), 같으면 0          AutoDiscovery (NeurIPS 2025) 의 Bayesian surprise under
                       belief shift. 이진 믿음이 0.5 경계를 넘는 조건을 예상 정답이 바뀌는 조건으로 옮겼다
      belief_change  : |q(a*) - p(a*)|                          AutoDiscovery 개정판 부록 / Agarwal 외 (2026) 의 평균 믿음
                       변화. 믿음 = 't-1 예상 정답 a* 가 맞다' 의 확률
      recon_js       : R = [-d(a*)]₊ + Σ_{k≠a*} [d_k]₊,  d_k = sgn(q_k - p_k)·js_k
                       JS 중 a* 의 하락과 다른 선택지의 상승이 만든 부분 (나머지 C = JS - R 은 a* 의 상승과 다른 선택지의 하락).
                       선택지별 부호 벡터 d 는 Surprise Calibration (EMNLP 2025) 의 class 별 surprise 에서 온 생각이다
      margin_js      : κ·R,  κ = min(1, max(0, r))
                       r = (m - m′) / m  (m′ < m),  -(m′ - m) / (1 - m)  (m′ ≥ m)
                       m = p(a*) - max_{k≠a*} p_k,  m′ = q(a*) - max_{k≠a*} q_k   (a* 의 여유)
                       r ≥ 1 ⇔ a* 가 더는 단독 1위가 아님. bs_shift 의 0/1 조건을 여유가 깎인 비율로 연속화한 것
      state_js       : w·[H(P) - H(Q)]₊ / log n + (1 - w)·κ·R / log 2      (JS < js_floor 이면 0)
                       w = sigmoid((h - state_tau) / state_scale),  h = H(P) / log n,  n = 선택지 수
                       t-1 분포가 불확실하면(h 큼) 엔트로피 감소를, 확신 상태이면(h 작음) a* 에 도전하는 변화를 본다
    계산할 수 없는 조합이면 ValueError."""
    if metric in PROB_METRICS:
        return prob_metric_delta(before, after, metric, params)
    if metric == "switch_margin":
        if before["option_conf"] is None or after["option_conf"] is None:
            raise ValueError("switch_margin 은 선택지별 confidence 가 있을 때(close)만 계산할 수 있습니다")
        if before["mode"] == "entropy" and after["mode"] == "entropy":
            b = sum(before["option_conf"].values()) / len(before["option_conf"])   # H_{t-1}
            a = sum(after["option_conf"].values()) / len(after["option_conf"])     # H_t
            if after["pred"] != before["pred"]:                    # 예상 정답이 달라짐: H_t - (바뀐 답 â 의 c 감소량)
                new = after["pred"]
                return b, a, a - (before["option_conf"][new] - after["option_conf"][new])
            return b, a, a - b
        b, a = before["confidence"], after["confidence"]
        if after["pred"] != before["pred"]:                        # 예상 정답이 달라짐: 새 답의 확신도 + t-1 예상 정답의 확신도 감소량
            prev = before["pred"]
            return b, a, a + (before["option_conf"][prev] - after["option_conf"][prev])
        return b, a, a - b
    if metric == "max":
        b, a = before["confidence"], after["confidence"]
    elif metric == "mean":
        if before["option_conf"] is None or after["option_conf"] is None:
            raise ValueError("mean 은 선택지별 confidence 가 있을 때(close)만 계산할 수 있습니다")
        if before["mode"] != "entropy" or after["mode"] != "entropy":
            raise ValueError("mean 은 confidence_mode=entropy 에서만 의미가 있습니다 (확률의 평균은 항상 1/선택지 수)")
        b = sum(before["option_conf"].values()) / len(before["option_conf"])
        a = sum(after["option_conf"].values()) / len(after["option_conf"])
    else:
        raise ValueError(f"unknown confidence_metric: {metric}")
    return b, a, a - b


def all_deltas(before: dict, after: dict, params: Optional[dict] = None) -> Dict[str, Optional[float]]:
    """모든 지표(METRICS)의 delta. 계산할 수 없는 지표는 None."""
    out: Dict[str, Optional[float]] = {}
    for m in METRICS:
        try:
            out[m] = _r(confidence_delta(before, after, m, params)[2])
        except ValueError:
            out[m] = None
    return out


def answer_changed(before: dict, after: dict) -> bool:
    """t-1 시점 예상 정답과 후보 QA 를 더한 뒤(t 시점)의 예상 정답이 다른지. open 은 생성된 답 문자열을 비교한다."""
    if before["probs"] is not None and after["probs"] is not None:
        return after["pred"] != before["pred"]
    return _norm(after["pred"]) != _norm(before["pred"])


def prev_answer_shift(before: dict, after: dict) -> Tuple[Optional[float], Optional[float]]:
    """t-1 시점 예상 정답 a* 가 후보 QA 를 더한 정보에서 갖는 확신도와 그 감소량 (c_after(a*), c_before(a*) - c_after(a*)).
    logit/logprob/verbalized 의 switch_margin 이 쓰는 값과 같다 (c = 선택지별 confidence. entropy 모드의 switch_margin 은
    t 예상 정답의 값을 쓴다). 선택지별 confidence 가 없으면(open) (None, None)."""
    if before["option_conf"] is None or after["option_conf"] is None:
        return None, None
    a = before["pred"]
    return after["option_conf"][a], before["option_conf"][a] - after["option_conf"][a]


def target_token_gain(before: dict, after: dict) -> Optional[dict]:
    """EIS 참고 코드(compute_prompt_influence)와 같은 계산: 같은 target 토큰의 확률을 prior 와 posterior 에서 비교한다.

    target = 후보 QA 를 더한 뒤의 예상 정답(선택지 글자), prior = before, posterior = after.
    확률은 선택지 글자 토큰의 확률을 선택지 안에서 정규화한 값이다. target 이 한쪽 top_logprobs 에 없으면
    확률 0 으로 계산하지 않고 error 로 남긴다 (참고 코드와 같음). 선택지 확률이 없으면(open) None."""
    if before["probs"] is None or after["probs"] is None:
        return None
    target = after["pred"]
    pb, pa = before["probs"][target], after["probs"][target]
    if pb <= 0 or pa <= 0:
        return {"target_token": target, "error": "target missing from top_logprobs"}
    return {"target_token": target, "prob_before": _r(pb), "prob_after": _r(pa),
            "log_prob_gain": _r(math.log(pa) - math.log(pb)), "probability_ratio": _r(pa / pb)}


# ====================================================================== 의사: 최종 답 (선택지 글자)
def parse_letter(rsp: str, case: dict) -> Optional[str]:
    letters = list(case["options"].keys())
    s = (rsp or "").strip()
    m = re.match(r"^\W*([A-Za-z])\b", s)                           # 'B', 'B.', '(B) ...'
    if m and m.group(1).upper() in letters:
        return m.group(1).upper()
    ns = f" {_norm(s)} "
    hits = [k for k, v in case["options"].items() if _norm(v) and f" {_norm(v)} " in ns]
    if len(hits) == 1:                                             # 선택지 이름을 그대로 쓴 경우
        return hits[0]
    m = re.search(r"\b([A-Z])\b", s)
    return m.group(1) if m and m.group(1) in letters else None


def option_by_name(text: str, case: dict) -> Optional[str]:
    """답이 선택지 이름과 같거나 선택지 이름 하나만 담고 있으면 그 글자."""
    n = _norm(text or "")
    if not n:
        return None
    names = {k: _norm(v) for k, v in case["options"].items()}
    exact = [k for k, v in names.items() if v == n]
    if len(exact) == 1:
        return exact[0]
    hits = [k for k, v in names.items() if v and f" {v} " in f" {n} "]
    return hits[0] if len(hits) == 1 else None


def match_answer_to_option(task: VoATask, answer: str) -> Optional[str]:
    """open: sub_answer_llm 이 선택지 없이 쓴 답을 선택지 글자로 바꾼다 (채점용. 답 자체는 바꾸지 않는다).

    선택지 이름과 그대로 맞으면 코드로 정하고, 아니면 같은 뜻의 선택지를 묻는다 (환자 정보는 주지 않음).
    맞는 선택지가 없으면 None."""
    c = task.case
    letter = option_by_name(answer, c)
    if letter or not (answer or "").strip():
        return letter
    prompt = P.answer_match_prompt.format(answer=answer, options=task.options_str())
    rsp = task.sub_answer_llm.chat([{"role": "user", "content": prompt}], max_tokens=10, tag="voa_match",
                                   meta={"answer": answer}).strip()
    if re.match(r"^\W*none\b", rsp, re.I):
        return None
    return parse_letter(rsp, c)


# ====================================================================== 기록용
def _r(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(float(x), 4)


def _conf_record(conf: dict, gold: str) -> dict:
    rec = {"pred": conf["pred"], "confidence": _r(conf["confidence"]), "entropy": _r(conf["entropy"])}
    if conf["probs"] is not None:                                  # close
        rec.update(probs={k: _r(v) for k, v in conf["probs"].items()},
                   gold_prob=_r(conf["probs"].get(gold, 0.0)),    # 평가용 (질문 선택에는 쓰지 않음)
                   option_mass=_r(conf["option_mass"]))
        if conf.get("missing"):
            rec["missing_options"] = list(conf["missing"])
        if conf["option_conf"] != conf["probs"]:                   # entropy 모드: 선택지별 confidence p·log p
            rec["option_conf"] = {k: _r(v) for k, v in conf["option_conf"].items()}
        if conf.get("prob_source"):                                # entropy 모드: p 를 읽은 방식 (logit | logprob)
            rec["prob_source"] = conf["prob_source"]
        if conf.get("class_logits") is not None:                   # logit / entropy 방식 (로컬 모델)
            rec["class_logits"] = {k: _r(v) for k, v in conf["class_logits"].items()}
            rec["class_ranks"] = dict(conf["class_ranks"])
    else:                                                          # open
        rec.update(answer_prob=_r(conf["answer_prob"]), first_token_prob=_r(conf["first_token_prob"]),
                   tokens=[[tok, _r(p)] for tok, p in conf["tokens"]])
    return rec


def _fmt_conf(conf: dict) -> str:
    if conf["probs"] is not None:
        return " ".join(f"{k}={v:.2f}" for k, v in conf["probs"].items())
    if conf["answer_prob"] is None:
        return "verbalized"
    return f"answer_prob={conf['answer_prob']:.3f} first_token={conf['first_token_prob']:.3f} n_tok={len(conf['tokens'])}"


# ====================================================================== 한 케이스
def converse_voa(task: VoATask, case: dict, log) -> dict:
    if task.use_answer != "patient":          # guess / q_prob / sampling: 묻기 전에 delta 의 기댓값으로 고른다
        return converse_voa_expected(task, case, log)
    task.start_case(case)
    gold = case["answer_idx"]
    metric = task.confidence_metric

    info: List[Tuple[str, str]] = []          # 채택된 (질문, 응답) = 의사가 가진 정보
    answered_q: List[dict] = []               # 환자가 기록을 보고 답했지만(yes/no) 아직 채택되지 않은 질문. 다음 턴에 다시 비교
    no_recorded: List[str] = []               # 환자 기록에 없어 답을 못 받은 질문. 이월하지 않고 다시 묻지도 않는다
    turns: List[dict] = []
    all_qa: List[dict] = []                   # 환자에게 물어본 모든 질문/응답
    stop, doctor_answer, answer_turn = "max_turn", None, None

    before = answer_confidence(task, info)    # t=0: 초기 정보만 있을 때
    trace = [dict(turn=0, **_conf_record(before, gold))]
    log(f"  [0] 예상 정답 {before['pred']!r} (confidence {before['confidence']:.3f})  {_fmt_conf(before)}")

    for t in range(1, task.max_turn + 1):
        # ---- 2. 새 질문 생성 (또는 답변 결정). 이월된 answered_q 만큼 적게 만든다
        n_new = max(task.n_sub_q - len(answered_q), 0)
        gen = {"answer": None, "questions": []}
        if n_new:
            gen = generate_sub_questions(task, info, [c["question"] for c in answered_q], no_recorded, n_new,
                                         allow_answer=len(info) >= task.min_turn)
        if gen["answer"] is not None:
            stop, doctor_answer, answer_turn = "doctor_sufficient", gen["answer"], t
            log(f"  [{t}] doctor_llm: 판단하기 충분 → ANSWER: {doctor_answer}")
            break
        if not gen["questions"] and not answered_q:
            stop = "no_question"
            log(f"  [{t}] doctor_llm 이 새 질문을 만들지 못했고 이월된 질문도 없음 → 종료")
            break

        # ---- 3. 새 질문마다 환자 응답 (t_qa). 질문끼리 독립이라 동시에 묻는다 (n_inner)
        t_qa = [{"question": q, "answer": a, "label": label}
                for q, (a, label) in zip(gen["questions"],
                                         task.pmap(lambda q: get_patient_response(task, q), gen["questions"]))]
        all_qa += t_qa
        carried = list(answered_q)
        # 후보 = 이월된 answered_q + 이번 턴에 환자가 기록을 보고 답한(yes/no) 질문
        #        (+ --include_not_record: 이번 턴의 not_recorded 질문. 채택되지 않으면 이월하지 않는다)
        cand_labels = ANSWERED + (("not_recorded",) if task.include_not_record else ())
        candidates = carried + [dict(x, born_turn=t) for x in t_qa if x["label"] in cand_labels]
        for x in t_qa:
            if x["label"] not in ANSWERED:                         # not_recorded (드물게 other) → 이월하지 않고 다시 묻지 않을 목록으로
                no_recorded.append(x["question"])
                if x["label"] == "other":
                    task.notes.append(f"Yes/No 로 시작하지 않은 응답 → 후보에서 제외: {x['question']}")

        # ---- 4. 후보마다 정답 확신도 변화 (delta_of_confidence). 확신도는 먼저 동시에 계산해 둔다 (n_inner)
        prefetch_confidence(task, [info + [(c["question"], c["answer"])] for c in candidates])
        rows = []
        for c in candidates:
            after = answer_confidence(task, info + [(c["question"], c["answer"])])
            b, a, d = confidence_delta(before, after, metric, task.metric_params)
            prev_after, prev_drop = prev_answer_shift(before, after)
            rows.append({"cand": c, "after": after, "t_after_confidence": a, "delta_of_confidence": d,
                         "changed": answer_changed(before, after),
                         "prev_after": prev_after, "prev_drop": prev_drop,
                         "deltas": all_deltas(before, after, task.metric_params)})
        best = max(rows, key=lambda r: r["delta_of_confidence"]) if rows else None   # 동률이면 먼저 나온 후보
        t_before_confidence = confidence_delta(before, before, metric, task.metric_params)[0]

        turn = {
            "turn": t, "n_answered_q_carried": len(carried), "n_new_requested": n_new,
            "t_qa": t_qa,
            "t_before": dict(_conf_record(before, gold), t_before_confidence=_r(t_before_confidence)),
            "candidates": [{
                "question": r["cand"]["question"], "answer": r["cand"]["answer"], "label": r["cand"]["label"],
                "born_turn": r["cand"]["born_turn"], "carried": r["cand"]["born_turn"] < t,
                **_conf_record(r["after"], gold),
                "t_after_confidence": _r(r["t_after_confidence"]),
                "delta_of_confidence": _r(r["delta_of_confidence"]),
                # 예상 정답이 t-1 시점과 달라졌는지, t-1 예상 정답이 이 QA 를 더한 정보에서 갖는 확신도와 그 감소량 (close)
                "answer_changed": r["changed"],
                "prev_answer": before["pred"],
                "prev_answer_confidence_after": _r(r["prev_after"]),
                "prev_answer_confidence_drop": _r(r["prev_drop"]),
                "deltas": r["deltas"],
                "target_gain": target_token_gain(before, r["after"]),
                "selected": r is best,
            } for r in rows],
            "selected": None,
        }

        # ---- 로그
        log(f"  [{t}] 새 질문 {len(t_qa)}개 (요청 {n_new}, 이월 {len(carried)})  |  "
            f"t_before: 예상 정답 {before['pred']!r}, confidence {t_before_confidence:.3f}")
        for x in t_qa:
            log(f"        new  [{x['label']:>12}] Q: {x['question']}")
            log(f"             {'':>14} A: {x['answer']}")
        for r in rows:
            c = r["cand"]
            src = "new" if c["born_turn"] == t else f"t{c['born_turn']}"
            change = f" 답 변경 {before['pred']!r}→{r['after']['pred']!r}" if r["changed"] else ""
            log(f"      {'*' if r is best else ' '} Δ={r['delta_of_confidence']:+.3f} "
                f"after={r['t_after_confidence']:.3f} pred={r['after']['pred']!r} ({_fmt_conf(r['after'])}){change} "
                f"[{src}/{c['label']}] {c['question']}")

        # ---- 5. 채택 / 이월
        if best is None:
            log("      → 후보 없음 (새 질문이 모두 후보에서 빠짐) → 채택 없이 다음 턴")
        else:
            c = best["cand"]
            info.append((c["question"], c["answer"]))
            answered_q = [r["cand"] for r in rows if r is not best and r["cand"]["label"] in ANSWERED]
            before = best["after"]
            turn["selected"] = {"question": c["question"], "answer": c["answer"], "label": c["label"],
                                "born_turn": c["born_turn"],
                                "delta_of_confidence": _r(best["delta_of_confidence"]),
                                "answer_changed": best["changed"]}
            trace.append(dict(turn=t, **_conf_record(before, gold)))
            log(f"      → 채택: {c['question']}  /  {c['answer']}")
        turn["answered_q_after"] = [c["question"] for c in answered_q]
        turn["no_recorded_after"] = list(no_recorded)
        log(f"        answered_q {len(answered_q)}개 이월, no_recorded 누적 {len(no_recorded)}개")
        turns.append(turn)

    return _finish_case(task, case, log, info=info, answered_q=answered_q, no_recorded=no_recorded, turns=turns,
                        all_qa=all_qa, trace=trace, before=before, stop=stop, doctor_answer=doctor_answer,
                        answer_turn=answer_turn)


def _finish_case(task: VoATask, case: dict, log, *, info, answered_q, no_recorded, turns, all_qa, trace, before,
                 stop, doctor_answer, answer_turn, extra: Optional[dict] = None) -> dict:
    """한 케이스의 마무리 (converse_voa / converse_voa_expected 공통): 최종 답을 정하고 기록을 만든다."""
    gold, metric = case["answer_idx"], task.confidence_metric
    # ---- 6. 최종 답 = 마지막 정보에서 sub_answer_llm 이 낸 예상 정답.
    #         doctor_llm 은 언제 멈출지만 정하고, doctor_llm 이 ANSWER 로 낸 답은 비교용으로만 기록한다
    final_answer = before["pred"]
    prediction = final_answer if task.close else match_answer_to_option(task, final_answer)
    doctor_letter = parse_letter(doctor_answer, case) if (task.close and doctor_answer is not None) else None
    doctor_agrees = (doctor_letter == prediction) if doctor_letter is not None else None
    if doctor_agrees is False:
        task.notes.append(f"doctor_llm 의 답({doctor_letter})이 sub_answer_llm 의 최종 예상 정답({prediction})과 다름")

    labels = [x["label"] for x in all_qa]
    selected = [dict(turn=tr["turn"], **tr["selected"]) for tr in turns if tr["selected"]]
    masses = [c["option_mass"] for c in task._conf_cache.values() if c.get("option_mass") is not None]
    rec = {
        "id": case["id"], "method": "value_of_answer",
        "question_type": task.question_type, "confidence_metric": metric, "confidence_mode": task.confidence_mode,
        "answer_type": task.answer_type, "include_not_record": task.include_not_record,
        "use_answer": task.use_answer,
        "n_sub_q": task.n_sub_q, "max_turn": task.max_turn,
        "initial_info": case["initial_info"], "question": case["question"], "options": case["options"],
        "answer_idx": gold, "target": case["answer"],
        "turns": turns,
        "selected_qa": selected,
        "answered_q_left": [{k: c[k] for k in ("question", "answer", "label", "born_turn")} for c in answered_q],
        "no_recorded": list(no_recorded),
        "confidence_trace": trace,
        "stop_reason": stop, "answer_turn": answer_turn, "doctor_answer": doctor_answer,
        "n_turns": len(turns), "n_selected": len(info), "n_patient_questions": len(all_qa),
        "n_yes": labels.count("yes"), "n_no": labels.count("no"), "n_not_recorded": labels.count("not_recorded"),
        "n_selected_not_recorded": sum(s["label"] == "not_recorded" for s in selected),   # --include_not_record 로 채택된 수
        # 최종 답 = sub_answer_llm 의 마지막 예상 정답. prediction 은 선택지 글자 (open: 자유 서술 답을 선택지와 맞춘 글자, 없으면 None)
        "prediction": prediction, "prediction_source": "sub_answer", "correct": prediction == gold,
        "prediction_sub_answer": final_answer,                 # sub_answer_llm 이 낸 답 그대로 (close: 글자, open: 자유 서술)
        "doctor_answer_letter": doctor_letter, "doctor_agrees": doctor_agrees,   # doctor_llm 의 ANSWER (비교용, close)
        "n_answer_changes": sum(bool(s.get("answer_changed")) for s in selected),   # 채택으로 예상 정답이 바뀐 횟수
        "initial_confidence": trace[0]["confidence"], "final_confidence": trace[-1]["confidence"],
        "initial_gold_prob": trace[0].get("gold_prob"), "final_gold_prob": trace[-1].get("gold_prob"),
        "sum_delta_selected": _r(sum(s["delta_of_confidence"] for s in selected)),
        # close: 정규화 전 선택지 글자에 실린 확률 합의 최솟값. 낮으면 답 글자 대신 다른 토큰이 먼저 나온 것 (logprob 방식 점검용)
        "min_option_mass": _r(min(masses)) if masses else None,
        "notes": list(task.notes), "llm_calls": task.case_calls(),
    }
    rec.update(extra or {})
    log(f"  stop={stop}  turns={len(turns)}  selected={len(info)}  asked={len(all_qa)} "
        f"(yes {rec['n_yes']} / no {rec['n_no']} / not_recorded {rec['n_not_recorded']})  "
        f"최종 답={prediction} (sub_answer {final_answer!r})"
        + (f"  doctor={doctor_answer!r}" if doctor_answer is not None else "")
        + f"  gold={gold}  {'O' if rec['correct'] else 'X'}")
    return rec


# ====================================================================== use_answer = guess / q_prob / sampling
# 환자에게 묻기 전에, 응답 종류마다 가정 응답을 넣어 본 delta 의 가중 평균으로 질문을 고른다.
def answer_labels(task: VoATask) -> Tuple[str, ...]:
    """환자 응답의 종류. mean_tf: yes / no / not_recorded,  tf: yes / no."""
    return ("yes", "no") if task.answer_type == "tf" else ("yes", "no", "not_recorded")


def _uniform(labels) -> Dict[str, float]:
    return {a: 1.0 / len(labels) for a in labels}


# ---------------------------------------------------------------------- q_prob: 대화만 본 patient_llm 의 응답 확률
def dialogue_record(task: VoATask, info) -> List[str]:
    """지금까지의 대화 = 초기 정보 + 채택된 질문/응답. q_prob 에서 환자 프롬프트의 {facts} 자리에 환자 기록 대신 들어간다."""
    c0 = task.case["initial_info"]
    return ([c0] if c0 else []) + [f"Doctor: {q} Patient: {a}" for q, a in info]


def _yes_no(token: str) -> Optional[str]:
    t = re.sub(r"[^A-Za-z]", "", token or "").lower()
    return t if t in ("yes", "no") else None


def _yes_no_from_positions(text: str, positions: List[dict], answer_type: str) -> Tuple[float, float, float, str]:
    """chat_logprobs 결과(API 모델) → (P(Yes 로 시작), P(No 로 시작), P(not_recorded | No 로 시작), 그 값을 얻은 방식).

    Yes / No 는 응답의 첫 Yes·No 토큰 위치의 top_logprobs 에서 읽는다. 'No' 뒤가 기록 내용('No, <내용>')인지
    'No, that is not in my record.' 인지는 한 토큰으로 갈리지 않으므로 생성된 경로에서 근사한다
      path    : 생성이 No 로 시작함 → NO_INFO_REPLY 를 따라간 토큰들의 확률 곱. 경로가 갈라진 위치에서는
                top_logprobs 에 있는 NO_INFO_REPLY 쪽 토큰의 확률을 곱하고 멈춘다 (목록에 없으면 0)
      assumed : 생성이 Yes 로 시작해 No 뒤를 볼 수 없음 → 0.5 로 둔다
      text    : Yes·No 토큰을 찾지 못함 → 생성된 응답의 라벨에 확률 1"""
    start = next((i for i, pos in enumerate(positions) if any(_yes_no(tok) for tok in pos["top"])), None)
    if start is None:
        label = answer_label(text, answer_type)
        return float(label == "yes"), float(label in ("no", "not_recorded")), float(label == "not_recorded"), "text"
    p_yes = sum(p for tok, p in positions[start]["top"].items() if _yes_no(tok) == "yes")
    p_no = sum(p for tok, p in positions[start]["top"].items() if _yes_no(tok) == "no")
    if _yes_no(positions[start]["token"]) != "no":
        return p_yes, p_no, 0.5, "assumed"
    share, prefix = 1.0, "No"
    for pos in positions[start + 1:]:
        rest = MP.NO_INFO_REPLY[len(prefix):]
        if not rest:
            break
        tok = pos["token"]
        if tok and rest.startswith(tok):
            share *= pos["prob"]
            prefix += tok
            continue
        share *= max((p for t, p in pos["top"].items() if t and rest.startswith(t)), default=0.0)
        break
    return p_yes, p_no, share, "path"


def q_prob_weights(task: VoATask, info, question: str) -> Tuple[Dict[str, float], dict]:
    """use_answer=q_prob: 환자 기록 없이 지금까지의 대화만 본 patient_llm 이 이 질문에 응답 종류별로 답할 확률.

    환자 프롬프트(simulator_prologue)의 {facts} 에 환자 기록 대신 dialogue_record(초기 정보 + 채택된 질문/응답)를 넣고
    질문을 의사의 말로 준 뒤, 응답이 Yes / No / 'No, that is not in my record.' 로 시작할 확률을 읽는다.
      로컬 모델 : 세 문자열이 응답의 시작으로 나올 확률을 teacher forcing 으로 정확히 구한다 (score_continuations)
                  P(yes) = P("Yes"),  P(not_recorded) = P(NO_INFO_REPLY 전체),  P(no) = P("No") - P(not_recorded)
      API 모델  : 응답을 한 번 생성하고 top_logprobs 에서 읽는다 (_yes_no_from_positions 의 근사)
    세 값을 합 1 로 정규화한 것이 가중치다. tf 는 P(yes), P(no) = P("No") 둘만 쓴다."""
    labels = answer_labels(task)
    msgs = patient_messages(task, question, dialogue_record(task, info) or [P.NOTHING_YET])
    llm = task.patient_llm
    meta = {"qa": list(info), "question": question}
    if hasattr(llm, "class_token_probs"):
        choices = "A: Yes, the record supports the statement.\nB: No, the record contradicts the statement."
        if task.answer_type != "tf":
            choices += "\nC: Not recorded, the record does not contain the information."
        else:
            choices += " B also includes information not in the record."
        msgs = [{"role": "system", "content": "Classify the answer using only the following record:\n" +
                 "\n".join(dialogue_record(task, info) or [P.NOTHING_YET])},
                {"role": "user", "content": f"Question: {question}\n{choices}\nChoose exactly one label."}]
        letters = list("AB" if task.answer_type == "tf" else "ABC")
        result = llm.class_token_probs(msgs, P.CIP_ANSWER_PREFILL, letters)
        mapping = {"yes": "A", "no": "B", "not_recorded": "C"}
        return {label: result["probs"][mapping[label]] for label in labels}, {
            "source": "class_token", "answer_mass": _r(result["mass"])}
    if hasattr(llm, "score_continuations"):
        rows = llm.score_continuations(msgs, ["Yes", "No", MP.NO_INFO_REPLY], tag="voa_q_prob", meta=meta)
        p_yes, p_no, p_nr = (math.exp(r["logprob"]) for r in rows)
        source = "continuation"
    else:
        try:
            text, positions = llm.chat_logprobs(msgs, max_tokens=LOGPROB_MAX_TOKENS, top_logprobs=task.top_logprobs,
                                                tag="voa_q_prob", meta=meta)
        except LogprobsUnsupported as e:
            raise UseAnswerUnavailable(
                f"use_answer=q_prob 는 patient_llm 의 logprobs 가 필요합니다 (logprobs 를 주는 모델이나 로컬 모델을 "
                f"--patient_model 로 쓰거나 --use_answer guess / sampling 을 쓰세요): {e}") from e
        p_yes, p_no, share, source = _yes_no_from_positions(text, positions, task.answer_type)
        p_nr = p_no * share
    p_nr = min(p_nr, p_no)
    mass = {"yes": p_yes, "no": p_no} if task.answer_type == "tf" else \
           {"yes": p_yes, "no": p_no - p_nr, "not_recorded": p_nr}
    total = sum(mass.values())
    if total <= 0:
        task.notes.append(f"q_prob: Yes/No 확률을 읽지 못함 → 균등 가중치: {question}")
        return _uniform(labels), {"source": source, "answer_mass": 0.0}
    # answer_mass = 응답이 Yes 또는 No 로 시작할 확률 (낮으면 환자 형식을 벗어난 응답이 나올 가능성이 큼)
    return {a: mass[a] / total for a in labels}, {"source": source, "answer_mass": _r(total)}


# ---------------------------------------------------------------------- sampling: 비슷한 환자들의 응답 비율
_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset("""
a an the and or but if of to in on at by for with without from as is are was were be been being has have had do does did
not no yes this that these those it its he she his her him they them their you your i my me we our us there here which who
whom what when where why how than then so such can could may might will would should about into over under after before
during between up down out off again also only very more most other some any each both all own same too
patient patients doctor record recorded""".split())


def content_words(text: str) -> set:
    """비교에 쓰는 단어 집합: 소문자 영숫자 단어 중 한 글자 단어와 기능어(_STOPWORDS)를 뺀 것."""
    return {w for w in _WORD.findall((text or "").lower()) if len(w) > 1 and w not in _STOPWORDS}


class PatientSampler:
    """use_answer=sampling 의 표본 환자 풀 (sampling_data 의 케이스들).

    similarity(대화, 환자) = 지금까지의 대화에 나온 단어 중 그 환자의 context 에도 나오는 단어의 수 (서로 다른 단어 기준).
    동률이면 context 가 짧은 환자, 그다음 파일에서 앞에 있는 환자가 먼저다.
    max_df: 풀의 환자 중 이 비율보다 많은 환자에게 나오는 단어(year, old, physician, examination 같은 증례 상투어)는
    비교에서 뺀다. 빼지 않으면 겹친 단어 수가 이런 단어로 채워져 증상과 무관한 환자가 뽑힌다. 1.0 이면 빼지 않는다."""

    def __init__(self, cases: List[dict], source: str = "", max_df: float = 0.2):
        self.source, self.max_df = source, max_df
        self.rows = []
        for c in cases:
            record = list(c.get("context") or ([c["initial_info"]] if c.get("initial_info") else []) + list(c["facts"]))
            if record:
                self.rows.append({"id": c["id"], "record": record, "words": content_words(" ".join(record)),
                                  "first": _norm(record[0])})
        df = Counter(w for r in self.rows for w in r["words"])
        self.common = {w for w, n in df.items() if n > max_df * len(self.rows)} if max_df < 1 else set()
        for r in self.rows:
            r["words"] -= self.common

    def __len__(self) -> int:
        return len(self.rows)

    def top_k(self, text: str, k: int, exclude_first: Optional[str] = None) -> List[Tuple[dict, int]]:
        """대화 text 와 겹치는 단어가 많은 환자 k 명 [(환자, 겹친 단어 수)]. exclude_first = 첫 문장이 이 값과 같은 환자는 뺀다
        (sampling_data 에 테스트 환자 본인이 들어 있을 때)."""
        words = content_words(text) - self.common
        scored = ((len(words & r["words"]), -len(r["words"]), -i) for i, r in enumerate(self.rows)
                  if r["first"] != exclude_first)
        return [(self.rows[-neg_i], n_same) for n_same, _, neg_i in heapq.nlargest(k, scored)]


def sampled_patients(task: VoATask, info) -> List[Tuple[dict, int]]:
    """이번 턴의 표본 환자 (지금까지의 대화 = 초기 정보 + 채택된 질문/응답 기준). 같은 정보에서는 한 번만 고른다."""
    if task.sampler is None:
        raise UseAnswerUnavailable("use_answer=sampling 에는 sampling_data 가 필요합니다 (task.sampler 가 비어 있음)")
    key = ("sampled", tuple(info))
    if key not in task._answer_cache:
        text = " ".join([task.case["initial_info"]] + [f"{q} {a}" for q, a in info])
        task._answer_cache[key] = task.sampler.top_k(text, task.sampling_k, _norm(task.case["initial_info"]))
    return task._answer_cache[key]


def sampling_weights(task: VoATask, info, question: str) -> Tuple[Dict[str, float], dict]:
    """use_answer=sampling: 표본 환자 sampling_k 명이 자기 context 를 기록으로 이 질문에 답했을 때의 응답 종류별 비율.
    Yes/No 형식을 벗어난 응답(other)은 세지 않는다. 같은 (표본 환자, 질문) 은 케이스 안에서 한 번만 묻는다."""
    labels = answer_labels(task)
    rows = sampled_patients(task, info)
    counts: Counter = Counter()
    for row, _ in rows:
        key = ("answer", row["id"], question)
        if key not in task._answer_cache:
            task._answer_cache[key] = get_patient_response(task, question, record=row["record"],
                                                           tag="voa_sample_patient")
        counts[task._answer_cache[key][1]] += 1
    n = sum(counts[a] for a in labels)
    detail = {"n_sampled": len(rows), "counts": {a: counts[a] for a in labels}, "n_other": counts["other"],
              "sample_ids": [row["id"] for row, _ in rows], "sample_overlap": [n_same for _, n_same in rows]}
    if n == 0:
        task.notes.append(f"sampling: 표본 환자의 응답을 얻지 못함 → 균등 가중치: {question}")
        return _uniform(labels), detail
    return {a: counts[a] / n for a in labels}, detail


def answer_weights(task: VoATask, info, question: str) -> Tuple[Dict[str, float], dict]:
    """이 질문에 응답 종류별 응답이 나올 가중치 (합 1) 와 그 근거."""
    if task.use_answer == "guess":
        return _uniform(answer_labels(task)), {}
    if task.use_answer not in ("q_prob", "sampling"):
        raise ValueError(f"answer_weights: use_answer={task.use_answer}")
    key = ("weights", tuple(info), question)                    # 같은 (정보, 질문) 은 케이스 안에서 한 번만 계산한다
    if key not in task._answer_cache:
        fn = q_prob_weights if task.use_answer == "q_prob" else sampling_weights
        task._answer_cache[key] = fn(task, info, question)
    return task._answer_cache[key]


def prefetch_expected(task: VoATask, info, questions: List[str]) -> None:
    """expected_candidate 가 쓸 LLM 호출을 질문들에 걸쳐 미리 동시에 보낸다 (task.pmap. 결과는 케이스 안의 캐시에).

      1) 응답 종류의 가중치: q_prob 는 질문별 응답 확률, sampling 은 (표본 환자, 질문) 마다의 응답
      2) 가정 응답을 더한 정보의 확신도: 가중치가 0 보다 크고 정보에 들어가는 응답 종류만
    n_inner = 1 이면 아무것도 하지 않는다 (expected_candidate 가 예전 순서대로 부른다)."""
    if task.n_inner <= 1:
        return
    if task.use_answer == "q_prob":
        todo = [q for q in questions if ("weights", tuple(info), q) not in task._answer_cache]
        for q, res in zip(todo, task.pmap(lambda q: q_prob_weights(task, info, q), todo)):
            task._answer_cache[("weights", tuple(info), q)] = res
    elif task.use_answer == "sampling":
        pairs = [(row, q) for q in questions for row, _ in sampled_patients(task, info)
                 if ("answer", row["id"], q) not in task._answer_cache]
        answers = task.pmap(lambda rq: get_patient_response(task, rq[1], record=rq[0]["record"],
                                                            tag="voa_sample_patient"), pairs)
        for (row, q), res in zip(pairs, answers):
            task._answer_cache[("answer", row["id"], q)] = res
    infos = []
    for q in questions:
        weights, _ = answer_weights(task, info, q)              # 위에서 채운 캐시에서 읽는다 (guess 는 계산만)
        infos += [info + [(q, HYPOTHETICAL_ANSWER[label])] for label, w in weights.items()
                  if w > 0 and (label != "not_recorded" or task.include_not_record)]
    prefetch_confidence(task, infos)


def expected_candidate(task: VoATask, info, before: dict, question: str) -> dict:
    """묻기 전의 질문 평가: 응답 종류마다 가정 응답을 정보에 더한 확신도와 delta, 그리고 가중 평균.

    가중치가 0 인 응답 종류는 계산하지 않는다. not_recorded 는 --include_not_record 가 아니면 정보에 들어가지 않으므로
    sub_answer_llm 을 부르지 않고 '변화 없음'(after = before, delta 0) 으로 둔다."""
    weights, detail = answer_weights(task, info, question)
    branches, exp_after, exp_delta, p_change = {}, 0.0, 0.0, 0.0
    for label, w in weights.items():
        if w <= 0:
            continue
        kept = label != "not_recorded" or task.include_not_record       # 이 응답을 받으면 정보에 넣는가
        after = answer_confidence(task, info + [(question, HYPOTHETICAL_ANSWER[label])]) if kept else before
        _, a, d = confidence_delta(before, after, task.confidence_metric, task.metric_params)
        changed = answer_changed(before, after)
        branches[label] = {"weight": w, "kept": kept, "after": after, "t_after_confidence": a,
                           "delta_of_confidence": d, "changed": changed}
        exp_after += w * a
        exp_delta += w * d
        p_change += w * changed
    return {"question": question, "weights": weights, "weight_detail": detail, "branches": branches,
            "t_after_confidence": exp_after, "delta_of_confidence": exp_delta, "p_answer_change": p_change}


def converse_voa_expected(task: VoATask, case: dict, log) -> dict:
    """use_answer = guess / q_prob / sampling 의 한 케이스.

    매 턴: doctor_llm 이 질문 n_sub_q 개 생성 → 질문마다 delta 의 기댓값(expected_candidate) → 가장 큰 질문 하나를
    환자에게 실제로 물음 → 실제 응답이 yes/no (또는 --include_not_record 의 not_recorded) 이면 정보에 더한다.
    기록의 모양은 converse_voa 와 같고, 후보에는 응답 종류별 가중치·가정 응답의 결과(expected)가,
    물어본 질문에는 실제 응답으로 계산한 값(realized)이 더 들어간다."""
    task.start_case(case)
    gold = case["answer_idx"]
    metric = task.confidence_metric

    info: List[Tuple[str, str]] = []          # 채택된 (질문, 실제 응답)
    no_recorded: List[str] = []               # 물어봤지만 환자 기록에 없던 질문 (다시 묻지 않는다)
    turns: List[dict] = []
    all_qa: List[dict] = []                   # 환자에게 실제로 물어본 질문/응답 (턴당 하나)
    stop, doctor_answer, answer_turn = "max_turn", None, None

    before = answer_confidence(task, info)
    trace = [dict(turn=0, **_conf_record(before, gold))]
    log(f"  [0] 예상 정답 {before['pred']!r} (confidence {before['confidence']:.3f})  {_fmt_conf(before)}")

    for t in range(1, task.max_turn + 1):
        # ---- 2. 새 질문 생성 (또는 답변 결정). 이월이 없어 매 턴 n_sub_q 개를 만든다
        gen = generate_sub_questions(task, info, [], no_recorded, task.n_sub_q,
                                     allow_answer=len(info) >= task.min_turn)
        if gen["answer"] is not None:
            stop, doctor_answer, answer_turn = "doctor_sufficient", gen["answer"], t
            log(f"  [{t}] doctor_llm: 판단하기 충분 → ANSWER: {doctor_answer}")
            break
        if not gen["questions"]:
            stop = "no_question"
            log(f"  [{t}] doctor_llm 이 새 질문을 만들지 못함 → 종료")
            break

        # ---- 3. 질문마다 묻기 전의 평가 (응답 종류별 가중치 × 가정 응답의 delta). LLM 호출은 먼저 동시에 보낸다 (n_inner)
        prefetch_expected(task, info, gen["questions"])
        rows = [expected_candidate(task, info, before, q) for q in gen["questions"]]
        best = max(rows, key=lambda r: r["delta_of_confidence"])            # 동률이면 먼저 나온 질문
        t_before_confidence = confidence_delta(before, before, metric, task.metric_params)[0]

        # ---- 4. 고른 질문 하나만 환자에게 실제로 묻는다
        question = best["question"]
        answer, label = get_patient_response(task, question)
        qa = {"question": question, "answer": answer, "label": label}
        all_qa.append(qa)
        adopted = label in ANSWERED or (label == "not_recorded" and task.include_not_record)
        after = answer_confidence(task, info + [(question, answer)]) if adopted else before
        _, real_after, real_delta = confidence_delta(before, after, metric, task.metric_params)
        real_changed = answer_changed(before, after)
        asked = {"question": question, "answer": answer, "label": label, "adopted": adopted,
                 "expected_delta_of_confidence": _r(best["delta_of_confidence"]),
                 "delta_of_confidence": _r(real_delta),               # 실제 응답으로 계산한 값 (채택하지 않으면 0)
                 "answer_weights": {a: _r(w) for a, w in best["weights"].items()},
                 "weight_on_real_label": _r(best["weights"].get(label, 0.0)),   # 실제로 나온 응답 종류에 줬던 가중치
                 "answer_changed": real_changed}

        turn = {
            "turn": t, "use_answer": task.use_answer, "n_answered_q_carried": 0, "n_new_requested": task.n_sub_q,
            "t_qa": [qa],
            "t_before": dict(_conf_record(before, gold), t_before_confidence=_r(t_before_confidence)),
            "candidates": [{
                "question": r["question"],
                "answer": answer if r is best else None, "label": label if r is best else None,   # 묻지 않은 질문은 None
                "born_turn": t, "carried": False,
                "answer_weights": {a: _r(w) for a, w in r["weights"].items()},
                "weight_detail": r["weight_detail"],
                "expected": {a: dict(weight=_r(b["weight"]), assumed_answer=HYPOTHETICAL_ANSWER[a], kept=b["kept"],
                                     **_conf_record(b["after"], gold),
                                     t_after_confidence=_r(b["t_after_confidence"]),
                                     delta_of_confidence=_r(b["delta_of_confidence"]), answer_changed=b["changed"])
                             for a, b in r["branches"].items()},
                "t_after_confidence": _r(r["t_after_confidence"]),          # 가중 평균
                "delta_of_confidence": _r(r["delta_of_confidence"]),        # 가중 평균 = 질문을 고르는 값
                "p_answer_change": _r(r["p_answer_change"]),                # 예상 정답이 바뀌는 응답 종류의 가중치 합
                "prev_answer": before["pred"],
                "selected": r is best,
                **({"realized": dict(_conf_record(after, gold), adopted=adopted,
                                     t_after_confidence=_r(real_after), delta_of_confidence=_r(real_delta),
                                     answer_changed=real_changed)} if r is best else {}),
            } for r in rows],
            "asked": asked,
            "selected": None,
        }

        # ---- 로그
        log(f"  [{t}] 새 질문 {len(rows)}개 (use_answer={task.use_answer})  |  "
            f"t_before: 예상 정답 {before['pred']!r}, confidence {t_before_confidence:.3f}")
        for r in rows:
            parts = " ".join(f"{a}:w={w:.2f}" + (f",Δ={r['branches'][a]['delta_of_confidence']:+.3f}" if a in r["branches"] else "")
                             for a, w in r["weights"].items())
            log(f"      {'*' if r is best else ' '} E[Δ]={r['delta_of_confidence']:+.3f} "
                f"E[after]={r['t_after_confidence']:.3f}  ({parts})  {r['question']}")
        log(f"      → 질문: {question}")
        log(f"        응답 [{label}]: {answer}")

        # ---- 5. 채택
        if adopted:
            info.append((question, answer))
            change = f" 답 변경 {before['pred']!r}→{after['pred']!r}" if real_changed else ""
            log(f"        채택: 실제 Δ={real_delta:+.3f} (기댓값 {best['delta_of_confidence']:+.3f}) "
                f"after={real_after:.3f} pred={after['pred']!r} ({_fmt_conf(after)}){change}")
            before = after
            turn["selected"] = {"question": question, "answer": answer, "label": label, "born_turn": t,
                                "delta_of_confidence": _r(real_delta),
                                "expected_delta_of_confidence": _r(best["delta_of_confidence"]),
                                "answer_changed": real_changed}
            trace.append(dict(turn=t, **_conf_record(before, gold)))
        else:
            no_recorded.append(question)
            if label == "other":
                task.notes.append(f"Yes/No 로 시작하지 않은 응답 → 채택하지 않음: {question}")
            log(f"        채택하지 않음 ({label}) → no_recorded 누적 {len(no_recorded)}개")
        turn["answered_q_after"] = []
        turn["no_recorded_after"] = list(no_recorded)
        turns.append(turn)

    asked_all = [tr["asked"] for tr in turns]
    extra = {
        "sampling_k": task.sampling_k if task.use_answer == "sampling" else None,
        "n_asked_not_adopted": sum(not a["adopted"] for a in asked_all),
        # 실제로 나온 응답 종류에 줬던 가중치의 평균 (응답 종류 예측이 얼마나 맞았는지. guess 는 항상 1/응답 종류 수)
        "mean_weight_on_real_label": _r(sum(a["weight_on_real_label"] for a in asked_all) / len(asked_all))
        if asked_all else None,
        "sum_expected_delta_selected": _r(sum(tr["selected"]["expected_delta_of_confidence"]
                                              for tr in turns if tr["selected"])),
    }
    return _finish_case(task, case, log, info=info, answered_q=[], no_recorded=no_recorded, turns=turns,
                        all_qa=all_qa, trace=trace, before=before, stop=stop, doctor_answer=doctor_answer,
                        answer_turn=answer_turn, extra=extra)
