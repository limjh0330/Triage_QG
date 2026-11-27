"""Value_of_answer (VoA) 용 프롬프트.

환자(patient_llm) 프롬프트는 UoT 실험과 같은 것을 그대로 쓴다
(``medqa_prompts.simulator_prologue`` / ``simulator_prologue_tf``, ``NO_INFO_REPLY``).
여기에는 의사(doctor_llm)와 정답 확신도 계산(sub_answer_llm) 프롬프트만 있다.

question_type
  close : doctor_llm 과 sub_answer_llm 이 선택지(A~D)를 본다
  open  : doctor_llm 과 sub_answer_llm 모두 초기 정보 + question 만 본다
최종 답은 두 경우 모두 마지막 정보에서 sub_answer_llm 이 낸 예상 정답이다 (open 은 채점할 때만 선택지와 맞춘다).

sub_answer_llm 프롬프트는 확률을 읽는 방식에 따라 둘이다
  2번 (API 모델, logprob / verbalized) : sub_answer_prompt 등
  4번 (로컬 모델, logit = C-IP 방식)    : cip_predictor_* + assistant prefill
"""

NOTHING_YET = "(nothing yet)"

# ====================================================================== 1. doctor_llm: 질문 n 개 생성 또는 답변 결정
# 입력: 초기 정보(context[0]), question, (close 이면 선택지), 지금까지 채택된 질문/응답,
#       아직 채택되지 않은 answered_q 의 질문 문장, no_recorded 질문 문장
# 출력: 'ANSWER: ...' 한 줄 (판단하기 충분할 때) 또는 'Question i: ...?' n 줄
doctor_prompt = '''You are a doctor who has to answer a clinical question about your patient. Before answering, you can ask the patient questions to obtain more information.

Initial information about the patient:
{initial_info}

Clinical question: {question}
{options}
Information obtained from the patient so far:
{known}
{answered_q}{no_recorded}
{decision}

Rules for the questions:
- Each question asks about one specific finding (a symptom, a piece of history, a physical examination finding or a test result) and can be answered by YES or NO.
- The patient does not know the name of the disease and can only tell you what is written in the medical record, so do not ask about a diagnosis name.
- Do not ask about anything you already know or have already asked.
Format of the questions (output only the {n} question line(s)):
{format_lines}'''

# {options} 자리 (close 전용. open 이면 빈 문자열)
doctor_options_block = '''The answer is one of the options below:
{options}
'''

# {answered_q} 자리: 응답(yes/no)은 받았지만 아직 채택되지 않은 질문. 다음 턴에 다시 비교되므로 중복 생성만 막는다.
answered_q_block = '''
Questions you have already asked and that are still under evaluation (do not ask them or an equivalent question again):
{questions}
'''

# {no_recorded} 자리: 환자 기록에 없어 답을 못 받은 질문. 다시 묻지 않게 한다.
no_recorded_block = '''
Questions the patient could not answer because the information is not in the medical record (do not ask about these again):
{questions}
'''

# {decision} 자리
decision_close = '''First decide whether the information above is sufficient to answer the clinical question.
- If it is sufficient, reply with exactly one line 'ANSWER: <letter of the option>' and nothing else.
- If it is not sufficient, write the {n} most useful new question(s) to ask the patient.'''

decision_open = '''First decide whether the information above is sufficient to answer the clinical question.
- If it is sufficient, reply with exactly one line 'ANSWER: <your answer>' and nothing else.
- If it is not sufficient, write the {n} most useful new question(s) to ask the patient.'''

# --min_turn 으로 답변을 아직 허용하지 않는 턴
decision_ask_only = '''Write the {n} most useful new question(s) to ask the patient in order to answer the clinical question.'''

# ====================================================================== 2. sub_answer_llm: 예상 정답과 그 확률
# EIG 참고 코드의 프롬프트(article / question / answer:)와 같은 구조.
#   article  → 지금까지의 환자 정보 (초기 정보 + 질문/응답)
#   question → question (+ close 이면 선택지)
#   answer:  → close: 다음 1토큰(선택지 글자)의 top_logprobs 를 읽어 선택지별 확률로 쓴다
#              open : 자유 서술 답을 생성시키고 답 토큰들의 logprob 을 읽는다

# ---- close: 선택지를 보여 주고 글자로 답하게 한다
sub_answer_prompt = '''Imagine you are a doctor who is reading the information about a patient. You come across a clinical question and need to answer it.
patient information:
{info}
question: {question}
options:
{options}
Answer with the single letter of the most likely option and nothing else.
answer:'''

# logprobs 를 쓸 수 없는 모델용 (--confidence_mode verbalized, 또는 auto 에서 logprobs 가 거부된 뒤)
sub_answer_verbalized_prompt = '''Imagine you are a doctor who is reading the information about a patient. You come across a clinical question and need to answer it.
patient information:
{info}
question: {question}
options:
{options}
For each option, give the probability that it is the correct answer. Reply with JSON only, for example {example}. The probabilities must sum to 1.'''

# ---- open: 선택지 없이 짧은 답(진단명 등)을 직접 쓰게 한다
sub_answer_open_prompt = '''Imagine you are a doctor who is reading the information about a patient. You come across a clinical question and need to answer it.
patient information:
{info}
question: {question}
Answer with a short phrase only (for example, just the name of the diagnosis), without any explanation.
answer:'''

# logprobs 를 쓸 수 없는 모델용 (open)
sub_answer_open_verbalized_prompt = '''Imagine you are a doctor who is reading the information about a patient. You come across a clinical question and need to answer it.
patient information:
{info}
question: {question}
Give your answer as a short phrase (for example, just the name of the diagnosis) and the probability that it is correct. Reply with JSON only, for example {example}.'''

# ====================================================================== 3. sub_answer_llm: 자유 서술 답 → 선택지 글자 (open 의 채점용)
# 최종 답은 마지막 정보에서 sub_answer_llm 이 낸 예상 정답이다. open 에서는 그 답이 자유 서술이라, 선택지 이름과 글자 그대로
# 맞지 않을 때만 이 프롬프트로 같은 뜻의 선택지를 찾는다. 환자 정보는 주지 않으므로 답을 새로 고르는 단계가 아니다.
answer_match_prompt = '''A doctor answered a clinical question with the following answer:
{answer}

Which of the options below means the same as this answer?
{options}
Reply with the single letter of that option only. If none of the options means the same, reply NONE.'''


# ====================================================================== 4. sub_answer_llm: C-IP 방식 (로컬 모델, --confidence_mode logit)
# C-IP(Conformal Information Pursuit, NeurIPS 2025) 공식 코드 src/mediq/prompts.py 의 PREDICTOR_SYSTEM_PROMPT /
# PREDICTOR_PROMPT 와 src/mediq/utils.py 의 format_predictor_messages 를 옮긴 것이다 (https://github.com/ryanchankh/Conformal-IP).
# 메시지 = system + user + assistant("{"answer": "") 이고, assistant 턴을 닫지 않은 채 다음 토큰의 logit 에서
# 선택지 글자 토큰만 골라 softmax 한다 (hf_client.HFChatClient.class_token_probs).
# 원문과 다른 점
#   * 선택지 글자 부분(A to D, A/B/C/D, 선택지 줄)을 자리표시자로 바꿨다. 선택지가 A~D 이면 원문과 같은 문자열이 된다
#   * 공식 코드는 system 프롬프트를 .format 없이 써서 형식 예시의 중괄호가 두 겹({{...}})으로 들어간다. 여기서는 한 겹
#   * 공식 코드의 대화 기록은 "Patient's Fact: <응답>" 한 줄씩이다 (환자가 3인칭 사실 문장으로 답함). VoA 의 환자는
#     Yes/No 로 답하므로 질문을 함께 적는다 (공식 코드에 주석으로 남아 있는 형식)
CIP_ANSWER_PREFILL = '{"answer": "'

cip_predictor_system_prompt = '''You are a medical doctor answering real-world medical entrance exam questions. Based on your understanding of basic and clinical science, medical knowledge, and mechanisms underlying health, disease, patient care, and modes of therapy, answer the following multiple choice question. Select one correct answer from {first} to {last}. Base your answer on the current and standard practices referenced in medical guidelines. Repond in the following format:

{{"answer": "{letters}", "explanation": "YOUR EXPLANATION HERE"}}
'''

cip_predictor_prompt = '''Answer the multiple choice based on the context.

Initial Info: {init_info}

Conversation Log between doctor and patient:
{history_lst}

Question: {question}
Options:
{options}

Please select the most appropriate answer ({letters}).

Medical conditions are complex, so you should seek to understand their situations across many features. First, consider which medical specialty is this patient’s case; then, consider a list of necessary features a doctor would need to make the right medical judgment. Think step by step, reason about the patient information, the inquiry, and the options.
'''

cip_history_empty = "You have not gathered any information yet."
cip_history_head = "Here is the information you have gathered.\n"
cip_history_item = "Doctor's Question: {q}\nPatient's Answer: {a}\n"
cip_option_line = "    {letter} - {text}"
