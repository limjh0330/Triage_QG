"""MedQA 대화형 데이터셋용 프롬프트.

모든 프롬프트는 UoT 원본(``src/uot/tasks/prompts/medical_diagnosis.py``, ``general.py``)의 같은 역할
프롬프트를 바탕으로, 이 데이터셋의 조건에 맞게 고친 것이다. 각 프롬프트 위에 원본 이름과 바꾼 점을 적었다.

데이터셋 조건 (원본 DX / MedDG 와 다른 점)
  * 의사가 처음 아는 것은 환자의 자기 보고가 아니라 증례 첫 문장(context[0]) + 문제(question)
  * 후보는 고정 질병 목록이 아니라 케이스마다 다른 선택지(진단명) 또는 LLM 이 제안한 진단
  * 환자는 병명을 모르고, 기록(facts_old + atomic_facts)에 있는 내용만 답한다. 진찰·검사 소견도 기록에 있다
  * 성공 판정은 원본과 같다: 의사가 "Are you experiencing X?" 로 정답 진단을 맞히면 성공

원본에서 쓰지 않는 것: generate_prompt_rest(원본에서도 호출 안 됨), examiner_prologue·guesser_prologue
(Yes/No 전용), urge_prompt·inform_prompt(naive 기준선).
"""

# ====================================================================== 0. 의사가 처음부터 아는 정보
# 원본의 {repo}(환자 self-report) 자리에 들어가는 블록. context[0] + question.
doctor_info = '''{initial_info}
The clinical question you must finally answer: {question}'''
doctor_info_no_question = '''{initial_info}'''

# ====================================================================== 1. 의사 대화의 첫 메시지
# 원본: guesser_prologue_FA
#   "You are a doctor and your patient self-reports that: {repo}. You should ask your patient question in
#    English with symptoms, in order to find what disease this patient suffers. Let us begin. ..."
# 바꾼 점: self-report → 초기 정보 블록, 질문 범위에 병력·진찰·검사 소견 추가, 목표를 '문제의 답'으로.
guesser_prologue = '''You are a doctor. The initial information about your patient is:
{repo}
You should ask your patient questions in English about symptoms, history, physical examination findings or test results, in order to find the diagnosis that answers the clinical question.
Let us begin. Ask me the first question.
'''

# ====================================================================== 2. 질문 생성 + 후보 분류
# 원본: generate_prompt  (논문 식 1, 2: 후보 질문 m 개와 각 질문의 Ω_A / Ω_N 을 한 번에 생성)
# 바꾼 점: disease → diagnosis, {context}(지금까지 아는 정보) 추가, 질문 대상에 병력·진찰·검사 소견 추가,
#          "환자는 병명을 모르고 기록에 있는 것만 답한다 → 소견 하나만 묻고 진단명은 묻지 말 것" 추가,
#          이름을 그대로 복사하고 모든 후보를 YES/NO 한쪽에 넣으라는 형식 안내 추가.
generate_prompt = '''You are a doctor. Here are all the possible diagnoses that the patient may have:
{items_str}
{context}
Please design a question to ask your patient about symptoms, history, physical examination findings or test results, which can only be answered by YES or NO. {asked} Then classify the possible diagnoses above based on this question. If the answer is 'YES', put this diagnosis into 'YES: ...', otherwise to 'NO: ...'. Finally calculate how many diagnoses are in YES and NO.
Notably, this question should fulfill that the count of YES and NO are almost the same with a permissible discrepancy of no more than one!
The patient does not know the name of the disease and can only tell you what is written in the medical record, so each question must ask about one specific finding and must not ask about a diagnosis name.
You should think about best {n} questions to response. And your answer should be:
Question 1: ...?
YES: aaa, bbb, ... (diagnosis names only)
Count of YES: ...
NO: ccc, ddd, ... (diagnosis names only)
Count of NO: ...
Copy the diagnosis names exactly as written above, separated by ", ", put every diagnosis in exactly one of YES / NO, and output only the {n} question blocks.
'''

# generate_prompt 의 {context} 자리 (원본 코드에는 없음. 논문의 Prompt_gen(h_i, Ω_i) 에서 h_i 에 해당)
gen_context = '''
What you already know about this patient (do not ask about it again):
{known}
'''

# 원본: format_generated_prompt (general.py) — 그대로. 생성 응답이 형식에 안 맞을 때 다시 쓰게 한다.
format_generated_prompt = '''{rsp}

Rewrite the response following the format:
Question 1: ...?
YES: aaa, bbb, ...
Count of YES: ...
NO: ccc, ddd, ...
Count of NO: ...
Question 2: ...
'''

# ====================================================================== 3. 실제 정보로 후보 분류
# 원본: classify_prompt
#   "... For each disease under this report, if the patient is possible to have, put this disease into
#    'YES: ...', otherwise to 'NO: ...'."
# 바꾼 점: disease → diagnosis, YES/NO 기준을 '정보와 부합 / 정보가 반대 근거' 로 명시,
#          정보가 판단 근거가 안 되면 YES 유지, 이름 복사·전체 분류 형식 안내 추가.
classify_prompt = '''Here are all diagnoses that the patient may have:
{item_list_str}

{repo}
For each diagnosis under this report, if the patient is possible to have it (the report is consistent with it), put this diagnosis into 'YES: ...', otherwise (the report argues against it) to 'NO: ...'. If the report gives no information for or against a diagnosis, keep it in YES. And your answer should be like:
YES: aaa, bbb, ... (diagnosis names only)
NO: ccc, ddd, ... (diagnosis names only)
Copy the diagnosis names exactly as written above, separated by ", ", and put every diagnosis in exactly one of YES / NO.'''

# 원본: self_repo_prompt "The patient self-reports that: {repo}"  → 초기 정보 블록으로
self_repo_prompt = '''The initial information about the patient:
{repo}'''

# 원본: free_answer_prompt — 그대로. {repo} = "Doctor: <질문>\nPatient: <응답>\n"
free_answer_prompt = '''The doctor and patient's conversation:
{repo}
'''

# ====================================================================== 4. open set (--candidate_mode open)
# 원본: init_open_set_prompt
#   "You are a doctor and your patient self-reports that: {repo}. Please propose {size} diseases that you
#    think your patient may suffer from. Your response should be: ["disease1", "disease2", ...]"
# 바꾼 점: self-report → 초기 정보 블록, disease → diagnosis (문제의 답이 될 수 있는 진단).
init_open_set_prompt = '''You are a doctor. The initial information about your patient is:
{repo}
Please propose {size} diagnoses that you think could be the answer to the clinical question for this patient.
Your response should be: ["diagnosis1", "diagnosis2", ...]'''

# 원본: renew_open_set_prompt — disease → diagnosis 만 변경. 원본처럼 의사 대화 내역 뒤에 붙여 보낸다.
renew_open_set_prompt = '''Based on the conversation history, please propose {size} diagnoses that your patient may have.
The list of {size} diagnoses should contains {item_list}
Your response should be: ["diagnosis1", "diagnosis2", ...]'''

# ====================================================================== 5. 환자
# 원본: simulator_prologue (MedDG 자유 응답 환자)
#   "You are a patient suffering from the disease of {item}, and communicating with a doctor.
#    Here is your conversation history with another doctor: {conv_hist}
#    Please imitate the conversation above to answer the doctor's question in English and DO NOT tell the
#    doctor the name of the disease. Moreover, if the doctor ask whether you experience {item}, you must
#    answer 'You guessed it. I have {item}.'."
# 바꾼 점: 병명({item})과 다른 의사와의 대화({conv_hist}) 대신 환자 기록(facts_old + atomic_facts)을 준다.
#          응답은 항상 "Yes" 또는 "No" 로 시작한다:
#            - 물어본 내용이 기록에 있으면              → "Yes, <기록 내용>"
#            - 기록이 그 반대를 말하면                  → "No, <기록 내용>"
#            - 기록에 아예 없으면                       → NO_INFO_REPLY ("No, that is not in my record.")
#          마지막 경우는 '없다고 확인된 것'이 아니라 '기록에 없는 것'이므로 후보를 줄이는 데 쓰지 않는다.
#          정답 확인 문장("You guessed it ...")은 삭제.
NO_INFO_REPLY = "No, that is not in my record."

# --answer_type mean_tf 용 (기본): yes / no / not_recorded 세 가지로 구분한다.
simulator_prologue = '''You are a patient communicating with a doctor. You do not know the name of your disease.
Here is everything that is recorded about you and your condition:
{facts}

Please answer the doctor's question in English based only on the record above, and DO NOT tell the doctor the name of any disease.
Every answer must start with 'Yes' or 'No':
- If what the doctor asks about is in the record (it is stated there, or follows directly from it, e.g. a temperature of 38°C means you have a fever), start with 'Yes' and then give the relevant content of the record. Example: 'Yes, my alkaline phosphatase is elevated.'
- If the record says the opposite of what the doctor asks about (e.g. the doctor asks about a fever and the record says the vital signs are unremarkable), start with 'No' and then give the relevant content of the record. Example: 'No, my white blood cell count is normal.'
- If the record says nothing about what the doctor asks about (e.g. a test or examination that is not mentioned at all), reply with exactly '{no_info_reply}' and nothing else.
Answer only what the doctor asked and do not volunteer anything else. Do not add, assume or make up anything that is not in the record.
'''

# --answer_type tf 용: 응답을 yes / no 두 가지로만 구분한다.
#   - 물어본 내용이 기록에 있으면                         → "Yes, <기록 내용>"
#   - 그 외 (기록이 반대를 말하거나, 기록에 아예 없음)     → "No, <기록 내용>" 또는 "No."
# 기록에 없는 것도 '없다'로 취급하므로 모든 No 응답이 후보를 줄이는 데 쓰인다.
simulator_prologue_tf = '''You are a patient communicating with a doctor. You do not know the name of your disease.
Here is everything that is recorded about you and your condition:
{facts}

Please answer the doctor's question in English based only on the record above, and DO NOT tell the doctor the name of any disease.
Every answer must start with 'Yes' or 'No':
- If what the doctor asks about is in the record (it is stated there, or follows directly from it, e.g. a temperature of 38°C means you have a fever), start with 'Yes' and then give the relevant content of the record. Example: 'Yes, my alkaline phosphatase is elevated.'
- Otherwise start with 'No'. If the record says the opposite of what the doctor asks about, give the relevant content of the record after 'No'. Example: 'No, my white blood cell count is normal.' If the record says nothing about it, reply with just 'No.'
Answer only what the doctor asked and do not volunteer anything else. Do not add, assume or make up anything that is not in the record.
'''

# 응답이 Yes/No 로 시작하지 않을 때 한 번 더 요청하는 문장
patient_format_reminder = "Start your answer with 'Yes' or 'No', as instructed."

# ====================================================================== 6. 진단을 직접 묻는 질문
# 원본: target_question — 그대로. 원본은 후보가 1개 남으면 이 질문을 환자에게 묻는다. 여기서는 후보 1개를
# 바로 정답으로 결정하므로 묻지 않고, 선택지에 없는 진단명(open 모드)의 정답 확인 문장으로만 쓴다.
# (원본의 targeting_prompt_free 는 '후보 1개를 물었는데 틀렸을 때' 쓰는 것이라 더 이상 쓰지 않는다.)
target_question = "Are you experiencing '{target}'?"

# 원본: targeting_prompt_set_FA — 그대로. UoT 구간(max_turn 의 60%)이 끝났거나 select() 가 질문을 못 고를 때
# (후보 2개 이하 등), 남은 후보를 보여 주고 진단을 직접 묻게 한다. 의사 대화 내역 뒤에 붙인다.
targeting_prompt_set = """Note that you should point out and ask what disease the patient suffer from now. The patient may suffer from one of diseases below:
{item_list_str}, or other.
The question must be 'Are you experiencing [disease name]?' You must reply me with 1 question."""

# 원본: extract_q_prompt (general.py) — 그대로. 위 프롬프트의 응답이 길면 질문만 뽑는다.
extract_q_prompt = '''{rsp}

Extract the question it want to ask'''

# ====================================================================== 7. 진단 질문의 정답 확인
# 원본: simulator_prologue 의 마지막 문장
#   "if the doctor ask whether you experience {item}, you must answer 'You guessed it. I have {item}.'"
# 바꾼 점: 기록 기반 환자(5번)에게는 정답 진단을 주지 않기 위해 별도 호출로 분리했다.
#          6번의 진단 질문에만 쓰이고, 응답에 SUCCESS_MARK 가 있으면 성공으로 끝난다 (원본 converse 와 동일).
SUCCESS_MARK = "guessed it"

target_check_prompt = '''You are a patient suffering from the disease of {item}, and communicating with a doctor.
The doctor asks: {question}
If the doctor asks whether you experience {item} (the same disease, possibly under another name), you must answer 'You guessed it. I have {item}.'. Otherwise you must answer exactly 'No.' and you must not tell the doctor the name of your disease.'''

# ====================================================================== 8. 선택지 글자로 답하기 (--flow medqa 전용)
# 원본: targeting_prompt_set_FA 를 바탕으로, 진단을 환자에게 되묻는 대신 선택지 글자로 답하게 바꾼 것.
#       원본처럼 의사 대화 내역 뒤에 붙여 보낸다.
final_choice_prompt = '''Note that you should now point out the answer to the clinical question: {question}
The answer is one of the options below:
{item_list_str}
You must reply me with the single letter of the option only.'''
