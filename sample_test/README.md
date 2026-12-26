# sample_test — MedQA 대화형 샘플로 UoT 돌려 보기

`Triage-QG/dataset/clean/medqa_dev_convo_sample8.jsonl` (8건, 4지선다 진단 문제)에 UoT 를 적용한다.
원본 `UoT-main/src/uot/` 는 수정하지 않고 import 해서 쓴다 (`UoTNode`, `select`, `expand`, `handle_self_repo`, `handle_free_answer`, `renew_node_to_root`).

## 실행

```bash
cd Triage-QG/sample_test
pip install -r requirements.txt
# .env 를 열어 OPENAI_API_KEY= 뒤에 키를 넣는다

python check_reward_example.py                 # LLM 없이 reward 계산만 확인
python run_uot_medqa.py --mock                 # API 없이 전체 경로 점검
python run_uot_medqa.py --limit 1              # 실제 호출 1건
python run_uot_medqa.py                        # 8건, 원본 흐름
python run_uot_medqa.py --flow medqa           # 8건, 끝까지 UoT + 선택지 글자로 답
python run_voa_medqa.py                        # 8건, Value_of_answer (아래 "Value_of_answer" 절)
```

기본 모델은 `gpt-6-luna`, `reasoning.effort = none` (Chat Completions 의 `reasoning_effort`).
`--model`, `--reasoning_effort` 또는 `.env` 의 `UOT_MODEL`, `UOT_REASONING_EFFORT` 로 바꾼다.
모델이 `temperature` 같은 파라미터를 거부하면 자동으로 빼고 재시도한다.

## 폴더 위치와 데이터

```
Triage-QG/
 ├─ sample_test/     ← 이 폴더
 ├─ UoT-main/src/    ← 원본 uot 패키지 (uot_bridge.py 가 여기서 import)
 └─ dataset/         ← 데이터 (--data 의 기준 폴더)
```

- `--data` 기본값은 `clean/medqa_dev_convo_sample8.jsonl` 이고, 상대 경로는 `Triage-QG/dataset` 기준으로 찾는다. 절대 경로도 된다.
  예: `python run_uot_medqa.py --data medqa_dev_convo.jsonl --limit 20`
- 폴더를 다른 곳에 두었다면 환경변수(`.env` 에 넣어도 됨)로 지정한다: `UOT_SRC`(원본 `UoT-main/src` 경로), `UOT_DATA_ROOT`(데이터 폴더).

## 공통 설정

- **의사**: `context[0]` + `question` 만 알고 시작한다 (`--no_question_in_initial` 이면 `context[0]` 만).
- **후보 집합 Ω**: `--candidate_mode options`(기본, 선택지 4개) 또는 `open`(초기 정보를 보고 LLM 이 `--open_set_size` 개 제안, 초반에 후보가 `--size_to_renew` 미만이면 다시 제안).
  시작할 때 초기 정보로 후보를 YES/NO 분류해 시작 Ω 를 정한다 (원본 `handle_self_repo`).
- **환자**: `facts_old` + `atomic_facts` 만 보고 (`--patient_sources`) 항상 `Yes` 또는 `No` 로 시작해 답한다. 응답 구분은 `--answer_type`.

  | 질문 내용이 기록에… | `mean_tf` (기본) | `tf` |
  |---|---|---|
  | 있음 | `Yes, <기록 내용>` → `yes` | `Yes, <기록 내용>` → `yes` |
  | 반대로 적혀 있음 | `No, <기록 내용>` → `no` | `No, <기록 내용>` → `no` |
  | 아예 없음 | `No, that is not in my record.` → `not_recorded`, Ω 유지 | `No.` → `no`, Ω 축소에 사용 |

- **응답 반영**: (질문, 응답)으로 현재 Ω 를 다시 YES/NO 분류해 줄인다 (원본 `handle_free_answer`).

## 대화 흐름 (`--flow`)

### `original` (기본) — 원본 `method.py` 의 `get_guesser_response()` 와 같은 순서

```
converse()
 └─ 후보가 1개 남으면            → 질문하지 않고 그 후보를 정답으로 결정하고 끝낸다
get_guesser_response()
 ├─ 후보가 2개 남으면            → 두 후보를 가르는 질문 1개를 만들어 묻는다              (tiebreak)
 ├─ ques_id < 0.6 * max_turn     → 원본 select(task, node)                                (uot)
 │                                   expand(): L 층까지 트리 생성 (노드당 질문 K개)
 │                                   candidates = node.find_children_sep()
 │                                   max(candidates, key=n.reward)
 └─ 그 외 (또는 select 가 None)  → LLM 이 남은 후보를 보고 진단을 직접 묻는 질문을 만든다  (guess)
```

- `max_turn` 기본 5 → 1~2턴만 UoT.
- **후보 1개 → 정답으로 결정**: 응답으로 Ω 가 1개가 되면(시작할 때 1개인 경우 포함) 턴을 쓰지 않고 그 후보를 최종 답으로 정하고 대화를 끝낸다. 정답이면 성공, 아니면 실패이고 추가 추측은 없다 (`decided_by: single_candidate`, `final_answer`).
  원본은 `Are you experiencing 'X'?` 로 한 턴을 써서 묻고, 틀리면 후보 목록 없이 다른 진단을 계속 묻는다.
  정답 비교는 선택지 이름이면 코드로 하고, 선택지에 없는 이름(open 모드)이면 `target_check_prompt` 로 확인한다.
- **guess**: Ω 가 2개 이상 남은 채 UoT 구간이 끝나면 LLM 이 남은 후보를 보고 진단을 직접 묻는다. 환자 기록이 아니라 정답 진단과 비교해 맞는지만 확인한다 (`target_check_prompt`). 맞으면 `You guessed it. I have X.` 로 끝나고 성공(`decided_by: guess`), `max_turn` 까지 못 맞히면 실패.
- **tiebreak** 는 원본에 없는 단계다. 원본은 후보가 2개면 진단을 하나씩 직접 묻지만, 여기서는 환자 기록으로 답할 수 있는 질문을 하나 더 묻고 그 응답으로 후보가 1개로 줄면 그 후보가 정답이 된다.
  응답이 `not_recorded` 라 후보가 안 줄면 다음 턴에 다른 질문을 만든다. 마지막 턴에는 후보가 안 줄면 답을 못 내고 끝나므로 원본대로 직접 묻는다. `--no_tiebreak` 로 끈다.
- 지표(원본 `eval.py` 와 같음): `success_rate`, `mean_turn_in_success`, `mean_turn` + `single_candidate_rate`(후보 1개로 결정한 비율), `single_candidate_accuracy`(그중 정답 비율), `first_guess_accuracy`(첫 진단 질문이 정답인 비율), `mean_guesses`.

### `medqa` — 끝까지 UoT 로 질문하고 선택지 글자로 한 번 답한다

- Ω 가 1개가 되거나 `max_turn` 에 닿을 때까지 질문한다. 질문 생성·선택은 원본 UoT 의 것만 쓴다 (`generate_prompt` 로 생성, `UoTNode.reward` 최대로 선택).
  - 후보 3개 이상: 원본 `select()` (이미 물어본 질문은 후보에서 빼고 reward 최대).
  - 후보 2개: `tiebreak_question`. 원본은 후보 2개 이하면 `is_terminal` 이라 `select()` 가 트리를 만들지 않으므로, `select()` 의 첫 층과 같은 일(질문 K개 생성 → reward 최대 선택)을 직접 한다. 후보 2개에서는 가능한 분할의 reward 가 모두 1.0 이라 사실상 처음 생성된 질문이 뽑힌다.
  - 응답이 `not_recorded` 이거나 분류로 후보가 안 줄면 다음 턴에 다른 질문을 만든다.
  - `stop_reason`: `omega_single`(Ω 1개) / `max_turn` / `omega_two`(후보 2개에서 쓸 수 있는 질문을 생성하지 못함, 또는 `--no_tiebreak`) / `no_question`(후보 3개 이상에서 `select()` 가 질문을 못 냄) / `omega_empty`.
- 최종 답 (`method.final_answer`):
  - `options`: Ω 가 1개면 그 선택지(`uot_single`). 2개 이상 남았으면(`max_turn` 도달, `omega_two`, `no_question`) VoA 최종 답과 같은 방식으로 지금까지의 대화를 보고 **Ω 안에서** 하나를 고른다(`llm_within_omega`).
  - `open`: 대화만 보고 전체 선택지에서 고른다(`llm_all_options`).
  - VoA 와 같은 점: `voa_method.answer_confidence` 를 그대로 부른다. 정보 = context[0] + 질문/응답 (기록에 없다는 응답의 질문은 뺀다. `--include_not_record` 를 주면 VoA 와 같이 그 응답도 넣는다. `mean_tf` 에서만 의미가 있고, Ω 축소에는 쓰지 않는다). 선택지별 확률에서 가장 큰 글자를 고른다. 확률 계산은 `run_voa_medqa.py` 의 기본 `--confidence_mode` 와 같다: 로컬 모델은 `logit`(C-IP 방식), API 모델은 `logprob`(top_logprobs 5), logprobs 를 거부하면 `verbalized`. 확률을 읽지 못하면 균등 분포 → 첫 글자.
  - 다른 점: 고르는 범위를 Ω 에 든 선택지로 좁힌다 (프롬프트에도 그 선택지만 보인다). 모델은 의사 모델(`--model`)을 쓴다.
- 지표: `accuracy`, `accuracy_dialogue_only`(같은 방식으로 대화만 보고 전체 선택지에서 고른 답), `mean_questions`, `omega_single_rate`, `within_omega_accuracy`(Ω 안에서 고른 케이스의 정답률), `stop_reasons`, `prediction_sources`.
- `dialogues.jsonl` 추가 필드: `final_answer_mode`, `final_probs`(고른 범위 안의 선택지별 확률, `uot_single` 이면 null), `dialogue_only_probs`.

두 흐름 공통 지표: `mean_uot_questions`, `mean_tiebreak_questions`, `mean_yes`, `mean_no`, `mean_not_recorded`, `gold_in_omega_final_rate`.

### 턴별 정답 확률 (평가용, 두 흐름 공통)

턴 0(초기 정보, Ω0)과 매 턴 응답을 받아 Ω 를 갱신한 직후에, **그 턴에서 멈췄다면 낼 답**과 정답 확률을 그 턴의 후보군 Ω 기준으로 구해 `prob_trace` 에 남긴다 (`method.record_turn_prob`). 질문 선택·Ω 갱신·최종 답에는 쓰지 않는다. `--no_turn_probs` 로 끈다.

- options 모드: 계산은 medqa 최종 답과 같다 (`answer_scope` + `final_answer`): Ω 가 1개면 그 선택지에 확률 1 (호출 없음), 2개 이상이면 Ω 에 든 선택지만 프롬프트에 보여 주고 판독기 확률을 읽는다. Ω 를 선택지와 맞추지 못하면 전체 선택지. 정답이 Ω 에서 빠졌으면 `gold_prob` 0.
- `--candidate_mode open` (**답 문자열의 확률**, `method._open_turn_prob`): Ω 는 LLM 이 제안한 진단명이라 선택지 글자 대신 답의 명칭/값 자체의 확률을 쓴다. 판독기는 VoA `--question_type open` 의 것(`sub_answer_open_prompt`: 선택지 없이 짧은 답을 쓰게 함)이다.
  - 공통 (API, 로컬): 판독기가 답 ŷ 를 생성(greedy)하고 생성된 토큰의 확률을 읽는다. `answer_prob` = Π p(ŷ_i | x, ŷ_<i) (첫 줄의 글자·숫자가 든 토큰만, VoA open 과 같은 정의), `answer_confidence` = 토큰 평균 확률 exp(mean log p). `correct` = ŷ 가 정답 선택지와 같은 뜻인지 (이름이 같으면 코드로, 아니면 `answer_match_prompt` 로 LLM 이 맞춤). `gold_prob_generated` = `correct` 이면 `answer_prob`, 아니면 0.
  - 로컬 모델만 (`HFChatClient.score_continuations`, teacher forcing): 같은 프롬프트의 assistant 턴 시작 뒤에 문자열을 그대로 넣고 토큰별 확률을 곱한다. `gold_prob_forced` = P(정답 명칭) = Π p(g_i | x, g_<i) (정답 선택지 문자열, 턴 종료 토큰은 넣지 않음 = "답이 이 문자열로 시작할 확률"), `omega_probs` = Ω 이름마다 같은 확률을 구해 Ω 안에서 정규화한 분포, `omega_gold_prob` = 그 분포에서 정답 이름의 확률 (정답이 Ω 에 없으면 0). 프롬프트는 한 번만 계산하고 KV 캐시를 재사용한다.
  - API 모델은 Chat Completions 가 생성한 토큰의 logprob 만 돌려주므로 임의 문자열(정답 명칭, Ω 이름)의 확률을 구할 수 없다. 그래서 `gold_prob_forced`, `omega_*` 는 null 이고, 생성된 답이 정답일 때만 정답 확률이 관측된다 (`gold_prob_generated`). logprobs 를 거부하면 verbalized(답과 그 답이 맞을 확률을 JSON 으로 말하게 함)로 바뀌고 `answer_prob` 은 null, 말한 확률은 `answer_confidence`.
  - `gold_prob` = 로컬은 `gold_prob_forced`, API 는 `gold_prob_generated` (`gold_prob_def` = forced / generated). 확률은 아주 작아질 수 있어 유효숫자 6자리로 남기고 `answer_logprob`, `gold_logprob_forced`, `omega_logprobs` 도 기록한다.
  - 호출: 턴마다 생성 1번 (+ 이름이 다르면 맞추기 1번, + 로컬은 문자열 확률 1번). 최종 답(`prediction`)은 그대로 선택지 글자 방식이라 open 에서는 마지막 턴 값과 계산이 다르다.
- 정보: 그 턴의 질문/응답까지. not_recorded 응답은 최종 답처럼 `--include_not_record` 일 때만 넣는다 (그래서 not_recorded 턴은 Ω·정보가 그대로라 직전 턴 값과 같다). original 흐름의 guess 질문은 정답과 대조해 답하므로 넣지 않는다.
- 같은 범위·정보는 케이스 안에서 다시 계산하지 않는다. 그래서 options 모드 medqa 흐름의 마지막 턴 값은 최종 답(`prediction`, `final_probs`)과 같고, 최종 답 계산에 호출이 더 들지 않는다. 늘어나는 호출은 Ω 가 2개 이상인 턴마다 1번 (`turn_prob_calls`).
- `prob_trace[]`: `turn`(0 = 초기 정보), `type`(uot/tiebreak/guess), `n_info`(읽은 질문/응답 수), `omega`, `letters`(답을 고른 범위, options 모드), `source`(`uot_single`/`llm_within_omega`/`llm_all_options`/`open_generate`), `mode`(logit/logprob/verbalized, Ω 1개면 null), `probs`, `pred`, `gold_in_omega`(정답 진단이 그 턴의 Ω 에 남아 있는지, `gold_in_omega_final` 과 같은 정의), `gold_prob`, `correct`. 케이스 기록에 `initial_gold_prob`, `final_turn_gold_prob`, `turn_prob_calls` 도 넣는다.
- `summary.json` 의 `prob_by_turn`: 턴별 `n_active`(그 턴까지 진행한 케이스 수), 평균 `gold_prob`, `accuracy`, `gold_in_omega`, `omega_size`(그 턴의 Ω 크기) (open 은 `gold_prob_generated`, `answer_prob`, 로컬이면 `gold_prob_forced`, `omega_gold_prob` 도). 먼저 끝난 케이스는 마지막 턴 값을 유지한다. `run.log` 끝에 같은 표를 찍는다.

## reward 계산

`src/uot/uot.py` 의 `UoTNode` 를 그대로 쓴다. sample_test 는 reward 를 직접 계산하지 않고 값을 읽어 기록만 한다.

| 값 | UoTNode 에서 가져오는 곳 | 로그 / `turns[].candidates` |
|---|---|---|
| IG 기반 보상 R_u | `idiv_reward` (`count_M_U` → `reward_function`) | `IG=` / `ig_reward` |
| accumulated reward R_a | `accumulated_reward(node, level, accum)` | `Ra(leaf)=최소~최대` / `leaves[].accumulated_reward` |
| expected reward R_e | `reward` (`set_config` → `expected_reward` → `avg_expected`) | `Re=` / `expected_reward`, `expected_reward_yes`, `expected_reward_no` |
| 질문 선택 | 원본 `select(task, node)` | `*` / `selected` |

노드 설정에는 손대지 않는다. 현재 노드는 생성자 기본값(`n_extend_layers=-1`, `accumulation=True`, `'avg'`)이고 하위 노드 설정은 `UoTNode.reward` 가 스스로 전파한다 (원본으로 MedDG 를 돌릴 때와 같은 상태).
`paper_reward.py` 는 논문 식 그대로의 계산으로, `check_reward_example.py` 에서 원본 값과 비교할 때만 쓴다.

## 결과 파일 (`results/<모델>/uot/uot_<data>_<flow>_<Ω>_<answer_type>_<model>_<시각>/`)

결과는 모델별 폴더 아래에 실험 종류별로 모인다: `results/<모델>/uot/`, `results/<모델>/all_info/`(`test_all_info.py`), `results/<모델>/cip/`(`run_cip_medqa.py`), VoA 는 `results/<모델>/<use_answer>/` (아래 Value_of_answer 절). `<모델>` 은 의사 모델의 짧은 이름이고 `--mock` 은 `mock` 이다. `--test_turn_idx k` 를 주면 폴더 이름의 시각 앞에 `_t<k>` 가 붙는다 (`run_shell.sh` 의 반복).

- `run.log` : 화면 출력과 동일 (턴별 질문 종류, 후보 질문의 reward, 응답, Ω 변화)
- `dialogues.jsonl` : 케이스별 기록 (`turns[]` 에 `type`(uot/tiebreak/guess), `question`, `answer`, `answer_label`, `omega_before/after`, `candidates`)
- `summary.json` : 지표, LLM 호출·토큰 수, 인자
- `uot_debug.log` : 원본 코드가 찍는 노드 생성 로그, 오류 traceback

## 로컬 모델 실행 속도 (`--n_parallel`)

Phi-3-small(Hugging Face 원격 코드)은 디코딩 한 스텝이 약 70ms(≈14 tok/s)다. 그중 GPU 가 실제로 일하는 시간은 약 25ms이고
나머지는 모델 코드의 Python·커널 실행 비용이라, 스텝 시간이 배치 크기와 거의 무관하다 (RTX PRO 4500 실측: bs=1 70ms, bs=4 73ms).
UoT 는 LLM 을 한 번에 하나씩 순서대로 부르므로 이 비용을 호출마다 그대로 낸다. 시간의 대부분(실측 87%)은 질문 생성(`generate`, 호출당 약 200토큰, 13초)이다.

- **`--n_parallel N`**: 케이스 N 개를 스레드로 동시에 진행하고, 로컬 모델은 그 생성 요청들을 왼쪽 패딩한 배치 하나로 디코딩한다.
  케이스 i 는 스레드 i % N 이 맡고, 등록된 스레드가 모두 요청을 낼 때까지 모아서 묶으므로 배치 구성이 실행마다 같다.
  결과 파일의 순서와 형식은 `--n_parallel 1` 과 같다. 다만 배치 연산은 bs=1 과 부동소수점 누적 순서가 달라 greedy 출력이
  `--n_parallel 1` 과 같지는 않다 (실측: 같은 프롬프트 8개 중 3개만 bs=1 과 같은 출력). 한 실험 안에서는 같은 N 을 쓴다.
  `summary.json` 의 `hf_batching` 에 배치 수와 평균 배치 크기가 남는다. `run_shell.sh` 에서는 `-j N` (또는 `UOT_PARALLEL=N`).

  | medqa_dev 앞 8건, Phi-3-small, `--max_turn 10` | LLM 시간 | |
  |---|---|---|
  | 캐시 없음, 순차 (이전 동작) | 1914초 | 1.0× |
  | 캐시, `--n_parallel 1` | 약 791초 | 2.4× (출력 동일) |
  | 캐시, `--n_parallel 4` | 434초 | 4.4× |
  | 캐시, `--n_parallel 8` | 373초 | 5.1× |

  8건을 8개 스레드에 하나씩 나눈 측정이라 끝나는 시점이 제각각이다 (평균 배치 크기 4.8). 케이스가 많으면 배치가 더 차서
  이보다 빨라질 것으로 보지만 측정하지는 않았다. `--n_parallel 8` 을 같은 `PYTHONHASHSEED` 로 다시 돌리면 8건 모두 같은 결과가 나왔다.
- **greedy 응답 캐시** (로컬 모델, 항상 켜짐): temperature 0 에서는 같은 프롬프트가 같은 출력을 내므로, 케이스 안에서 같은 요청은
  다시 생성하지 않고 첫 응답을 쓴다. 파싱에 실패하면 같은 프롬프트로 다시 묻는 재시도(`uot_bridge.PARSE_RETRIES`)가 대표적인 중복이다
  (Phi-3-small 로 medqa_dev 349건을 돌렸을 때 30% 의 케이스에서 발생). 결과는 바뀌지 않고, 적중 수는 `summary.json` 의 `llm.cache_hits` 에 남는다.
  호출 수·토큰 집계는 실제로 생성한 것처럼 센다.
- **재현성**: 원본 `UoTNode._create_children_nodes` 가 `list(set(items))` 로 후보 순서를 정해서, 프로세스마다 문자열 해시 seed 가
  달라지면 질문 생성 프롬프트의 후보 순서도 달라진다. 같은 결과를 다시 얻으려면 `PYTHONHASHSEED=0` 처럼 고정해서 실행한다.

## 원본 실행과 다르게 한 부분

- **LLM 입출력 층**: 원본 `chat_utils.py` 의 4개 함수를 `uot_bridge.py` 의 같은 이름 함수로 교체했다. 원본은 gpt-3.5/4 전용이고 형식이 어긋나면 무한 재시도하며 `eval()` 을 쓴다.
- **프롬프트**: `medqa_prompts.py` 의 프롬프트는 모두 원본(`src/uot/tasks/prompts/`)의 같은 역할 프롬프트를 이 데이터셋에 맞게 고친 것이다 (아래 표).
- **질문 생성에 대화 내역 포함** (논문 Prompt_gen(h, Ω) 과 같음). 원본 코드는 후보 목록만 넣는다.
- **응답 반영 위치**: 원본 `converse()` 는 자유 응답을 '선택된 후보 노드의 items' 에 대해 분류한다. 여기서는 현재 노드의 Ω 전체에 대해 분류한다.
- **환자와 정답 확인의 분리**: 원본 환자는 병명을 알고 답한다. 여기서는 기록만 보는 환자와, 진단 질문의 정답 여부만 확인하는 호출을 나눴다.
- **후보 2개일 때 tiebreak 질문** (위 설명). 생성과 선택은 원본 함수(`ques_and_cls_given_items`, `UoTNode.reward`)를 그대로 쓴다.
- 분류에서 언급되지 않은 후보는 유지하고, 응답 하나로 후보가 전부 제외되면 그 응답은 무시한다. `select()` 가 이미 물어본 질문을 고르면 쓰지 않는다.

## 프롬프트 (`medqa_prompts.py`)

| 프롬프트 | 원본 | 입력 → 출력 |
|---|---|---|
| `doctor_info` | `{repo}` (self-report) | context[0], question → 의사 초기 정보 블록 |
| `guesser_prologue` | `guesser_prologue_FA` | 초기 정보 → 의사 대화 내역의 첫 메시지 |
| `generate_prompt` (+`gen_context`) | `generate_prompt` | 후보 Ω, 아는 정보, 제외 질문 → 질문 K개와 각 질문의 YES/NO 후보 (tiebreak 도 K=n_potential_actions) |
| `format_generated_prompt` | 같은 이름 (general.py) | 형식이 틀린 생성 응답 → 형식에 맞춘 응답 |
| `classify_prompt` + `self_repo_prompt` | 같은 이름 | 후보 Ω, 초기 정보 → 시작 Ω (YES) |
| `classify_prompt` + `free_answer_prompt` | 같은 이름 | 후보 Ω, (질문, 환자 응답) → 줄어든 Ω (YES) |
| `init_open_set_prompt`, `renew_open_set_prompt` | 같은 이름 | 초기 정보 / 의사 대화 내역 + 남은 후보 → 진단 후보 N개 (open 모드) |
| `simulator_prologue`, `simulator_prologue_tf` | `simulator_prologue` | 환자 기록, 질문 → `Yes, ...` / `No, ...` (/ `No, that is not in my record.`) |
| `target_question` | 같은 이름 | 진단명 → `Are you experiencing 'X'?` (open 모드에서 결정한 진단의 정답 확인 문장) |
| `targeting_prompt_set` | `targeting_prompt_set_FA` | 의사 대화 내역 + 남은 후보 → 진단을 직접 묻는 질문 |
| `extract_q_prompt` | 같은 이름 (general.py) | 긴 응답 → 질문만 |
| `target_check_prompt` | `simulator_prologue` 의 마지막 문장 | 정답 진단, 진단 질문 → `You guessed it. I have X.` / `No.` |
| (`voa_prompts.py`) `sub_answer_prompt` / `cip_predictor_*` | 없음 (VoA 와 공유) | 초기 정보, 질문/응답, 문제, Ω 선택지 → 선택지별 확률 (`--flow medqa` 최종 답) |

## 여러 실행을 한 번에 (`run_shell.sh`)

데이터 × 모델 × 실험(`all_info` / `voa` / `uot` / `cip`) × voa 조합(`-u` use_answer, `-c` confidence_metric)을 차례로 돌린다. 옵션은 `./run_shell.sh -h`.

```bash
./run_shell.sh -e voa -d medqa_test -m gpt-6-luna -c "switch_margin js_surprise" --voa_args "--question_type close --n_sub_q 3 --max_turn 10 --answer_type mean_tf --include_not_record"
./run_shell.sh -e voa -m qwen3.5-9b -j 8 -t 1      # 케이스 8개씩, 반복 없이 한 번
./run_shell.sh --mock -n 2                          # API·GPU 없이 코드 경로만
```

- **반복 (`-t` / `--test_turn`, 기본 `TEST_TURN=3`)**: 요청한 실행 하나하나를 3번 되풀이한다. k 번째 반복에는 실행기에 `--test_turn_idx k` 를 넘겨 결과 폴더 이름에 `_t<k>` 가 붙고 seed 가 `--seed + (k - 1)` 이 된다. 로컬 모델은 seed 가 같으면 같은 표본을 뽑으므로 반복마다 seed 를 바꾸고, API 모델은 호출마다 응답이 달라 seed 와 무관하게 반복마다 결과가 다르다. C-IP 는 seed 가 바뀌면 τ 보정도 그 seed 로 다시 한다.
- **집계**: 반복이 끝나면 성공한 반복들의 지표 평균 ± 표본 표준편차를 요약 표(`results/run_shell_<시각>_summary.tsv`)의 `turn=mean` 줄과 `results/<모델>/<묶음>/<설정>_turns_<시각>.json`(반복별 값 포함)에 남긴다.
- **병렬 (`-j N`)**: 동시에 진행할 케이스 수를 voa 와 uot 에 같이 넘긴다 (`--voa_parallel`, `--uot_parallel` 로 따로, `--voa_inner` 는 voa 의 케이스 안 동시 호출 수). 주지 않으면 voa 는 실행기 기본값(API 모델 8, 로컬 모델 4), uot 는 1 이다.

## 파일

| 파일 | 내용 |
|---|---|
| `run_uot_medqa.py` | 실행기 (인자, 케이스 루프, 요약) — 원본 `run.py` 에 해당 |
| `method.py` | 대화 흐름 (`get_guesser_response`, `get_examiner_response`, `converse`, `converse_medqa`) — 원본 `method.py` 에 해당 |
| `uot_bridge.py` | 원본 `uot.uot` import, LLM 함수 4개, 파서, reward 기록, tiebreak 질문, 응답 반영 |
| `llm_client.py` | `.env` 로더, OpenAI 호출기 (`chat`, top_logprobs 를 읽는 `chat_logprobs`) |
| `medqa_data.py`, `medqa_prompts.py` | 데이터 정규화, 프롬프트 |
| `paper_reward.py`, `check_reward_example.py` | 논문 식 reward, 원본 값과의 비교 예시 |
| `mock_llm.py` | 오프라인 점검용 가짜 LLM (UoT, Value_of_answer 공용. C-IP 는 `CIPMockLLM`) |
| `run_voa_medqa.py` | Value_of_answer 실행기 (인자, 케이스 루프, 요약) |
| `voa_method.py` | Value_of_answer 흐름 (질문 생성, 환자 응답, 정답 확신도, 채택·이월, 최종 답) |
| `voa_prompts.py` | Value_of_answer 의 doctor_llm / sub_answer_llm 프롬프트 |
| `run_cip_medqa.py` | C-IP(Conformal Information Pursuit) baseline 실행기. 공식 코드(`Conformal-IP-master/src/mediq`)를 불러 쓴다 (아래 "C-IP baseline" 절) |
| `make_medqa_train.py` | MedQA 원본 `US/train.jsonl` → `dataset/medqa_train.jsonl` (C-IP 의 D_est. convo 형식) |
| `hf_client.py` | 로컬 transformers 모델 호출기 (`chat`, `chat_logprobs`, C-IP 방식 확률 `class_token_probs`, 여러 스레드의 `chat` 을 묶는 배치 생성) |
| `check_probs.py` | 모델별 라벨(A~D) 확률 점검. 로컬 모델은 C-IP 방식 확률(라벨 토큰 id, 프롬프트, logit 확률), API 모델은 logprobs 응답과 그 응답에서 뽑은 라벨 확률. 둘 다 logprob 방식 코드 경로도 점검 (예전 `check_local_probs.py` + `check_logprobs.py`) |
| `requirements.txt` | 실행 패키지 전체 (API 모델, 로컬 모델 llama-3.1-8b / qwen2.5-7b / qwen3.5-9b, C-IP 비교, 분석) |
| `phi-3-small-requirements.txt`, `setup_phi3.sh` | phi-3-small 전용 패키지 (transformers 4.40.2 고정이라 별도 가상환경. triton 3.4.0 도 이 가상환경에 고정) |
| `qwen-3.5-9b-requirements.txt`, `setup_qwen35.sh` | qwen3.5-9b 전용, 선택: 선형 어텐션 GPU 커널(flash-linear-attention, triton 3.7.1, torch 에 맞춘 causal-conv1d wheel)을 별도 가상환경(`/root/venvs/qwen3.5_9`, `--system-site-packages`)에 설치하고 커널 점검 (`bash setup_qwen35.sh --check`) |

## Value_of_answer (`run_voa_medqa.py`)

데이터, 환자, 모델 호출은 UoT 실행기와 같고 **다음 질문을 고르는 방식만** 다르다.
UoT 는 응답을 받기 전에 "후보 집합이 어떻게 나뉠지"로 질문을 고른다. Value_of_answer 는 질문 K개에 대한 환자의 실제 응답을 먼저 받아 보고, 그 응답이 정답 확신도를 가장 크게 올린 질문을 채택한다. 원본 UoT 패키지는 쓰지 않는다.

```bash
python run_voa_medqa.py --mock                   # API 없이 전체 경로 점검
python run_voa_medqa.py --limit 1                # 실제 호출 1건
python run_voa_medqa.py                          # 8건, question_type=close
python run_voa_medqa.py --question_type open     # doctor_llm, sub_answer_llm 에게 선택지를 보여 주지 않음
python run_voa_medqa.py --model llama-3.1-8b     # 로컬 모델 (아래 "로컬 모델과 C-IP 방식 확률")
```

| 설정 | 기본값 | 인자 |
|---|---|---|
| max_turn | 10 | `--max_turn` |
| n_sub_q (한 턴에 비교할 질문 수 K) | 3 | `--n_sub_q` (= `--n_question`) |
| answer_type | mean_tf | `--answer_type mean_tf\|tf` |
| use_answer (후보 질문의 delta 를 계산할 때 쓰는 응답) | patient | `--use_answer patient\|guess\|q_prob\|sampling`, `--sampling_data`, `--sampling_k`, `--sampling_max_df` |
| doctor_llm | gpt-6-luna, temperature 0.5 | `--model`, `--doctor_temperature` |
| patient_llm | gpt-6-luna, temperature 0.0 | `--patient_model`, `--patient_temperature` |
| sub_answer_llm | gpt-6-luna, temperature 0.0 | `--sub_answer_model`, `--sub_answer_temperature` |
| reasoning.effort | none (세 모델 공통) | `--reasoning_effort` |
| question_type | close | `--question_type close\|open` |
| 확신도 정의 / 계산 방식 | close: switch_margin, open: max / 로컬 모델 + close 는 logit, 그 외 logprob | `--confidence_metric`, `--confidence_mode` |
| 로컬 모델 | 쓰지 않음 (API) | `--model llama-3.1-8b\|qwen2.5-7b\|phi-3-small\|qwen3.5-9b`, `--backend`, `--device`, `--dtype`, `--trust_remote_code`, `--seed` |

### question_type

| | doctor_llm (질문 생성, 멈출 시점) | sub_answer_llm (정답 확신도) | 최종 답 |
|---|---|---|---|
| `close` (기본) | 선택지를 본다 | 선택지를 본다 → 선택지 글자의 확률 | sub_answer_llm 의 마지막 예상 정답(글자) |
| `open` | 선택지를 보지 않는다 | 선택지를 보지 않는다 → 직접 쓴 답의 토큰 확률 | sub_answer_llm 의 마지막 예상 정답(자유 서술). 채점할 때만 선택지와 맞춘다 |

### 한 케이스의 흐름 (`voa_method.converse_voa`)

1. 시작 정보는 `context[0]` + `question` 이다 (`close` 이면 선택지 포함).
2. 매 턴 doctor_llm 이 지금까지의 정보를 보고, 판단하기 충분하면 `ANSWER: ...` 로 답하고 끝낸다. 아니면 새 질문을 `n_sub_q - (이월된 answered_q 수)` 개 만든다.
3. 새 질문마다 patient_llm 의 응답을 받는다 (`t_qa`). 환자 프롬프트와 라벨 규칙은 `run_uot_medqa.py` 와 같다.
   - `yes` / `no` → 환자 기록에 정보가 있어 답한 질문. 후보가 된다.
   - `not_recorded` → `no_recorded` 목록에 넣고, 다음 질문 생성 때 doctor_llm 에게 "기록에 없어 답을 못 받은 질문"으로 알려 다시 묻지 않게 한다. 기본은 후보가 되지 않고 이월되지도 않는다.
     `--include_not_record`(`--include-not-record`)를 주면 **그 턴에 한해 후보가 된다.** 응답 `No, that is not in my record.` 를 그대로 붙여 확신도 변화를 비교하고, 채택되면 정보에 들어가 이후 예상 정답과 최종 답 계산에 쓰인다. 채택되지 않으면 버린다 (이월하지 않음).
4. 후보(이월된 answered_q + 이번 턴의 yes/no 질문 [+ `--include_not_record` 이면 이번 턴의 not_recorded 질문])마다 sub_answer_llm 으로 정답 확신도를 구한다.
   - `t_before_confidence` : 지금까지 채택된 정보만 있을 때의 확신도 (t-1 시점)
   - `t_after_confidence` : 그 질문/응답 하나를 더했을 때의 확신도 (t 시점)
   - `delta_of_confidence = t_after_confidence - t_before_confidence` 가 **최대인 질문을 채택**해 정보에 더한다. 동률이면 먼저 나온 후보(이월된 것 먼저).
   - close 의 기본 지표 `switch_margin` 은 예상 정답이 t-1 시점과 달라진 후보에 대해 delta 를 다르게 계산한다 (아래 "정답 확신도").
5. 채택되지 않은 후보는 `answered_q` 로 남아 다음 턴에 늘어난 정보를 기준으로 다시 비교된다. **`answered_q` 에는 환자 기록에 정보가 있어 답을 받은 질문(yes/no)만 들어간다** (`--include_not_record` 에서도 같다). doctor_llm 에게는 중복 질문을 막기 위해 질문 문장만 보여 주고 응답은 보여 주지 않는다.
6. doctor_llm 이 `ANSWER: ...` 로 충분하다고 하거나 `max_turn` 에 닿으면 멈춘다. **최종 답은 마지막 정보에서 sub_answer_llm 이 낸 예상 정답이다.** doctor_llm 은 언제 멈출지만 정하고, doctor_llm 이 `ANSWER` 뒤에 쓴 답은 비교용으로만 기록한다 (`doctor_answer`, `doctor_agrees`). open 에서는 sub_answer_llm 의 자유 서술 답이 선택지 이름과 그대로 맞지 않을 때만 같은 뜻의 선택지를 묻는 호출(`answer_match_prompt`, 환자 정보 없음)로 글자를 정해 채점한다.

한 턴에 새 질문이 모두 `not_recorded` 이고 이월된 질문도 없으면 채택 없이 그 턴을 쓴다 (`--include_not_record` 이면 not_recorded 질문 중에서 채택한다). `--min_turn N` 을 주면 질문을 N개 채택하기 전에는 doctor_llm 의 조기 답변을 허용하지 않는다.
`--answer_type tf` 에서는 환자가 기록에 없는 내용에도 `No.` 로 답해 구분할 수 없으므로 모든 질문이 후보가 된다. "기록에 정보가 있는 질문만 이월"과 `--include_not_record` 는 `mean_tf` 에서만 의미가 있다.

### use_answer: 환자에게 묻기 전에 질문을 고르는 방식 (`voa_method.converse_voa_expected`)

`--use_answer patient`(기본)는 위 흐름 그대로 후보마다 환자의 실제 응답을 먼저 받는다. 나머지 셋은 환자에게 묻기 전에 delta 의 기댓값으로 질문을 고른다.

응답 종류 a ∈ {yes, no, not_recorded} (`tf` 는 yes, no) 마다 가정 응답(`Yes.` / `No.` / `No, that is not in my record.`)을 정보에 더했을 때의 `delta_a` 를 구하고, 질문의 `delta_of_confidence = Σ_a w_a · delta_a` 로 둔다. delta 는 `--confidence_metric` 그대로다.

| use_answer | 가중치 w_a | 질문 하나에 드는 호출 |
|---|---|---|
| `guess` | 1 / (응답 종류 수). 세 경우의 단순 평균 | sub_answer 2번 |
| `q_prob` | patient_llm 프롬프트의 기록 자리에 환자 기록 대신 지금까지의 대화(초기 정보 + 채택된 질문/응답)를 넣고 이 질문을 했을 때, 응답이 Yes / No / `No, that is not in my record.` 로 시작할 확률 (합 1 로 정규화) | patient 1번 + sub_answer 2번 |
| `sampling` | `--sampling_data`(기본 `medqa_train`)에서 지금까지의 대화와 같은 단어가 가장 많이 겹치는 환자 `--sampling_k`(10)명이 자기 context 를 기록으로 이 질문에 답했을 때의 응답 종류별 비율 | patient k번 + sub_answer 최대 2번 |

- not_recorded 응답은 `--include_not_record` 가 아니면 정보에 들어가지 않으므로 그 경우의 delta 는 0 이다 (sub_answer 를 부르지 않는다). 그래서 기록에 없을 것 같은 질문일수록 delta 기댓값이 작아진다. `--include_not_record` 이면 그 응답도 정보에 더해 계산한다.
- delta 가 가장 큰 질문 **하나만** 환자에게 실제로 묻는다 (턴당 환자 질문 1개). 실제 응답이 yes / no 이면 정보에 더하고, not_recorded 이면 (`--include_not_record` 가 아닐 때) 채택하지 않고 `no_recorded` 에 넣는다. 묻기 전에 고르므로 `answered_q` 이월은 없고 매 턴 `n_sub_q` 개를 새로 만든다.
- `q_prob` 의 확률: 로컬 모델은 세 문자열이 응답의 시작으로 나올 확률을 teacher forcing 으로 정확히 구한다 (P(no) = P("No") − P(not_recorded)). API 모델은 응답을 한 번 생성해 top_logprobs 에서 읽는데, 'No' 뒤가 기록 내용인지 "not in my record" 인지는 생성된 경로에서만 보이므로 근사다 (생성이 Yes 로 시작하면 No 쪽은 반씩으로 둔다. `weight_detail.source` 에 `continuation` / `path` / `assumed` 로 남는다). logprobs 를 주지 않는 patient_llm 에서는 쓸 수 없다.
- `sampling` 의 similarity = 대화에 나온 단어 중 그 환자의 context 에도 나오는 단어 수 (기능어와, 풀의 20% 넘는 환자에게 나오는 증례 상투어 `year`, `old`, `physician` … 는 뺀다. `--sampling_max_df 1.0` 이면 상투어를 빼지 않는다). 표본 환자는 턴마다 그때까지의 대화로 다시 고른다.
- 기록: `candidates[]` 에 `answer_weights`, `weight_detail`, `expected`(응답 종류별 가정 응답의 확신도·delta), `p_answer_change` 가, 물어본 질문에는 `realized`(실제 응답으로 계산한 값)가 붙고, 턴마다 `asked`(실제 응답, 채택 여부, `expected_delta_of_confidence`, 실제 `delta_of_confidence`, `weight_on_real_label`)가 있다. `summary.json` 에는 `mean_expected_delta_of_confidence_selected`, `mean_weight_on_real_label`(실제로 나온 응답 종류에 줬던 가중치의 평균), `asked_not_adopted_rate` 가 더해진다.

### 정답 확신도 (`voa_method.answer_confidence`)

EIG / EIS 참고 코드의 `get_log_probs` 처럼 sub_answer_llm 의 `logprobs` 를 읽는다. 프롬프트도 같은 구조다 (`patient information / question / answer:`).

- prior (`t_before`) = sub_answer 프롬프트 + 지금까지의 정보 + question 에서의 다음 토큰 분포
- posterior (`t_after`) = 같은 프롬프트에 후보 질문/응답 하나를 더했을 때의 다음 토큰 분포

- **close** : 선택지를 보여 주고 글자로 답하게 한다. 답 글자 1토큰 위치의 `top_logprobs` 에서 선택지 글자에 해당하는 토큰의 확률을 모아 선택지 안에서 정규화한다 → `P(A~D | 정보)`. 예상 정답 = 확률이 가장 큰 선택지, confidence = 그 확률. `top_logprobs` 안에 없던 선택지는 확률 0 으로 두고 `missing_options` 에 적는다.
- **open** : 선택지 없이 짧은 답(진단명 등)을 직접 쓰게 한다. 예상 정답 = 생성된 답. **confidence = 답 토큰들의 평균 확률 `exp(mean log p)`** (답 길이를 보정한 값). 답의 첫 줄만 쓰고 공백·문장부호만 있는 토큰은 뺀다. 답 전체 확률(`answer_prob`, 토큰 확률의 곱)과 첫 토큰 확률(`first_token_prob`)도 함께 기록한다.

`--confidence_mode` 는 선택지별 confidence `c(k)` 를 정하고, `--confidence_metric` 은 t-1 → t 의 변화량(delta)을 계산하는 방식이다. 예상 정답은 어느 모드에서나 확률 `p` 가 가장 큰 선택지다.

| `--confidence_mode` | 선택지별 confidence `c(k)` (close) | open | 모델 |
|---|---|---|---|
| `logit` (로컬 + close 기본) | 선택지 글자 토큰의 logit 만 softmax 한 `p(k)` (C-IP 방식) | 쓸 수 없음 | 로컬 |
| `logprob` (그 외 기본) | 답 글자 토큰의 `top_logprobs` 를 모아 정규화한 `p(k)` | 답 토큰 평균 확률 | API · 로컬 |
| `verbalized` | JSON 으로 말하게 한 확률을 정규화한 `p(k)` | JSON 으로 말한 답의 확률 | API · 로컬 |
| `entropy` | 로컬 모델은 `logit`, API 모델은 `logprob` 과 같은 `p(k)` 로 `c(k) = p(k)·log p(k)` (`-p·log p` 의 부호를 뒤집어 클수록 확신. 합 = `-H`). `top_logprobs` 에 없던 선택지는 `p = 0 → c = 0`. 어느 쪽을 썼는지는 후보별 `prob_source` 와 `summary.json` 의 `entropy_prob_source` 에 남는다 | 쓸 수 없음 | API · 로컬 |

| `--confidence_metric` | close | open |
|---|---|---|
| `switch_margin` (close 기본) | 예상 정답이 같으면 `max` 와 같음. 달라지면 `c_after(â) + [c_before(a*) - c_after(a*)]` (`a*` = t-1 예상 정답, `â` = t 예상 정답). **`entropy` 모드는 따로 계산** (아래) | 쓸 수 없음 |
| `max` (open 기본) | `c_after(â) - c_before(a*)` (각 시점 예상 정답의 confidence) | 답 토큰 평균 확률(또는 verbalized 확률)의 차이 |
| `mean` | `mean_k c_after(k) - mean_k c_before(k)`. **`entropy` 모드 전용** (= `[H(before) - H(after)] / 선택지 수`, 엔트로피 감소) | 쓸 수 없음 |
| 논문별 지표 9개 (`bayes_surprise`, `js_surprise`, `prob_gain`, `impact`, `bs_shift`, `belief_change`, `recon_js`, `margin_js`, `state_js`) | 선택지 확률 `p_{t-1} → p_t` 의 변화량 (아래 "논문별 지표") | 쓸 수 없음 |

`mean` 을 `logit` / `logprob` / `verbalized` 와 쓰면 실행 전에 오류가 난다: 이 모드들의 `c(k)` 는 합이 1 인 확률이라 평균이 항상 `1/선택지 수` 이고 delta 가 0 이다.
`entropy` 모드의 `c(k) = p·log p` 는 `p = 1/e ≈ 0.37` 에서 가장 작고 `p → 0` 이나 `p → 1` 이면 0 으로 커진다. 그래서 `max` / `switch_margin` 에서는 확률이 0.25 → 0.37 로 오르면 confidence 가 내려가고, `a*` 의 확률이 0.45 → 0.08 로 떨어지면 "감소량" 이 음수가 된다. `mean` 은 엔트로피 그대로라 이 문제가 없다.

`switch_margin` 은 t-1 시점 예상 정답 `a*` 와 QA 를 더한 뒤의 예상 정답 `â` 가 같은지에 따라 나눠 계산한다.

- 같을 때: `delta = c(정보+qa) - c(정보)` (`max` 와 같음)
- 다를 때: `delta = c(정보+qa) + [c(a*|정보) - c(a*|정보+qa)]`. 아래 예와 값 범위는 `c = p` 인 `logit` / `logprob` / `verbalized` 기준이다. 새 답의 확신도에 "QA 를 더하면서 t-1 예상 정답의 확신도가 줄어든 양"을 더한 값이다. 예: A=1.00 → B=1.00(A=0.00) 이면 `max` 는 0 이지만 `switch_margin` 은 1.00 + 1.00 = 2.00, A=1.00 → B=0.61(A=0.39) 이면 -0.39 가 아니라 0.61 + 0.61 = 1.22.

`entropy` 모드의 `switch_margin` 은 `H = mean_k c(k) = -엔트로피 / 선택지 수` (클수록 확신) 로 계산한다.

- 같을 때: `delta = H_t - H_{t-1}` (`mean` 과 같음, 엔트로피 감소)
- 다를 때: `delta = H_t - [c_{t-1}(â) - c_t(â)] = [c_t(â) - c_{t-1}(â)] - 엔트로피_t / 선택지 수`. 바뀐 답 `â` 의 확신도 변화(`p·log p` 기준)가 t 시점의 평균 불확실성보다 크면 delta 가 양수가 되어 채택될 수 있다. `t_before_confidence` / `t_after_confidence` 에는 `H_{t-1}` / `H_t` 가 기록된다.

`logit` / `logprob` / `verbalized` 에서 두 경우의 값 범위가 다르다. `c(정보) = P(a*|정보)` 이므로 다를 때의 delta 는 `c(정보)` 이상 2 이하이고, 같을 때의 delta 는 `1 - c(정보)` 이하다. 그래서 t-1 시점의 확신도가 0.5 를 넘으면 예상 정답을 바꾸는 후보가 유지하는 후보보다 항상 먼저 채택된다.

후보마다 `answer_changed`, `prev_answer`(= `a*`), `prev_answer_confidence_after`(= `c(a*|정보+qa)`), `prev_answer_confidence_drop` 을 기록하고 (`entropy` 모드의 `switch_margin` 이 쓰는 `c_{t-1}(â)`, `c_t(â)` 는 `t_before.option_conf` 와 후보의 `option_conf` 에 있다), 로그에는 `답 변경 'A'→'B'` 로 표시한다. open 은 임의 문자열 `a*` 의 확률을 다시 구할 수 없어 `max` 를 쓰고 `answer_changed`(생성된 답 문자열 비교)만 기록한다.

`max` 는 두 시점의 예상 정답이 달라도 각자의 confidence 를 비교한다. `entropy` 모드에서는 후보마다 `option_conf`(선택지별 `p·log p`)도 기록한다.
어떤 지표로 고르든 후보마다 계산할 수 있는 지표의 값을 모두 `deltas` 에 기록하고, close 에서는 EIS 코드와 같은 값(`target_token` = t 예상 정답, `prob_before`, `prob_after`, `log_prob_gain`, `probability_ratio`)을 `target_gain` 에 기록한다. target 이 한쪽 `top_logprobs` 에 없으면 0 으로 계산하지 않고 `error` 로 남긴다.

#### 논문별 지표: 선택지 확률의 변화량 (close 전용)

`switch_margin` / `max` / `mean` 은 선택지별 confidence `c(k)` 의 요약값(예상 정답의 값, 평균)을 두 시점에서 비교한다. 아래 아홉 지표는 선택지 확률 `P = p_{t-1}`, `Q = p_t` 의 변화를 직접 잰다. 어느 `--confidence_mode` 에서나 같은 확률 `p` 로 계산하므로(`entropy` 모드에서도 `p·log p` 가 아니라 `p`) mode 는 `p` 를 읽는 방식만 정하고, `logit` 과 로컬 모델의 `entropy` 는 같은 질문을 고른다. `t_before_confidence` / `t_after_confidence` 에는 각 시점 예상 정답의 확률이 기록된다. `a*` = t-1 예상 정답, `â` = t 예상 정답, 로그는 자연로그다.

| `--confidence_metric` | delta | 출처 |
|---|---|---|
| `bayes_surprise` | `KL(Q ‖ P) = Σ_k q_k·log(q_k / p_k)` | Itti & Baldi (NIPS 2005) 의 Bayesian surprise |
| `js_surprise` | `JS(P, Q) = Σ_k js_k` (0 ~ log 2) | SPIKE-RL (ICLR 2026) 이 쓴 유계 surprise |
| `prob_gain` | `max_k q_k - max_k p_k` | Nelson (2005) 의 probability gain |
| `impact` | 선택지별 확률 변화의 절댓값 합 `Σ_k abs(q_k - p_k)` (0 ~ 2) | Nelson (2005) 의 impact |
| `bs_shift` | `â ≠ a*` 이면 `KL(Q ‖ P)`, 같으면 0 | AutoDiscovery (NeurIPS 2025) 의 Bayesian surprise under belief shift |
| `belief_change` | `abs(q(a*) - p(a*))` | AutoDiscovery 개정판 부록, Agarwal 외 (2026) 의 평균 믿음 변화 |
| `recon_js` | `R = [-d(a*)]₊ + Σ_{k≠a*} [d_k]₊`, `d_k = sgn(q_k - p_k)·js_k` | 이 프로젝트의 제안. 선택지별 부호 벡터는 Surprise Calibration (EMNLP 2025) 의 class 별 surprise 에서 온 생각 |
| `margin_js` | `κ·R` | 이 프로젝트의 제안. `bs_shift` 의 0/1 조건을 연속화 |
| `state_js` | `w·[H(P) - H(Q)]₊ / log n + (1 - w)·κ·R / log 2` (`JS < js_floor` 이면 0) | 이 프로젝트의 제안 |

- `js_k = ½·[p_k·log(2p_k / (p_k + q_k)) + q_k·log(2q_k / (p_k + q_k))]`. 각 항이 0 이상이고 합이 JS 다. 여기에 확률이 오른 선택지는 +, 내린 선택지는 − 를 붙인 것이 `d_k` 이고, `R` 은 JS 중 `a*` 의 하락과 다른 선택지의 상승이 만든 부분이다 (나머지 `JS - R` 은 `a*` 의 상승과 다른 선택지의 하락).
- `κ = min(1, max(0, r))`. `m = p(a*) - max_{k≠a*} p_k`, `m′ = q(a*) - max_{k≠a*} q_k` (`a*` 의 여유) 로 `m′ < m` 이면 `r = (m - m′) / m`, 아니면 `r = -(m′ - m) / (1 - m)`. `r ≥ 1` 은 `a*` 가 더는 단독 1위가 아니라는 뜻이라, 예상 정답이 바뀐 후보는 항상 `κ = 1` 이다.
- `w = sigmoid((h - state_tau) / state_scale)`, `h = H(P) / log n` (n = 선택지 수). t-1 분포가 불확실하면(h 가 큼) 엔트로피 감소를, 확신 상태이면(h 가 작음) `margin_js` 를 본다. `--state_tau`(기본 0.5), `--state_scale`(0.1), `--js_floor`(0)로 바꾸고, 쓴 값은 `summary.json` 의 `metric_params` 에 남는다. `state_tau` 는 모델마다 확신도 분포가 달라 dev 실행의 `h` 분포를 보고 정하는 편이 안전하다.
- 논문의 식을 4지선다로 옮긴 부분: `bs_shift` 는 이진 믿음이 0.5 경계를 넘는 조건을 "예상 정답이 바뀐다" 로, `belief_change` 는 믿음을 "`a*` 가 맞다" 의 확률 `p(a*)` 로 두었다. `prob_gain` 은 `logit` / `logprob` / `verbalized` 의 `max` 와 같은 값이다 (`entropy` 모드의 `max` 는 `p·log p` 를 비교하므로 다르다).
- `bayes_surprise` 와 `bs_shift` 의 KL 은 `p`, `q` 를 `1e-5` 이상으로 올려 다시 정규화한 뒤 계산한다. API 모델의 `logprob` 에서 `top_logprobs` 에 없던 선택지(`p = 0`)에 확률이 생기면 KL 이 이 하한에 좌우된다 (예: (0.97, 0.03, 0, 0) → (0.50, 0.05, 0.45, 0) 의 KL = 4.52). 그런 모델에는 0 확률에서도 정의되는 `js_surprise` 가 낫다.
- `bs_shift`, `recon_js`, `margin_js` 는 현재 답을 굳히는 후보에 모두 0 을 준다. 한 턴의 후보가 전부 0 이면 다른 지표와 같이 먼저 나온 후보(이월된 질문이 먼저)가 채택된다.
- `--use_answer guess / q_prob / sampling` 에서는 다른 지표와 같이 가정 응답별 delta 의 가중 평균을 쓴다.

**`--confidence_mode entropy --confidence_metric mean` 과의 차이.** `mean` 의 delta 는 `[H(P) - H(Q)] / n` 이다. 엔트로피는 확률값들의 모양만 보므로 어느 선택지가 그 확률을 갖는지가 바뀌어도 값이 같다. `P = (A 0.60, B 0.30, C 0.07, D 0.03)` 에서 여섯 가지 갱신에 대한 값은 다음과 같다 (`state_js` 는 기본 설정, 이 `P` 에서 `h = 0.69`, `w = 0.87`).

| 갱신 `Q` | `mean` | `switch_margin` (entropy) | `bayes_surprise` | `js_surprise` | `prob_gain` | `impact` | `bs_shift` | `belief_change` | `recon_js` | `margin_js` | `state_js` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 강화 (0.90, 0.06, 0.03, 0.01) | +0.136 | +0.136 | 0.232 | 0.065 | +0.300 | 0.600 | 0 | 0.300 | 0 | 0 | 0.342 |
| E2 A↔B 교환 (0.30, 0.60, 0.07, 0.03) | 0 | −0.185 | 0.208 | 0.051 | 0 | 0.600 | 0.208 | 0.300 | 0.051 | 0.051 | 0.009 |
| E3 근접 (0.46, 0.44, 0.07, 0.03) | −0.013 | −0.013 | 0.046 | 0.011 | −0.140 | 0.280 | 0 | 0.140 | 0.011 | 0.011 | 0.002 |
| E4 B↔C 교환 (0.60, 0.07, 0.30, 0.03) | 0 | 0 | 0.335 | 0.077 | 0 | 0.460 | 0 | 0 | 0.038 | 0 | 0 |
| E5 강한 뒤집힘 (0.06, 0.90, 0.03, 0.01) | +0.136 | +0.163 | 0.814 | 0.213 | +0.300 | 1.200 | 0.814 | 0.540 | 0.207 | 0.207 | 0.380 |
| E6 C↔D 교환 (0.60, 0.30, 0.03, 0.07) | 0 | 0 | 0.034 | 0.008 | 0 | 0.080 | 0 | 0 | 0.004 | 0 | 0 |

- `mean` 은 E1(현재 답 강화)과 E5(답 뒤집힘)에 같은 값을, 확률만 서로 바뀐 E2 / E4 / E6 에 0 을, 답이 거의 뒤집힐 뻔한 E3 에 음수를 준다.
- `bayes_surprise` = `n·mean + Σ_k (p_k - q_k)·log p_k`. 둘째 항은 t-1 에 확률이 높던 선택지에서 낮던 선택지로 확률이 옮겨 갈 때 양수다. 항상 0 이상이라 E3 도 양수가 되고 E2 와 E5 를 잡지만, 답과 무관한 E4 에 E2 보다 큰 값을 준다.
- `js_surprise` 는 `H((P+Q)/2) - ½H(P) - ½H(Q)` 로, 두 분포를 중간 분포와 비교한다. KL 과 같은 것을 보되 값이 `log 2` 이하이고 0 확률에서도 정의된다. E4 > E2 인 점은 KL 과 같다.
- `prob_gain` 은 최대 확률만 본다. `mean` 처럼 E1 = E5, E2 = 0 이고, 1위 밖의 선택지끼리 확률이 옮겨 가는 변화를 `mean` 과 달리 무시한다.
- `impact` 는 선택지별 변화를 더하므로 E2 를 잡지만 방향을 보지 않아 E1 = E2 다.
- `bs_shift` 는 답이 바뀐 E2, E5 에만 KL 을 주고 나머지는 0 이다. `mean` 이 가장 높게 치는 E1 이 0 이 된다.
- `belief_change` 는 `a*` 의 확률이 변한 크기만 본다. 오르든 내리든 같아 E1 = E2 이고, `a*` 가 그대로인 E4 / E6 은 0 이다.
- `recon_js` 는 `a*` 가 내려가고 다른 선택지가 올라간 부분만 세어 E1 이 0 이 된다. 다만 `a*` 와 무관한 E4 의 C 상승도 센다.
- `margin_js` 는 여기에 `a*` 의 여유가 깎인 비율을 곱해 E4 / E6 을 0 으로 만들고, 뒤집히지 않은 E3 을 뒤집힘 직전(`κ = 0.93`)으로 반영한다. `mean` 이 0 이하로 치는 E2, E3 을 양수로 치고 E1 은 0 이므로 우선순위가 `mean` 과 반대다.
- `state_js` 는 t-1 분포가 불확실할 때는 `mean` 과 같은 순서(음수는 0 으로 자른 정규화 엔트로피 감소)를 따르고, 확신 상태에서는 `margin_js` 를 따른다. 예: `P = (0.90, 0.06, 0.03, 0.01)` (`w = 0.12`) 에서 `mean` 은 A 0.97 로의 강화(+0.064)를 A 0.60 · B 0.35 로의 도전(−0.111)보다 위에 두지만 `state_js` 는 0.022 대 0.065 로 도전을 위에 둔다.

`switch_margin` 을 `entropy` 모드로 쓰면 답이 바뀐 후보가 항상 보상되지는 않는다 (E2 −0.185, E5 +0.163). 달라질 때의 delta 가 `[c_t(â) - c_{t-1}(â)] - 엔트로피_t / n` 이라, 바뀐 답 `â` 의 `p·log p` 증가가 t 시점의 평균 불확실성보다 커야 양수가 된다. E2 는 0.055 − 0.240, E5 는 0.266 − 0.104 다.

gpt-6-luna 에서 확인된 제약 (2026-11-18 실행)

- `top_logprobs` 는 5 까지다 (20 을 보내면 400). `--top_logprobs` 기본값은 5 이고, 상한을 넘으면 오류 문장에서 상한을 읽어 줄여서 다시 요청한다. 선택지가 4개인 close 에서는 5개로 충분하지만, 상위 20개가 필요하면 `--sub_answer_model` 로 20 을 받는 모델을 써야 한다.
- 출력 토큰 한도를 3 으로 두었을 때 3토큰을 다 쓰고도 토큰 logprobs 가 오지 않았다. 지금은 한도를 16 으로 두고 선택지 글자가 나오는 첫 위치를 읽는다. 그래도 출력이 잘려 logprobs 가 비면 한도를 4배씩 늘려 다시 요청하고, 그 밖의 이유로 비면 같은 요청을 다시 보낸다 (합쳐서 3번). 끝내 받지 못하면 마지막 응답의 `finish_reason`, 내용, 사용 토큰 수를 `confidence_fallback_reason` 에 적는다.
- 모델이 실제로 무엇을 돌려주는지는 `python check_probs.py --model <API 모델>` 로 볼 수 있다 ([A] 요청 5건: 출력 한도 1 / 3 / 16 / 없음, Responses API, [4] 실제 코드로 뽑은 라벨 확률).

`--confidence_mode` 를 주지 않으면 sub_answer_llm 이 로컬 모델이고 close 이면 `logit`(C-IP 방식, 아래 절), 그 밖에는 `logprob` 을 쓴다. 실제로 쓴 방식은 `summary.json` 의 `confidence_mode_used` 에 남는다. `verbalized` 는 close 에서는 선택지별 확률을, open 에서는 답과 그 답이 맞을 확률을 JSON 으로 말하게 한다. 모델이 `logprobs` 를 거부하면 자동으로 바꾸지 않고 케이스가 오류로 기록되므로, 그런 모델에는 `--confidence_mode verbalized` 를 직접 준다.
모델이 `temperature` 를 거부해 빼고 호출한 경우에는 `summary.json` 의 `dropped_params` 에 역할별로 남는다.

### 병렬 실행 (`--n_parallel`, `--n_inner`)

MedQA test 1,273건을 케이스 하나씩, 호출 하나씩 차례로 돌리면 gpt-6-luna 로 한 실행에 9시간쯤 걸렸다. 지금은 두 층에서 동시에 진행한다.

| 인자 | 하는 일 | 기본값 |
|---|---|---|
| `--n_parallel N` | 케이스 N개를 동시에 진행한다 (`run_cases_async`, asyncio). 케이스마다 `VoATask` 와 호출기 한 벌을 따로 쓰고, `run.log` 와 `dialogues.jsonl` 은 케이스 순서대로 기록한다. 화면에는 케이스가 끝나는 대로 `[진행 n/전체]` 줄이 먼저 찍힌다 | API 모델·mock 8, 로컬 모델이 하나라도 있으면 4 |
| `--n_inner K` | 한 케이스 안에서 서로 독립인 호출 K개를 동시에 보낸다 (`VoATask.pmap`): 새 질문들의 환자 응답, 후보들의 확신도, 가정 응답의 확신도, `q_prob` 의 질문별 확률, `sampling` 의 표본 환자 응답 | API 모델·mock 4 (`sampling` 은 8), 로컬 모델 1 |

- **API 모델**: 요청이 최대 N × K 개까지 동시에 나간다. rate limit(429)에 걸리면 서버가 알려 준 시간(Retry-After)만큼 같은 연결을 쓰는 요청이 모두 함께 쉬고 다시 보낸다 (요청 하나당 12번까지). 그래도 실패한 케이스는 `error` 로 기록되어 오답으로 집계되므로 `summary.json` 의 `n_errors` 가 0 인지 확인하고, 0 이 아니면 N 을 줄인다. 모델이 거부한 파라미터(temperature 등)와 `top_logprobs` 상한은 한 번 알게 되면 모든 케이스가 함께 쓴다.
- **로컬 모델**: 동시에 진행하는 케이스들의 생성 요청(의사 질문, 환자 응답)을 최대 N개씩 묶어 배치로 디코딩한다 (UoT 의 `--n_parallel` 과 같은 `hf_client` 배치 생성. GPU 메모리가 모자라면 배치를 반으로 나눠 다시 한다). 선택지 확률을 읽는 호출(`logit`, `entropy`, `q_prob`)은 묶지 않고 한 번에 하나씩 계산하므로 그 값은 순차 실행과 같다. 배치 생성은 bs=1 과 수치가 조금 달라 의사 질문·환자 응답의 문장이 순차 실행과 같지는 않다. 한 비교 안에서는 같은 N 을 쓴다.
- **순차 실행**: `--n_parallel 1 --n_inner 1` 이면 예전과 같은 순서로 하나씩 호출한다. mock 은 병렬이어도 순차와 같은 기록이 나온다.
- `summary.json` 에 `n_parallel`, `n_inner`, `test_turn_idx`, `seed_used`, `sec_per_case`, (로컬 모델) `hf_batching` 이 남는다.
- `--mock --mock_delay 0.05` 로 호출 지연을 흉내 내면 API 없이 병렬 실행의 속도를 볼 수 있다 (60건 기준 순차 41.8초, 8 × 4 는 3.2초).

### 결과 파일 (`results/<모델>/<use_answer>/voa_<metric>_<mode>_<answer_type>_<data>_<question_type>_<n_sub_q>[_inclNR][_t<반복>]_<시각>/`)

`<모델>` 은 의사 모델(로컬 모델은 짧은 이름, `--mock` 은 `mock`), `<use_answer>` 자리는 `patient` / `guess` / `q_prob` / `sampling<k>` 이다. `--include_not_record` 이면 `_inclNR`, `--test_turn_idx k` 이면 `_t<k>` 가 붙는다. `--exp_name` 을 주면 이 경로 대신 `results/<exp_name>_<시각>/` 에 쓴다.

`results/` 는 모델 폴더 아래에 묶음 폴더가 놓인다: `patient` · `guess` · `q_prob` · `sampling<k>` (VoA), `all_info`, `uot`, `cip`. 2026-12-26 이전의 실행 폴더는 이 구조로 옮겼고(`results/_reorganized_20261226.tsv` 에 옛 경로 → 새 경로), 이름의 `<mode>` 는 실제로 쓴 방식(`confidence_mode_used`)이다. 끝나지 않았거나 모든 케이스가 오류인 실행은 `<모델>/_incomplete/<use_answer>/` 에 있다. `results/_to_delete/` 는 옮기면서 남은 사본과 빈 폴더라서 지워도 된다.

- `run.log` : 턴별 새 질문과 응답 라벨, 후보별 `Δ`·`after`·예상 정답·확률, 채택된 질문(`*`), 이월·no_recorded 개수
- `dialogues.jsonl` : 케이스별 기록
  - `turns[]` : `n_answered_q_carried`, `n_new_requested`, `t_qa`, `t_before`(예상 정답·`t_before_confidence`), `candidates[]`(`t_after_confidence`, `delta_of_confidence`, `answer_changed`, `prev_answer`, `prev_answer_confidence_after`, `prev_answer_confidence_drop`, `deltas`, `target_gain`, `pred`, `carried`, `born_turn`, `selected`), `selected`, `answered_q_after`, `no_recorded_after`
  - 확신도 기록은 close 면 `probs`, `gold_prob`, `option_mass`, open 이면 `answer_prob`, `first_token_prob`, `tokens`(답 토큰과 확률)가 붙는다.
  - `include_not_record`, `n_selected_not_recorded`, `selected_qa`(`label` 이 `not_recorded` 이면 기록에 없다는 응답이 채택된 것), `answered_q_left`, `no_recorded`, `confidence_trace`(채택할 때마다의 확신도), `stop_reason`(`doctor_sufficient` / `max_turn` / `no_question`), `prediction`(최종 답의 선택지 글자), `correct`, `prediction_sub_answer`(sub_answer_llm 이 낸 답 그대로), `doctor_answer`, `doctor_answer_letter`, `doctor_agrees`, `n_answer_changes`(채택한 질문으로 예상 정답이 바뀐 횟수)
  - `gold_prob`(정답 선택지의 확률)은 close 전용이고 평가용으로만 기록한다. 질문 선택에는 쓰지 않는다.
- `summary.json` : `accuracy`(최종 답 = sub_answer_llm 의 마지막 예상 정답), `doctor_agreement`(doctor_llm 이 `ANSWER` 로 낸 글자가 최종 답과 같았던 비율, close), `mean_answer_changes`, `mean_turns`, `mean_selected_questions`, `mean_patient_questions`, `mean_yes/no/not_recorded`, `mean_selected_not_recorded`(`--include_not_record` 로 채택된 not_recorded 질문 수), 처음/마지막 confidence 평균, `mean_delta_of_confidence_selected`, `stop_reasons`, `top_logprobs_used`, `logprob_min_tokens`(토큰 logprobs 를 받으려고 늘린 출력 한도, 0 = 늘리지 않음), LLM 호출·토큰 수. gold_prob 평균과 `min_option_mass` 는 close 전용이다.

### 로컬 모델과 C-IP 방식 확률 (`hf_client.py`)

`--model` 에 로컬 모델을 주면 doctor_llm / patient_llm / sub_answer_llm 세 역할이 그 모델 **한 벌을 공유**한다. C-IP(Conformal Information Pursuit, NeurIPS 2025)가 한 LLM 으로 predictor·querier(의사)와 answerer(환자)를 모두 돌리는 것과 같은 구성이고, API 키는 필요 없다.

```bash
pip install -r requirements.txt                                 # phi-3-small 은 bash setup_phi3.sh (별도 가상환경)
bash setup_qwen35.sh                                            # qwen3.5-9b 를 GPU 에서 빠르게 (선택, 별도 가상환경. 아래 표 참고)
python check_probs.py --model all --trust_remote_code          # 처음 한 번: 네 모델의 라벨 토큰 id, 프롬프트, 확률 점검
python check_probs.py --model all --tokenizer_only --trust_remote_code   # 토큰 id 만 (가중치 없이)
python run_voa_medqa.py --model llama-3.1-8b
python run_voa_medqa.py --model qwen2.5-7b
python run_voa_medqa.py --model phi-3-small --trust_remote_code
source /root/venvs/qwen3.5_9/bin/activate && python run_voa_medqa.py --model qwen3.5-9b   # setup_qwen35.sh 를 썼다면
```

| 별칭 | Hugging Face id | 비고 |
|---|---|---|
| `llama-3.1-8b` | `meta-llama/Meta-Llama-3.1-8B-Instruct` | 접근 승인이 필요한 저장소다. 승인 뒤 `huggingface-cli login` |
| `qwen2.5-7b` | `Qwen/Qwen2.5-7B-Instruct` | |
| `phi-3-small` | `microsoft/Phi-3-small-128k-instruct` | 모델 저장소의 코드를 실행해야 하므로 `--trust_remote_code` 가 필요하다. 토크나이저가 tiktoken 을 쓴다 |
| `qwen3.5-9b` (`qwen-3.5-9b`) | `Qwen/Qwen3.5-9B` | C-IP 논문 밖의 추가 모델. qwen3_5 를 아는 transformers 5.x 가 필요하다. 비전 인코더가 붙은 체크포인트지만 텍스트 부분만 올린다. 기본이 thinking 모드라 `enable_thinking=False` 로 끄고 쓴다 (빈 `<think></think>` 뒤에서 바로 답함). 저장소에 `generation_config.json` 이 없어 `<\|im_end\|>` 에서 멈추도록 eos 를 더한다. 24/32 층이 선형 어텐션(Gated DeltaNet)이라 GPU 커널 `flash-linear-attention`(fla), `causal-conv1d` 를 쓰며, 없으면 transformers 가 "... is falling back to its reference PyTorch implementation" 경고와 함께 느린 torch 구현을 쓴다 (결과는 같음). `bash setup_qwen35.sh` 로 별도 가상환경에 설치하고 그 가상환경에서 실행한다 (설치 끝의 pip `ERROR: ... torch 2.8.0+cu129 requires triton==3.4.0` 은 설치 후 안내일 뿐이라 스크립트는 `--no-warn-conflicts` 로 끈다). Blackwell GPU(sm_100/sm_120)에서는 fla 에 triton>=3.7.1 이 필요해 (torch 2.8.0 의 triton 3.4.0 으로는 CUDA illegal memory access 위험) 그보다 낮으면 `hf_client` 가 fla 를 끄고 알린다 (`TRIAGE_FLA=on` 이면 그대로 씀, `off` 면 항상 끔). causal-conv1d 는 불러오기 전에 이 GPU 에서 한 번 돌려 보고 안 되면 실제 오류와 함께 끈다 |

별칭 대신 Hugging Face id(`org/name`)나 내려받은 모델 폴더 경로를 줘도 된다. 이름에 `/` 가 없고 별칭도 아니면 API 모델로 본다 (`--backend hf` 로 강제할 수 있다).

| 인자 | 기본값 | 내용 |
|---|---|---|
| `--backend auto\|api\|hf` | auto | auto 는 모델 이름으로 판단한다 |
| `--device` | cuda > mps > cpu | `cuda:1` 처럼 지정하거나, `auto` 로 여러 GPU 에 나눠 올린다 (C-IP 코드의 `device_map="auto"`) |
| `--dtype` | cuda 에서 bfloat16 | `float16`, `float32` |
| `--attn_implementation` | 모델 기본값 | 예) `flash_attention_2` (C-IP 코드의 설정. flash-attn 설치 필요) |
| `--seed` | 0 | doctor_llm 표본 추출(temperature 0.5)의 seed |
| `--patient_model`, `--sub_answer_model` | `--model` 과 같음 | 역할별로 다른 모델을 줄 수 있다. 예) 환자만 API: `--model llama-3.1-8b --patient_model gpt-6-luna` |

temperature 는 VoA 설정(doctor 0.5, patient 0.0, sub_answer 0.0)을 그대로 쓴다. 0 이면 greedy, 0 보다 크면 그 온도로 표본 추출한다. C-IP 코드는 텍스트 생성에 `do_sample=True, temperature=0.7` 을 쓰므로, 그 설정에 맞추려면 `--doctor_temperature 0.7 --patient_temperature 0.7` 을 준다. 표본 추출할 때의 top_p, top_k, repetition_penalty 는 각 모델 `generation_config` 의 기본값을 따른다 (C-IP 코드도 같다).

#### 확률 계산 (`--confidence_mode logit`, 로컬 모델의 `entropy`. 로컬 모델 + close 의 기본은 `logit`)

C-IP 공식 코드(`compute_posteriors`, `get_class_probs_from_logits`)와 같은 순서다.

1. 메시지를 만든다 (`voa_method.cip_predictor_messages`).
   - system: C-IP 의 `PREDICTOR_SYSTEM_PROMPT` (`{"answer": "A/B/C/D", "explanation": ...}` 형식으로 답하라는 지시)
   - user: C-IP 의 `PREDICTOR_PROMPT` (Initial Info, Conversation Log, Question, Options)
   - assistant: `{"answer": "` 까지만 미리 채운다 (prefill)
2. chat template 을 적용하되 assistant 턴을 닫지 않는다. 그러면 모델의 다음 토큰이 곧 답 글자다.
3. 그 위치의 전체 어휘 logit `z` 에서 선택지 글자 토큰만 골라 softmax 한다.

   `P(y | 정보) = exp(z_y) / Σ_{y' ∈ {A,B,C,D}} exp(z_{y'})`

이 분포를 `P(·|정보)` 로 써서 confidence(= 최대 확률), `switch_margin` 등 위의 지표를 그대로 계산한다. `t_before` 는 채택된 QA 까지, `t_after` 는 후보 QA 하나를 더한 Conversation Log 로 같은 계산을 한다. 생성 없이 forward 한 번으로 끝난다.

| | `logprob` (API 모델) | `logit` (로컬 모델, C-IP 방식) |
|---|---|---|
| 프롬프트 | `sub_answer_prompt` (답 글자만 쓰게 함) | C-IP predictor 프롬프트 + assistant prefill |
| 읽는 값 | 생성된 답 위치의 상위 5개 logprob | 다음 토큰의 전체 어휘 logit |
| 정규화 | `B`, ` B` 같은 변형을 글자별로 합친 뒤 선택지 안에서 정규화 | 선택지 글자 토큰 4개의 logit 에 softmax |
| 상위 K 밖의 선택지 | 확률 0 (`missing_options`) | 생기지 않는다 (네 선택지 모두 값이 있다) |
| 모델 호출 | 생성 1회 | forward 1회 |

`logit` 방식에서 후보·시점마다 더 기록하는 값

- `class_logits` : 선택지별 logit (softmax 하면 `probs` 가 다시 나온다)
- `class_ranks` : 전체 어휘에서 선택지 글자 토큰의 순위. 5위·20위 밖을 0 으로 두면 top-5 / top-20 접근을 사후에 흉내 낼 수 있다
- `option_mass` : 전체 어휘 확률 중 선택지 글자 토큰 4개가 차지하는 합. 1 에 가까워야 하고, 낮으면 모델이 글자가 아닌 토큰을 내려는 것이다 (`summary.json` 의 `min_option_mass`)

`summary.json` 에는 `backend`(역할별 `hf` / `api` / `mock`)와 `confidence_mode_used: logit` 이 남고, `run.log` 첫머리에 선택지 글자 토큰 id 가 찍힌다.

로컬 모델에 `--confidence_mode logprob` 을 주면 API 와 같은 프롬프트·같은 계산(`--top_logprobs` 개로 자른 분포)을 로컬 모델로 한다. 같은 모델에서 두 방식을 비교할 때 쓴다. `question_type=open` 은 선택지 글자 토큰이 없어 `logit` 을 쓸 수 없고, 로컬 모델에서도 답 토큰의 평균 확률(`logprob`)을 쓴다.

#### C-IP 공식 코드와 같은 점, 다른 점

같은 점: predictor 프롬프트 문장(선택지가 A~D 이면 문자열이 같다), prefill `{"answer": "`, 선택지 글자 토큰 logit 의 softmax, 한 모델이 세 역할을 맡는 구성.

다른 점

- **확률 추출 방법만 통일했다.** C-IP 의 conformal 보정(길이별 임계값, 예측 집합 크기)은 들어 있지 않다. 질문을 고르는 기준은 VoA 의 `delta_of_confidence` 그대로다.
- 공식 MediQ 코드(`src/mediq/`)는 Llama-3.1-8B 만 받고(`mediq_entropy.py` 는 Phi-3-medium 도 받는다) Llama 의 선택지 토큰 id 를 `[32, 33, 34, 35]` 로 적어 두었다. Qwen2.5-7B 와 Phi-3-small 은 20Q 코드(`src/20q/`)에만 있다. 여기서는 토크나이저에서 id 를 구하므로 세 모델 모두 MedQA 에 쓸 수 있다. Llama-3.1 에서 32~35 가 나오는지는 `check_probs.py` 와 `run.log` 로 확인한다. 공식 코드에 값이 없는 Qwen2.5-7B, Qwen3.5-9B, Phi-3-small 도 토크나이저로 확인하면 A~D 가 32~35 다 (`check_probs.KNOWN_CLASS_IDS`).
- 공식 코드는 chat template 결과를 문자열로 만든 뒤 기본 설정으로 다시 토큰화해, 토크나이저가 BOS 를 붙이는 모델(Llama)에서는 BOS 가 두 번 들어간다. 여기서는 한 번만 넣는다. 차이의 크기는 `check_probs.py` 의 `official-b` 에서 볼 수 있다.
- 공식 코드는 system 프롬프트를 `.format` 없이 써서 형식 예시의 중괄호가 `{{...}}` 로 들어간다. 여기서는 `{...}` 한 겹이다.
- 공식 코드의 Conversation Log 는 `Patient's Fact: <응답>` 한 줄씩이다 (환자가 사실 문장으로 답한다). VoA 의 환자는 Yes/No 로 답하므로 `Doctor's Question: ... / Patient's Answer: ...` 로 질문을 함께 적는다.
- 공식 코드는 `generate(max_new_tokens=1, output_logits=True)` 의 첫 logit 을 쓰고, 여기서는 forward 한 번의 마지막 위치 logit 을 쓴다. 같은 값이다.
- doctor_llm, patient_llm 의 프롬프트와 temperature 는 VoA 의 것이다 (질문 K개 생성, `mean_tf` 환자).

#### 점검 범위

`hf_client` 와 `logit` 방식은 무작위로 초기화한 소형 모델에 Llama-3.1 / ChatML(Qwen) / Phi-3-small 형식의 chat template 을 붙여 점검했다 (transformers 5.24.1). 확률이 공식 코드의 계산 순서와 같은 값인지, 프롬프트가 공식 문자열과 같은지, VoA 전체 흐름이 도는지를 확인한 것이다. **실제 Llama-3.1-8B, Qwen2.5-7B, Phi-3-small 가중치로는 돌려 보지 않았다.** 처음 실행할 때 확인할 것

- `python check_probs.py --model <모델 ...|all>` 의 요약에서 모델마다 토큰 id, 프롬프트, logit 확률, logprob 확률 묶음이 모두 PASS 인지
- 실행 뒤 `summary.json` 의 `confidence_mode_used` 가 `logit` 인지, `min_option_mass` 가 낮지 않은지
- Phi-3-small 은 모델 저장소의 코드가 특정 패키지 버전을 요구한다. 불러오지 못하면 모델 카드에 적힌 버전으로 별도 환경을 만든다. `continue_final_message` 가 없는 transformers 에서는 공식 코드처럼 턴 종료 문자열을 잘라 내는 방식으로 자동 처리한다.
- 7~8B 모델은 `Question i: ...?` / `ANSWER: ...` 형식이나 환자의 Yes/No 형식을 gpt-6-luna 보다 자주 어길 수 있다. `run.log` 의 질문 생성 재요청, `other` 라벨 수를 본다.

### 프롬프트 (`voa_prompts.py`)

| 프롬프트 | 입력 → 출력 |
|---|---|
| `doctor_prompt` | 초기 정보, question, (close: 선택지), 채택된 질문/응답, answered_q 질문, no_recorded 질문 → `ANSWER: ...` 또는 `Question i: ...?` n줄 |
| `sub_answer_prompt` (close) | 초기 정보 + 질문/응답, question, 선택지 → 답 글자 1토큰 (top_logprobs 를 읽음) |
| `sub_answer_open_prompt` (open) | 초기 정보 + 질문/응답, question → 짧은 답 (답 토큰의 logprobs 를 읽음) |
| `sub_answer_verbalized_prompt`, `sub_answer_open_verbalized_prompt` | 같은 입력 → 선택지별 확률 JSON / 답과 확률 JSON (logprobs 를 못 쓸 때) |
| `cip_predictor_system_prompt`, `cip_predictor_prompt` + `CIP_ANSWER_PREFILL` (로컬 모델, logit) | 초기 정보, 채택된 질문/응답, question, 선택지 → assistant 턴 `{"answer": "` 뒤 다음 토큰의 logit |
| `answer_match_prompt` (open 채점용) | sub_answer_llm 의 자유 서술 답, 선택지 → 같은 뜻의 선택지 글자 또는 `NONE` |
| 환자 | `medqa_prompts.simulator_prologue` / `simulator_prologue_tf` 를 그대로 사용 |

## C-IP baseline (`run_cip_medqa.py`)

VoA 와 같은 테스트 케이스(`medqa_test`)에서 C-IP(NeurIPS 2025)를 비교 기준으로 돌린다. 질문 후보 생성·질문 선택·엔트로피 상한·분위수 계산은 공식 코드(`Conformal-IP-master/src/mediq`)를 고치지 않고 불러 쓰고, 모델 호출과 데이터에 묶인 메서드만 하위 클래스에서 바꾼다 (바꾼 곳은 파일 머리의 설명 참고).

```bash
python make_medqa_train.py                     # (한 번만) dataset/medqa_train.jsonl 생성
python run_cip_medqa.py --calibrate_only       # (선택) τ_k 만 먼저 구해 둔다
python run_cip_medqa.py                        # llama-3.1-8b, test=medqa_test / est=medqa_train / cal=medqa_dev
python run_cip_medqa.py --est_resample case --reuse_query_answers   # est 응답 생성을 줄여 빠르게
python run_cip_medqa.py --mock --limit 6 --est_limit 60 --cal_limit 60
./run_shell.sh -e cip -d medqa_test -m llama-3.1-8b
```

| 역할 | 옵션 | 기본 | 쓰임 |
|---|---|---|---|
| D_test | `--data` | `medqa_test` (1,273) | 테스트 케이스. 질문 후보 = atomic_facts 마다 질문 하나 |
| D_cal | `--cal_data` | `medqa_dev` (1,272 중 1,258 사용) | 길이 k 마다 200건 복원추출 → 각 건의 `context[1:]` 문장 k 개(복원추출)를 기록으로 주고 정답 점수 -P(정답) 의 (1-alpha) 분위수 = -τ_k |
| D_est | `--est_data` | `medqa_train` (10,178 중 10,155 사용) | 턴마다 12명을 뽑아 후보 질문에 자기 기록으로 답하게 한다 (temperature 0.5) → 예측 집합 크기로 엔트로피 상한 추정 |

- 한 케이스: `context[0]` + question + 선택지 → 매 턴 사후확률 P(Y | 기록) → 상한이 가장 작은 질문 → 테스트 환자가 `--answer_type`(기본 `mean_tf`) 형식으로 답 → 후보가 떨어지거나 `--max_turn`(10) 이면 끝. 최종 답 = 마지막 사후확률의 argmax.
- 확률은 VoA 의 `logit` 방식과 같은 프롬프트(`cip_predictor_*` + prefill)·같은 계산이라, predictor(`--model`)는 로컬 모델만 된다. 환자(`--patient_model`)는 API 모델도 된다.
- τ 는 test 앞에서 한 번 구해 `results/cip_thresholds/` 에 두고 다시 쓴다. 파일에 표본별 P(정답)도 저장하므로 다른 alpha 의 τ 는 모델 호출 없이 나온다. `--quantile cip`(공식 코드의 `np.quantile(scores, 1-alpha, 'higher')`) 와 `conformal`(⌈(n+1)(1-alpha)⌉ 번째 값, Angelopoulos & Bates)은 (1-alpha)·n 이 정수이면 같은 값이다.
- 공식 코드와 다르게 한 곳: 환자 응답이 3인칭 사실 문장이 아니라 VoA 의 Yes/No 형식 (기록에도 질문을 함께 적는다), est 온도 0.5 (공식 0.7), 보정 기록이 항상 k 개 (공식 코드는 문장 수가 k 보다 적은 케이스에서 기록이 짧아진다), est / cal / test 가 서로 다른 파일.
- `medqa_train.jsonl` 은 4지선다판(`US/4_options`)의 선택지를 쓴다 (dev / test convo 와 같은 A~D). 원본 5지선다는 `python make_medqa_train.py --n_options 5` → `medqa_train_5options.jsonl`.
- 비용: `medqa_test` 전체에서 est 환자 응답 생성이 약 83만 번(케이스당 평균 655번), 사후확률 계산도 같은 수다. `--est_resample case --reuse_query_answers` 는 약 15만 번(케이스당 115번)으로 줄지만 est 환자를 턴마다 새로 뽑는 원본과 달라진다.

결과 (`results/<모델>/cip/cip_<data>_<answer_type>_a<alpha>_e<est 수>_t<max_turn>_<model>_<시각>/`): `summary.json` 에 VoA 와 같은 이름의 지표(`accuracy`, `mean_turns`, `mean_yes` / `mean_no` / `mean_not_recorded` 등)와 C-IP 지표가 있다.

| 지표 | 뜻 |
|---|---|
| `accuracy_at_turn` | 질문 k 개 뒤의 정답률 (k = 0..max_turn. 먼저 끝난 케이스는 마지막 예측을 이어 씀) |
| `coverage_at_turn`, `mean_set_size_at_turn`, `singleton_rate_at_turn` | 길이 k 기록에서 예측 집합 {y : P(y) >= τ_k} 가 정답을 포함한 비율(목표 1-alpha), 평균 크기, 크기 1 비율 |
| `ip_agreement` | 같은 est 표본의 경험적 엔트로피(IP)로 골랐어도 같은 질문이었던 비율 |
| `tie_rate` | 후보가 둘 이상인 선택 중 상한 최솟값이 동률이던 비율 (동률이면 목록의 앞 질문이 뽑힌다) |
| `thresholds` | 쓴 τ_k (k = 0..max_turn) |
