"""대화 진행. 두 가지 흐름을 ``--flow`` 로 고른다.

original (기본) : 원본 ``src/uot/method.py`` 의 get_guesser_response / get_examiner_response / converse 와 같은 흐름

    converse()
     └─ 후보가 1개 남으면            → 질문하지 않고 그 후보를 정답으로 결정하고 끝낸다 (정답이면 성공, 아니면 실패)
    get_guesser_response()
     ├─ 후보가 2개 남으면            → 두 후보를 가르는 질문 1개를 만들어 묻는다 (tiebreak, 아래 설명)
     ├─ ques_id < 0.6 * max_turn     → 원본 select(task, node)
     │                                   expand() 로 L 층 트리 생성 → node.find_children_sep() 후보 중 reward 최대
     └─ 그 외 (또는 select 가 None)  → LLM 이 남은 후보를 보고 진단을 직접 묻는 질문을 만든다

    tiebreak 은 원본에 없는 단계다. 원본은 후보가 2개면 진단을 하나씩 직접 물어 examiner 가 맞는지 알려 주지만,
    여기서는 그 대신 환자 기록으로 답할 수 있는 질문을 하나 더 묻고 그 응답으로 후보를 하나로 줄인다.
    마지막 턴에는 응답으로 후보가 안 줄면 답을 못 내고 끝나므로 원본대로 직접 묻는다. ``--no_tiebreak`` 로 끈다.

    후보 1개를 정답으로 결정하는 것도 원본과 다르다. 원본은 "Are you experiencing X?" 로 한 턴을 써서 묻고,
    틀리면 후보 목록 없이 다른 진단을 계속 묻는다.

medqa : Ω 가 1개가 되거나 max_turn 에 닿을 때까지 UoT 로 질문하고(후보 2개면 tiebreak), 끝에 답을 정한다
        → converse_medqa().  Ω 가 1개면 그 선택지, 2개 이상 남았으면 VoA 최종 답과 같은 방식으로 지금까지의 대화를 보고
        Ω 안에서 하나를 고른다 (final_answer)
"""
from __future__ import annotations

import medqa_prompts as P
import uot_bridge as B
import voa_method as V

U = B.U
UOT_PHASE = 0.6               # 원본: ques_id < int(max_turn * 0.6) 일 때만 UoT
RENEW_PHASE = 0.3             # 원본: count <= int(max_turn * 0.3) 일 때만 open set renew
EXPECTED_ACTION_TOKENS = 50   # 원본 run.py 기본값: 이보다 긴 응답은 질문만 추출


# ---------------------------------------------------------------------- 환자 (원본 examiner)
def get_examiner_response(task, question: str, from_record: bool) -> str:
    """기록으로 답하는 질문(uot, tiebreak)은 환자 기록만 보고 Yes/No 로 시작해 답한다.
    진단을 직접 묻는 질문(guess)은 정답 여부만 확인한다."""
    c = task.case
    if not from_record:
        prompt = P.target_check_prompt.format(item=c["answer"], question=question)
        return task.patient_llm.chat([{"role": "user", "content": prompt}], max_tokens=60,
                                     tag="target_check").strip() or "No."
    facts = "\n".join(f"- {f}" for f in task.patient_facts())
    tf = task.answer_type == "tf"
    system = (P.simulator_prologue_tf.format(facts=facts) if tf
              else P.simulator_prologue.format(facts=facts, no_info_reply=P.NO_INFO_REPLY))
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    ans = task.patient_llm.chat(msgs, max_tokens=300, tag="patient").strip()
    if ans and B.answer_label(ans, task.answer_type) == "other":       # Yes/No 로 시작하지 않으면 한 번 더 요청
        msgs += [{"role": "assistant", "content": ans}, {"role": "user", "content": P.patient_format_reminder}]
        ans = task.patient_llm.chat(msgs, max_tokens=300, tag="patient").strip() or ans
    return ans or ("No." if tf else P.NO_INFO_REPLY)


# ---------------------------------------------------------------------- 의사 (원본 guesser)
def _ask_diagnosis(task, instruction: str, items) -> str:
    """의사 대화 내역 뒤에 지시문을 붙여 진단 질문을 받는다. 길면 질문만 추출한다 (원본 simplify_rsp)."""
    rsp = task.llm.chat(task.guesser_messages(instruction), max_tokens=100, tag="guess",
                        meta={"items": list(items), "asked": [q for q, _ in task.history]}).strip()
    if len(rsp.split(" ")) > EXPECTED_ACTION_TOKENS:
        rsp = task.llm.chat([{"role": "user", "content": P.extract_q_prompt.format(rsp=rsp)}],
                            max_tokens=EXPECTED_ACTION_TOKENS, tag="extract", meta={"rsp": rsp}).strip()
    return rsp


def _select(task, node):
    """원본 select(): expand → 후보 노드 중 UoTNode.reward 최대. 이미 물어본 질문은 후보에서 뺀다.
    반환: (노드, reward 표). 트리를 만들지 못했거나 남은 후보가 없으면 (None, [])."""
    with B.quiet(task):
        if U.select(task, node) is None:
            return None, []
        asked = [q for q, _ in task.history]
        cands = [c for c in node.find_children_sep() or [] if not B._was_asked(c.question, asked)]
        if cands:
            n = max(cands, key=lambda c: c.reward)         # 물어본 질문이 없으면 U.select 와 같은 노드
            return n, B.reward_table(node, n)
    return None, []


def get_guesser_response(task, ques_id: int, node):
    """다음 질문을 정한다. 반환: (질문, 종류, 후보별 reward 표).  종류 = uot | tiebreak | guess

    후보가 1개인 경우는 converse() 가 먼저 처리하므로 여기로 오지 않는다."""
    if len(node.items) == 2 and task.tiebreak and ques_id < task.max_turn:
        n, table = B.tiebreak_question(task, node)         # 두 후보를 가르는 질문
        if n:
            return n.question, "tiebreak", table

    if ques_id < int(task.max_turn * UOT_PHASE):
        n, table = _select(task, node)
        if n:
            return n.question, "uot", table

    instruction = P.targeting_prompt_set.format(item_list_str=", ".join(node.items))
    return _ask_diagnosis(task, instruction, node.items), "guess", []


# ---------------------------------------------------------------------- 공통
def _first_node(task, case, log):
    """시작 후보 (원본 handle_self_repo)."""
    options = list(case["options"].values())
    with B.quiet(task):
        if task.candidate_mode == "open":
            task.root = U.UoTNode("ROOT", True, [], None, task.guesser_model)
            node = task.root.handle_self_repo(task, task.doctor_info())
        else:
            task.root = U.UoTNode("ROOT", True, options, None, task.guesser_model)
            node = task.root.handle_self_repo(task, task.doctor_info())
            if not node.items:
                task.notes.append("초기 정보 분류가 후보를 모두 제외 → 전체 후보로 시작")
                task.root = U.UoTNode("ROOT", True, options, None, task.guesser_model)
                node = task.root
    log(f"  Ω0 ({len(node.items)}): {list(node.items)}")
    return node


def _maybe_renew(task, node, count, log):
    """원본 converse() 의 open set renew 조건."""
    if (task.open_set_size > 0 and count <= int(task.max_turn * RENEW_PHASE)
            and len(node.items) < task.size_to_renew):
        with B.quiet(task):
            node = U.renew_node_to_root(task, node, task.guesser_messages())
        log(f"      Ω renew ({len(node.items)}): {list(node.items)}")
    return node


def _log_turn(log, turn: dict) -> None:
    log(f"  [{turn['turn']}] ({turn['type']}) Q: {turn['question']}")
    for r in turn["candidates"]:
        ra = [l["accumulated_reward"] for l in r["leaves"]]
        log(f"        {'*' if r['selected'] else ' '} IG={r['ig_reward']:.3f} "
            f"Ra(leaf)={min(ra):.3f}~{max(ra):.3f} Re={r['expected_reward']:.3f} "
            f"(yes {r['expected_reward_yes']:.3f} / no {r['expected_reward_no']:.3f}) "
            f"split={len(r['yes'])}/{len(r['no'])}  {r['question']}")
    log(f"      A: {turn['answer']}" + (f"   [{turn['answer_label']}]" if turn["answer_label"] else ""))
    if turn["type"] != "guess":
        log(f"      Ω ({len(turn['omega_after'])}): {turn['omega_after']}")


def _ask_from_record(task, node, question: str, kind: str, table, turn_no: int, log):
    """기록으로 답하는 질문(uot, tiebreak)을 묻고 응답으로 Ω 를 줄인다. 반환: (새 노드, 턴 기록)."""
    answer = get_examiner_response(task, question, True)
    omega_before = list(node.items)
    label = B.answer_label(answer, task.answer_type)
    node = B.apply_answer(task, node, question, answer)
    task.history.append((question, answer))
    turn = {"turn": turn_no, "type": kind, "question": question, "answer": answer, "answer_label": label,
            "omega_before": omega_before, "omega_after": list(node.items), "candidates": table}
    _log_turn(log, turn)
    return node, turn


def _common_record(task, case, omega_init, node, turns) -> dict:
    labels = [t["answer_label"] for t in turns]
    return {
        "id": case["id"], "flow": task.flow, "target": case["answer"], "answer_idx": case["answer_idx"],
        "options": case["options"], "doctor_initial_info": task.doctor_info(), "answer_type": task.answer_type,
        "include_not_record": task.include_not_record,
        "omega_init": omega_init, "omega_final": list(node.items),
        "gold_in_omega_final": any(B.canon(i, [case["answer"]]) for i in node.items),
        "turns": turns,
        "n_uot_questions": sum(t["type"] == "uot" for t in turns),
        "n_tiebreak_questions": sum(t["type"] == "tiebreak" for t in turns),
        "n_yes": labels.count("yes"), "n_no": labels.count("no"), "n_not_recorded": labels.count("not_recorded"),
        "notes": list(task.notes),
        "llm_calls": task.llm.case_calls + (task.patient_llm.case_calls if task.patient_llm is not task.llm else 0),
    }


# ---------------------------------------------------------------------- flow = original
def _is_correct(task, diagnosis: str) -> bool:
    """결정한 진단이 정답인지. 선택지 이름이면 코드로 비교하고, 선택지에 없는 이름(open 모드)이면
    진단 질문과 같은 방식(target_check_prompt)으로 확인한다."""
    c = task.case
    option = B.canon(diagnosis, list(c["options"].values()))
    if option is not None:
        return option == c["answer"]
    answer = get_examiner_response(task, P.target_question.format(target=diagnosis), False)
    return P.SUCCESS_MARK in answer.lower()


def converse(task, case: dict, log) -> dict:
    task.start_case(case)
    node = _first_node(task, case, log)
    omega_init = list(node.items)

    turns, count, state, final, decided_by = [], 0, -1, None, None
    while True:
        if len(node.items) == 1:                           # 후보가 1개 → 그 후보를 정답으로 결정 (질문 없음)
            final, decided_by = node.items[0], "single_candidate"
            state = 1 if _is_correct(task, final) else -1
            log(f"  → 후보 1개: '{final}' 를 정답으로 결정 ({'정답' if state == 1 else '오답'})")
            break
        if count >= task.max_turn:
            break
        question, kind, table = get_guesser_response(task, count + 1, node)
        if kind == "guess":                                # 진단을 직접 묻는 질문: 정답 여부만 확인
            answer = get_examiner_response(task, question, False)
            task.history.append((question, answer))
            turn = {"turn": count + 1, "type": kind, "question": question, "answer": answer,
                    "answer_label": None, "omega_before": list(node.items), "omega_after": list(node.items),
                    "candidates": []}
            _log_turn(log, turn)
            if P.SUCCESS_MARK in answer.lower():
                turns.append(turn)
                state, final, decided_by = 1, question, "guess"
                break
        else:                                              # uot / tiebreak: 환자 기록으로 답하고 Ω 축소
            node, turn = _ask_from_record(task, node, question, kind, table, count + 1, log)
        turns.append(turn)
        count += 1
        if count < task.max_turn:
            node = _maybe_renew(task, node, count, log)

    guesses = [t for t in turns if t["type"] == "guess"]
    rec = _common_record(task, case, omega_init, node, turns)
    rec.update({
        "state": state, "turn": count,                     # 원본과 같은 정의: 성공 시 그 전까지의 턴 수
        "final_answer": final, "decided_by": decided_by,   # single_candidate | guess | None(답을 못 냄)
        "n_guesses": len(guesses),
        "first_guess_correct": bool(guesses) and P.SUCCESS_MARK in guesses[0]["answer"].lower(),
    })
    log(f"  state={'success' if state == 1 else 'fail'}  turn={count}  decided_by={decided_by}  "
        f"uot={rec['n_uot_questions']} tiebreak={rec['n_tiebreak_questions']} guess={rec['n_guesses']}  "
        f"target={case['answer']}")
    return rec


# ---------------------------------------------------------------------- flow = medqa
FINAL_TOP_LOGPROBS = 5        # API 모델의 logprob 방식에서 읽는 후보 토큰 수 (run_voa_medqa.py --top_logprobs 기본값)


class _VoAAnswerer:
    """voa_method.answer_confidence 에 VoATask 대신 넘기는 설정 묶음. 선택지를 letters 로 좁힌 케이스를 쓴다.

    확률 계산 방식은 run_voa_medqa.py --confidence_mode auto 와 같다 (task.final_mode)
      로컬 모델 : logit   — C-IP 방식. 다음 토큰 logit 중 선택지 글자 토큰만 골라 softmax
      API 모델  : logprob — 답 글자 토큰의 top_logprobs. 모델이 logprobs 를 거부하면 verbalized 로 바꾼다"""
    question_type, confidence_metric, close = "close", "max_prob", True

    def __init__(self, task, letters):
        c = task.case
        self.case = {**c, "options": {k: c["options"][k] for k in letters}}
        self.sub_answer_llm = task.llm
        self.confidence_mode = task.final_mode
        self.auto_fallback = task.final_mode == "logprob"
        self.top_logprobs = FINAL_TOP_LOGPROBS
        self.fallback_reason = None
        self.notes = task.notes
        self._conf_cache = {}

    @property
    def letters(self):
        return list(self.case["options"].keys())

    def options_str(self):
        return "\n".join(f"{k}. {v}" for k, v in self.case["options"].items())


def final_answer(task, letters):
    """지금까지의 대화를 보고 letters 중 하나를 고른다. VoA 의 최종 답(sub_answer_llm 의 예상 정답)과 같은 방식.

    정보 = 초기 정보(context[0]) + 질문/응답. 기록에 없다는 응답(not_recorded)의 질문은 VoA 기본처럼 넣지 않고,
    --include_not_record 이면 VoA --include_not_record 처럼 그 응답('not in my record')도 그대로 넣는다.
    선택지별 확률에서 가장 큰 글자를 고른다. 확률을 읽지 못하면 VoA 처럼 균등 분포 → 첫 글자 (notes 에 남는다).
    반환: (글자, {"mode": 계산 방식, "probs": {글자: 확률}})"""
    info = [(q, a) for q, a in task.history
            if task.include_not_record or B.answer_label(a, task.answer_type) != "not_recorded"]
    answerer = _VoAAnswerer(task, letters)
    conf = V.answer_confidence(answerer, info)
    task.final_mode = answerer.confidence_mode             # logprobs 를 거부해 verbalized 로 바뀌면 다음 케이스부터 그대로
    return conf["pred"], {"mode": conf["mode"], "probs": {k: round(float(v), 4) for k, v in conf["probs"].items()}}


def _fmt_probs(f) -> str:
    return f"{f['mode']} " + "{" + ", ".join(f"{k}: {v:.2f}" for k, v in f["probs"].items()) + "}"


def converse_medqa(task, case: dict, log) -> dict:
    """Ω 가 1개가 되거나 max_turn 에 닿을 때까지 질문한다 → 마지막에 선택지 글자로 한 번 답한다.
    질문 생성·선택은 원본 UoT 의 것만 쓴다 (generate_prompt 생성, UoTNode.reward 최대 선택).

    후보 3개 이상 : 원본 select().                                질문을 못 내면 stop=no_question
    후보 2개      : tiebreak_question (원본 select 의 첫 층과 같음). 질문을 못 내면 stop=omega_two (--no_tiebreak 이면 바로)
    응답으로 후보가 안 줄면(not_recorded 등) 다음 턴에 다른 질문을 만든다."""
    task.start_case(case)
    node = _first_node(task, case, log)
    omega_init = list(node.items)
    letters = list(case["options"].keys())
    opt_texts = [case["options"][k] for k in letters]

    turns, count, stop = [], 0, "max_turn"
    while count < task.max_turn:
        if len(node.items) <= 1:
            stop = "omega_single" if node.items else "omega_empty"
            break
        if node.is_terminal:                               # 후보 2개
            (n, table), kind = (B.tiebreak_question(task, node) if task.tiebreak else (None, [])), "tiebreak"
        else:
            (n, table), kind = _select(task, node), "uot"
        if n is None:                                      # 원본 생성으로 쓸 수 있는 질문을 얻지 못함
            stop = "omega_two" if node.is_terminal else "no_question"
            break
        node, turn = _ask_from_record(task, node, n.question, kind, table, count + 1, log)
        turns.append(turn)
        count += 1
        node = _maybe_renew(task, node, count, log)
    if stop == "max_turn" and len(node.items) == 1:
        stop = "omega_single"

    omega_letters = sorted({k for k in letters
                            if any(B.canon(i, opt_texts) == case["options"][k] for i in node.items)})
    pred_dialogue, final_dialogue = final_answer(task, letters)   # 대화만 보고 전체 선택지에서 선택
    final = None
    if task.candidate_mode == "open":
        pred, source, final = pred_dialogue, "llm_all_options", final_dialogue
    elif len(omega_letters) == 1:
        pred, source = omega_letters[0], "uot_single"      # UoT 가 하나로 좁힘
    else:                                                  # Ω 가 2개 이상 남음 → 대화를 보고 Ω 안에서 하나를 고른다
        pred, final = final_answer(task, omega_letters or letters)
        source = "llm_within_omega" if omega_letters else "llm_all_options"
    gold = case["answer_idx"]
    rec = _common_record(task, case, omega_init, node, turns)
    rec.update({
        "n_questions": count, "stop_reason": stop,
        "prediction": pred, "prediction_source": source, "correct": pred == gold,
        "final_answer_mode": final["mode"] if final else None,      # logit | logprob | verbalized (uot_single 이면 None)
        "final_probs": final["probs"] if final else None,           # 고른 범위(Ω 또는 전체 선택지) 안의 선택지별 확률
        "prediction_dialogue_only": pred_dialogue, "correct_dialogue_only": pred_dialogue == gold,
        "dialogue_only_probs": final_dialogue["probs"],
    })
    log(f"  stop={stop}  pred={pred} ({source}{', ' + _fmt_probs(final) if final else ''})  "
        f"dialogue_only={pred_dialogue}  gold={gold}  {'O' if rec['correct'] else 'X'}")
    return rec
