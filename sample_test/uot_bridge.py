"""원본 UoT 코드(src/uot/uot.py)와 MedQA 데이터셋을 잇는 층.

원본에서 그대로 쓰는 것 : UoTNode (idiv_reward / accumulated_reward / expected_reward / reward),
                          select, expand, handle_self_repo, handle_free_answer, renew_node_to_root
여기서 바꿔 끼우는 것   : LLM 입출력 4개 함수 (원본 src/uot/chat_utils.py 의
                          ques_and_cls_given_items / cls_given_repo / initialize_open_set / renew_open_set).
                          원본은 gpt-3.5/4 전용 호출 + 형식이 어긋나면 무한 재시도 + eval() 이라
                          이 데이터셋용 프롬프트(medqa_prompts.py)와 재시도 횟수가 정해진 파서로 대체했다.
"""
from __future__ import annotations

import ast
import contextlib
import difflib
import io
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import medqa_prompts as P

HERE = Path(__file__).resolve().parent
PARSE_RETRIES = 2


def _find_uot_src() -> Path:
    """원본 uot 패키지가 들어 있는 src 폴더(…/UoT-main/src)를 찾는다.

    sample_test 는 Triage-QG 바로 아래에 있고 원본은 Triage-QG/UoT-main 에 있다.
    다른 위치에 두었다면 환경변수 UOT_SRC 로 src 폴더를 지정한다."""
    env = os.getenv("UOT_SRC")
    tried = ([Path(env).expanduser()] if env else []) + [
        HERE / ".." / "UoT-main" / "src",        # Triage-QG/sample_test  (현재 위치)
        HERE / ".." / "src",                      # UoT-main/sample_test   (예전 위치)
    ]
    for t in tried:
        if (t / "uot" / "uot.py").is_file():
            return t.resolve()
    raise ImportError("원본 UoT 코드(uot/uot.py)를 찾지 못했습니다. 찾아본 위치: "
                      + " , ".join(str(t.resolve()) for t in tried)
                      + "  → 환경변수 UOT_SRC 에 UoT-main/src 경로를 지정하세요.")


UOT_SRC = _find_uot_src()

# ---- 원본 uot 패키지 import (원본 models.py 가 import 시점에 키를 읽어 클라이언트를 만들지 않도록 잠시 숨김)
_KEYS = ["OPENAI_API_KEY", "COHERE_API_KEY", "GOOGLE_API_KEY", "CLAUDE2_API_KEY", "ANTHROPIC_API_KEY",
         "TOGETHER_API_KEY", "MISTRAL_API_KEY"]
_saved = {k: os.environ.pop(k) for k in _KEYS if k in os.environ}
sys.path.insert(0, str(UOT_SRC))
try:
    with contextlib.redirect_stdout(io.StringIO()):
        import uot.uot as U                      # noqa: E402
finally:
    os.environ.update(_saved)


# ====================================================================== task
class MedQAUoTTask:
    """원본 Task 객체(MDTask) 자리에 들어가는 설정 묶음 + 현재 케이스 상태."""

    def __init__(self, args, llm, patient_llm, debug_fh=None):
        self.llm = llm
        self.patient_llm = patient_llm
        self.guesser_model = llm.model
        self.debug_fh = debug_fh
        # UoT 하이퍼파라미터 (원본 run.py 와 같은 이름)
        self.n_extend_layers = args.n_extend_layers
        self.n_potential_actions = args.n_potential_actions
        self.n_pruned_nodes = args.n_pruned_nodes
        self.max_turn = args.max_turn
        self.flow = args.flow                            # original | medqa
        self.tiebreak = not args.no_tiebreak             # 후보 2개일 때 가르는 질문 1개
        # 후보 집합
        self.candidate_mode = args.candidate_mode
        self.open_set_size = args.open_set_size if args.candidate_mode == "open" else -1
        self.size_to_renew = args.size_to_renew
        # 환자 / 의사 초기 정보
        self.answer_type = args.answer_type              # tf: yes/no | mean_tf: yes/no/not_recorded
        # --include_not_record: medqa 최종 답의 정보에 not_recorded 질문/응답도 넣는다 (Ω 축소에는 쓰지 않음)
        self.include_not_record = bool(getattr(args, "include_not_record", False))
        self.patient_sources = list(args.patient_sources)
        self.question_in_initial = not args.no_question_in_initial
        # medqa 흐름의 최종 답 계산 방식 (run_voa_medqa.py 의 기본 confidence_mode 와 같고, logprobs 거부 시 verbalized 로 바꿈). 전체 logit 을 읽을 수 있는
        # 로컬 모델은 logit, 아니면 logprob (거부되면 method.final_answer 가 verbalized 로 바꾼다)
        self.final_mode = "logit" if hasattr(llm, "class_token_probs") else "logprob"
        # --candidate_mode open 의 턴별 확률: 선택지 없이 생성한 답(명칭/값)의 토큰 확률. API 가 logprobs 를 거부하면
        # verbalized 로 바꾼다. 로컬 모델은 문자열 확률(teacher forcing, method._forced_scores)도 함께 구한다
        self.open_mode = "logprob"
        # 턴 0 과 매 턴 응답 뒤에, 그 턴의 후보군 Ω 기준 정답 확률을 구한다 (method.record_turn_prob, 평가용)
        self.turn_probs = not getattr(args, "no_turn_probs", False)
        # 케이스 상태
        self.root = None
        self.case: Optional[dict] = None
        self.history: List[Tuple[str, str]] = []         # 실제로 주고받은 (질문, 응답)
        self.guess_idx: set = set()                      # history 중 guess 질문(정답과 대조해 답함)의 위치. 답 계산 정보에서 뺀다
        self.answer_cache: Dict[tuple, tuple] = {}       # method.final_answer: (선택지 범위, 정보) → 결과
        self.prob_trace: List[dict] = []                 # 턴별 정답 확률 (턴 0 = 초기 정보)
        self.turn_prob_calls = 0                         # 턴별 확률에 쓴 LLM 호출 수
        self.notes: List[str] = []

    def start_case(self, case: dict) -> None:
        self.case = case
        self.history = []
        self.guess_idx = set()
        self.answer_cache = {}
        self.prob_trace = []
        self.turn_prob_calls = 0
        self.notes = []
        for c in {id(self.llm): self.llm, id(self.patient_llm): self.patient_llm}.values():
            c.start_case()
            if hasattr(c, "set_case"):
                c.set_case(case)

    def doctor_info(self) -> str:
        """의사가 처음부터 아는 정보: context[0] + question (--no_question_in_initial 이면 context[0] 만)."""
        c = self.case
        tmpl = P.doctor_info if (self.question_in_initial and c.get("question")) else P.doctor_info_no_question
        return tmpl.format(initial_info=c["initial_info"], question=c.get("question", ""))

    def guesser_messages(self, instruction: Optional[str] = None) -> List[Dict[str, str]]:
        """의사 쪽 대화 내역 (원본 history_g): guesser_prologue → 질문/응답 ... (+ 마지막 지시문)."""
        msgs = [{"role": "user", "content": P.guesser_prologue.format(repo=self.doctor_info())}]
        for q, a in self.history:
            msgs += [{"role": "assistant", "content": q}, {"role": "user", "content": a}]
        return with_instruction(msgs, instruction) if instruction else msgs

    def patient_facts(self) -> List[str]:
        """환자가 답할 때 보는 정보 (기본: facts_old + atomic_facts). 같은 문장은 한 번만."""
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


def with_instruction(messages: List[Dict[str, str]], instruction: str) -> List[Dict[str, str]]:
    """원본은 대화 내역 뒤에 user 지시문을 하나 더 붙인다. 마지막도 user 라서 그 메시지에 이어 붙인다."""
    msgs = [dict(m) for m in messages]
    msgs[-1]["content"] = msgs[-1]["content"].rstrip() + "\n\n" + instruction
    return msgs


class _PerThreadStdout:
    """스레드마다 print 가 갈 곳을 따로 정할 수 있는 sys.stdout 대리자 (--n_parallel).

    contextlib.redirect_stdout 은 sys.stdout 을 프로세스 전체에서 바꾸므로 여러 스레드가 동시에 quiet() 에 들어가면
    출력이 서로 섞이고, 빠져나오는 순서에 따라 메인 로그가 엉뚱한 버퍼로 가기도 한다."""

    def __init__(self, default):
        self.default = default
        self.local = threading.local()

    def _out(self):
        return getattr(self.local, "target", None) or self.default

    def write(self, s):
        return self._out().write(s)

    def flush(self):
        self._out().flush()

    def __getattr__(self, name):              # encoding, isatty 등은 원래 stdout 의 것
        return getattr(self.default, name)


def use_per_thread_stdout() -> None:
    """여러 스레드가 케이스를 동시에 진행하기 전에 한 번 부른다."""
    if not isinstance(sys.stdout, _PerThreadStdout):
        sys.stdout = _PerThreadStdout(sys.stdout)


@contextlib.contextmanager
def quiet(task: MedQAUoTTask):
    """원본 코드의 print(노드 생성 로그 등)를 디버그 파일로 돌린다."""
    target = task.debug_fh if task.debug_fh else io.StringIO()
    out = sys.stdout
    if isinstance(out, _PerThreadStdout):     # 이 스레드의 print 만 돌린다
        prev = getattr(out.local, "target", None)
        out.local.target = target
        try:
            yield
        finally:
            out.local.target = prev
    else:
        with contextlib.redirect_stdout(target):
            yield


# ====================================================================== 이름 매칭 / 파싱
def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'")
    s = re.sub(r"\([^)]*names only[^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def canon(name: str, items: List[str], cutoff: float = 0.85) -> Optional[str]:
    """LLM 이 쓴 이름을 후보 목록의 정식 이름으로 되돌린다 (없으면 None)."""
    n = _norm(name)
    if not n:
        return None
    norm_items = {_norm(i): i for i in items}
    if n in norm_items:
        return norm_items[n]
    close = difflib.get_close_matches(n, list(norm_items), n=1, cutoff=cutoff)
    return norm_items[close[0]] if close else None


def match_items(text: str, items: List[str]) -> List[str]:
    tokens = [t.strip() for t in re.split(r"[,;\n]", text) if t.strip()]
    found: List[str] = []
    unmatched = 0
    for t in tokens:
        c = canon(t, items)
        if c is None:
            unmatched += 1
        elif c not in found:
            found.append(c)
    if unmatched:                       # 이름 안에 쉼표가 있는 경우 등: 통째로 들어 있는지 확인
        ntext = " " + _norm(text) + " "
        for it in items:
            if it not in found and f" {_norm(it)} " in ntext:
                found.append(it)
    return found


def _yes_no_sections(block: str) -> Tuple[str, str]:
    yes, no, state = [], [], None
    for line in block.splitlines():
        s = line.strip().strip("*").strip()
        if not s:
            continue
        if s.lower().startswith("count of"):
            state = None
            continue
        m = re.match(r"^[-•\s]*\**\s*(yes|no)\s*\**\s*:\s*(.*)$", s, re.I)
        if m:
            state = m.group(1).lower()
            (yes if state == "yes" else no).append(m.group(2))
        elif state == "yes":
            yes.append(s)
        elif state == "no":
            no.append(s)
    return "\n".join(yes), "\n".join(no)


def _question_blocks(rsp: str, numbered: bool = True) -> List[Tuple[str, str, str]]:
    """'Question i: ... / YES: ... / NO: ...' 블록 → [(질문, YES 부분, NO 부분)]. numbered=False 면 'Question:' 도 받는다."""
    num = r"\s*\d+" if numbered else r"\s*\d*"
    marks = list(re.finditer(rf"(?im)^[\s#*]*Question{num}\s*[:.)]\**\s*", rsp))
    out = []
    for i, m in enumerate(marks):
        block = rsp[m.end(): marks[i + 1].start() if i + 1 < len(marks) else len(rsp)]
        lines = block.strip().splitlines()
        if lines:
            out.append((lines[0].strip().strip("*").strip(), *_yes_no_sections("\n".join(lines[1:]))))
    return out


def _was_asked(question: str, asked: List[str]) -> bool:
    return _norm(question) in {_norm(a) for a in asked}


def parse_generated(rsp: str, items: List[str], n: int) -> List[dict]:
    """'Question i: ... / YES: ... / NO: ...' 블록 파싱. 한쪽이 비는 질문은 버린다(원본과 동일)."""
    out, seen = [], set()
    for q, yes_txt, no_txt in _question_blocks(rsp):
        yes, no = match_items(yes_txt, items), match_items(no_txt, items)
        if not q or q in seen or not yes or not no:
            continue
        seen.add(q)
        out.append({"question": q, "items_yes": yes, "items_no": no})
        if len(out) >= n:
            break
    return out


def parse_list(rsp: str) -> List[str]:
    """open set 응답('["diagnosis1", "diagnosis2", ...]') → 이름 목록 (initialize_open_set / renew_open_set)."""
    m = re.search(r"\[.*\]", rsp, re.S)
    vals = None
    if m:
        for loader in (json.loads, ast.literal_eval):        # 원본의 eval() 대신 안전한 파서
            try:
                vals = loader(m.group(0))
                break
            except Exception:                                # noqa: BLE001
                continue
    if not isinstance(vals, (list, tuple, set)):
        vals = [re.sub(r"^\s*(?:\d+[.)]|[-•*])\s*", "", l).strip(" \"'") for l in rsp.splitlines()]
    out: List[str] = []
    for v in vals:
        v = str(v).strip()
        if v and v not in out:
            out.append(v)
    return out


# ====================================================================== LLM 함수 4개 (원본 chat_utils 대체)
def _fmt_items(items: List[str]) -> str:
    return "\n".join(f"- {i}" for i in items)


def _asked_str(asked: List[str]) -> str:
    return "(The question should not be '" + "' or '".join(asked) + "')" if asked else ""


def _known_context(task) -> str:
    known = [task.doctor_info()] + [f"Doctor: {q}\nPatient: {a}" for q, a in task.history]
    return P.gen_context.format(known="\n".join(known))


def _asked_list(task, asked_ques: Optional[list]) -> List[str]:
    asked = [q for q in (asked_ques or []) if q not in ("self-report", "renew")]
    return asked + [q for q, _ in task.history if q not in asked]     # 이미 실제로 물어본 질문도 제외


def ques_and_cls_given_items(task, items: list, n, asked_ques: list = None, rest=False):
    """식 (1)(2): 후보 Ω 에 대해 질문 n 개와 각 질문의 Ω_A / Ω_N 을 한 번에 생성."""
    items = list(items)
    if len(items) <= 1 or n <= 0:
        return None
    asked = _asked_list(task, asked_ques)
    prompt = P.generate_prompt.format(items_str=_fmt_items(items), n=n, asked=_asked_str(asked),
                                      context=_known_context(task))
    for _ in range(PARSE_RETRIES + 1):
        rsp = task.llm.chat([{"role": "user", "content": prompt}], max_tokens=2000, tag="generate",
                            meta={"items": items, "n": n, "asked": asked})
        ans = [a for a in parse_generated(rsp, items, n) if not _was_asked(a["question"], asked)]
        if not ans and rsp.strip():           # 원본 format_rsp: 형식에 맞게 다시 쓰게 한 뒤 재파싱
            rsp2 = task.llm.chat([{"role": "user", "content": prompt}, {"role": "assistant", "content": rsp},
                                  {"role": "user", "content": P.format_generated_prompt.format(rsp=rsp)}],
                                 max_tokens=2000, tag="format", meta={"rsp": rsp})
            ans = [a for a in parse_generated(rsp2, items, n) if not _was_asked(a["question"], asked)]
        if ans:
            return ans
    task.notes.append("generate: 파싱 가능한 질문을 얻지 못함")
    return None


def cls_given_repo(task, items: list, repo, translate=False, self_repo=True):
    """초기 정보 또는 실제 (질문, 응답)을 보고 후보를 YES(여전히 가능) / NO 로 분류."""
    items = list(items)
    repo_txt = (P.self_repo_prompt if self_repo else P.free_answer_prompt).format(repo=repo)
    prompt = P.classify_prompt.format(item_list_str=_fmt_items(items), repo=repo_txt)
    for _ in range(PARSE_RETRIES + 1):
        rsp = task.llm.chat([{"role": "user", "content": prompt}], max_tokens=1000, tag="classify",
                            meta={"items": items, "repo": repo, "self_repo": self_repo})
        yes_txt, no_txt = _yes_no_sections(rsp)
        yes, no = match_items(yes_txt, items), match_items(no_txt, items)
        if yes or no:
            no = [i for i in no if i not in yes]
            yes += [i for i in items if i not in yes and i not in no]   # 언급 안 된 후보는 유지
            return {"items_yes": yes, "items_no": no}
    task.notes.append("classify: 파싱 실패 → 후보 유지")
    return {"items_yes": items, "items_no": []}


def initialize_open_set(task, repo=""):
    size = task.open_set_size
    prompt = P.init_open_set_prompt.format(repo=repo, size=size)
    for _ in range(PARSE_RETRIES + 1):
        rsp = task.llm.chat([{"role": "user", "content": prompt}], max_tokens=40 * size, tag="open_init",
                            meta={"size": size})
        items = parse_list(rsp)
        if len(items) >= 2:
            return items
    raise RuntimeError("open set 초기화 실패: 후보 목록을 파싱하지 못함")


def renew_open_set(task, history, items):
    """history = 의사 대화 내역(메시지 목록). 원본처럼 그 뒤에 renew 지시문을 붙여 호출한다."""
    size = task.open_set_size
    msgs = with_instruction(history, P.renew_open_set_prompt.format(size=size, item_list=str(list(items))))
    for _ in range(PARSE_RETRIES + 1):
        rsp = task.llm.chat(msgs, max_tokens=40 * size, tag="renew", meta={"size": size, "items": list(items)})
        new = parse_list(rsp)
        if len(new) >= 2:
            return new
    task.notes.append("renew: 파싱 실패 → 후보 유지")
    return list(items)


# 원본 uot.py 가 ``from uot.chat_utils import ...`` 로 가져간 이름을 위 함수로 교체
U.ques_and_cls_given_items = ques_and_cls_given_items
U.cls_given_repo = cls_given_repo
U.initialize_open_set = initialize_open_set
U.renew_open_set = renew_open_set


# ====================================================================== reward 기록 (계산은 UoTNode 가 한다)
def _leaf_rewards(y, n) -> List[dict]:
    """후보 질문 (y, n) 아래에서 UoTNode.expected_reward 가 leaf 로 취급하는 노드와 그 accumulated reward."""
    out: List[dict] = []

    def walk(v, level, path):
        kids = v.find_children_sep()
        if level == v.n_extend_layers - 1 or v.is_terminal or not kids:
            out.append({"path": path, "level": level, "n_items": len(v.items),
                        "ig_reward": round(float(v.idiv_reward), 4),
                        "accumulated_reward": round(float(
                            U.UoTNode.accumulated_reward(v, level, v.accumulation)), 4)})
            return
        for c in kids:
            walk(c, level + 1, path + [f"{c.question} -> {'YES' if c.answer else 'NO'}"])

    for v in (y, n):
        walk(v, 1, ["YES" if v.answer else "NO"])
    return out


def reward_table(node, selected) -> List[dict]:
    """select() 가 비교한 후보 질문별 값. 모두 UoTNode 의 메서드에서 읽는다.

    ig_reward            : UoTNode.idiv_reward          (IG 기반 보상)
    expected_reward_*    : UoTNode.reward               (expected reward, yes/no 노드 각각)
    leaves[].accumulated : UoTNode.accumulated_reward   (leaf 별 accumulated reward)
    """
    table = []
    for y, n in node.children:
        re_y, re_n = float(y.reward), float(n.reward)
        table.append({
            "question": y.question, "yes": list(y.items), "no": list(n.items),
            "ig_reward": round(float(y.idiv_reward), 4),
            "expected_reward": round(max(re_y, re_n), 4),
            "expected_reward_yes": round(re_y, 4), "expected_reward_no": round(re_n, 4),
            "leaves": _leaf_rewards(y, n),
            "selected": y.question == selected.question,
        })
    return table


def tiebreak_question(task: MedQAUoTTask, node):
    """후보가 2개 남았을 때 두 후보를 가르는 질문을 고른다. 반환: (yes 노드 또는 None, reward 표).

    원본 UoT 의 생성·선택만 쓴다. 원본은 후보가 2개 이하면(is_terminal) find_children 이 트리를 만들지 않아
    select() 가 None 이 되므로, select() 의 첫 층과 같은 일을 여기서 한다:
      생성 : ques_and_cls_given_items(Ω, K=n_potential_actions)  (원본 _create_children_nodes 와 같은 호출)
      선택 : 현재 노드의 후보 노드 중 UoTNode.reward 최대       (원본 select 의 max(candidates, key=reward))
    후보 2개에서는 자식이 모두 terminal 이고, parse_generated 가 YES/NO 둘 다 찬 질문만 남기므로 가능한 분할
    (1/1, 2/1, 2/2)의 reward 가 모두 1.0 이다. 그래서 사실상 처음 생성된 질문이 뽑힌다."""
    asked = [q for q, _ in task.history]

    def open_candidates():                     # find_children_sep() 은 terminal 노드에서 None 이라 children 을 직접 본다
        return [c for pair in node.children for c in pair if not _was_asked(c.question, asked)]

    with quiet(task):
        if not open_candidates():
            for a in ques_and_cls_given_items(task, node.items, task.n_potential_actions, asked) or []:
                node.children.append((U.UoTNode(a["question"], True, a["items_yes"], parent=node,
                                                model=task.guesser_model),
                                      U.UoTNode(a["question"], False, a["items_no"], parent=node,
                                                model=task.guesser_model)))
        cands = open_candidates()
        if not cands:
            return None, []
        best = max(cands, key=lambda c: c.reward)
        y = next(pair[0] for pair in node.children if pair[0].question == best.question)
        table = [r for r in reward_table(node, y) if not _was_asked(r["question"], asked)]
    return y, table


# ====================================================================== 환자 응답 반영
def is_no_info(answer: str) -> bool:
    """환자 응답이 '기록에 없음' 인지."""
    a = _norm(answer)
    return (not a) or "not in my record" in a


def answer_label(answer: str, answer_type: str) -> str:
    """환자 응답의 종류.

    tf      : yes / no                 (기록에 없는 내용도 no)
    mean_tf : yes / no / not_recorded  (기록에 없는 내용은 not_recorded → 후보를 줄이지 않음)
    어느 쪽이든 Yes/No 로 시작하지 않으면 other."""
    if is_no_info(answer):
        return "not_recorded" if answer_type == "mean_tf" else "no"
    m = re.match(r"\s*['\"]?(yes|no)\b", answer, re.I)
    return m.group(1).lower() if m else "other"


def apply_answer(task: MedQAUoTTask, node, question: str, answer: str):
    """UoT 질문에 대한 실제 응답으로 Ω 갱신 (원본 handle_free_answer).

    not_recorded 응답이거나 응답 하나로 후보가 모두 제외되면 후보를 그대로 둔다."""
    with quiet(task):
        skip = answer_label(answer, task.answer_type) == "not_recorded"
        new = None if skip else node.handle_free_answer(task, question, answer)
        if new is None or not new.items:
            if new is not None:
                task.notes.append(f"'{question}' 응답으로 후보가 모두 제외됨 → 후보 유지")
            new = U.UoTNode(question, True, list(node.items), parent=node, model=task.guesser_model, reply=answer)
            empty = U.UoTNode(question, False, [], parent=node, model=task.guesser_model, reply=answer)
            node.children.append((new, empty))
    return new
