"""API 없이 코드 경로를 점검하기 위한 가짜 LLM (``--mock``).

UoT 질문은 "Does the patient have one of: a | b?" 형태로 만들고, 환자는 정답 진단이 그 목록에 있으면 Yes,
없으면 No 로 답한다. 진단 질문은 남은 후보 중 아직 묻지 않은 첫 번째를 묻는다.

Value_of_answer (``run_voa_medqa.py --mock``) 용 태그(voa_*)도 여기에 있다 (--use_answer q_prob / sampling 포함). 의사는 같은 형태의 질문과
"... (not in record)?" 질문을 섞어 만들고, 환자는 뒤의 질문에 '기록에 없음'으로 답한다.
정답 확신도는 지금까지의 질문/응답과 모순되지 않는 선택지에 확률을 몰아 준 분포로 흉내 낸다
(close: 선택지 글자 토큰의 확률, open: 모순되지 않는 첫 선택지 이름을 답으로 내고 단어별 토큰 확률을 준다).

C-IP (``run_cip_medqa.py --mock``) 용은 맨 아래의 CIPMockLLM 이다.
"""
from __future__ import annotations

import json
import math
import re
import zlib
import threading
import time
from itertools import combinations
from typing import Dict, List, Optional

from llm_client import LogprobsUnsupported
from medqa_prompts import NO_INFO_REPLY

NO_INFO_TOKENS = re.findall(r"\s*\w+|[^\w\s]", NO_INFO_REPLY)        # "No", ",", " that", " is", ... (토큰 흉내)

NOT_IN_RECORD = "(not in record)"


def _listed(question: str) -> List[str]:
    m = re.search(r"one of:\s*(.*?)\?", question)
    return [x.strip() for x in m.group(1).split("|")] if m else []


class MockLLM:
    def __init__(self, no_logprobs: bool = False, delay: float = 0.0):
        self.model = "mock"
        self.no_logprobs = no_logprobs          # True 면 chat_logprobs 가 LogprobsUnsupported (폴백 경로 점검)
        self.delay = delay                      # 호출마다 쉬는 시간(초). API 의 응답 지연을 흉내 내 병렬 실행을 점검할 때
        self.n_calls = self.case_calls = 0
        self._lock = threading.Lock()           # 호출 수 집계 (여러 스레드가 동시에 부를 때)
        self.case: Optional[dict] = None

    def set_case(self, case: dict) -> None:
        self.case = case

    def start_case(self) -> None:
        self.case_calls = 0

    def stats(self) -> Dict[str, int]:
        return {"calls": self.n_calls, "prompt_tokens": 0, "completion_tokens": 0}

    def _count(self) -> None:
        with self._lock:
            self.n_calls += 1
            self.case_calls += 1
        if self.delay > 0:
            time.sleep(self.delay)

    def chat(self, messages, max_tokens=None, temperature=None, tag="", meta=None) -> str:
        self._count()
        return getattr(self, "_" + tag)(messages, meta or {})

    # ---- 태그별 응답
    def _generate(self, messages, meta) -> str:
        items, n, asked = sorted(meta["items"]), meta["n"], set(meta["asked"])
        out, used = [], set()
        for size in (len(items) // 2, max(1, len(items) // 2 - 1), 1):
            for off in range(len(items)):
                rot = items[off:] + items[:off]
                yes, no = rot[:size], rot[size:]
                q = "Does the patient have one of: " + " | ".join(sorted(yes)) + "?"
                if not yes or not no or q in asked or q in used:
                    continue
                used.add(q)
                out.append(f"Question {len(out) + 1}: {q}\nYES: {', '.join(yes)}\nCount of YES: {len(yes)}\n"
                           f"NO: {', '.join(no)}\nCount of NO: {len(no)}")
                if len(out) >= n:
                    return "\n".join(out)
        return "\n".join(out)

    def _format(self, messages, meta) -> str:
        return meta["rsp"]

    def _classify(self, messages, meta) -> str:
        items = meta["items"]
        if meta["self_repo"]:
            return "YES: " + ", ".join(items) + "\nNO: "
        m = re.search(r"Doctor: (.*)\nPatient: (.*)", meta["repo"])
        listed, ans = _listed(m.group(1)), m.group(2).strip().lower()
        yes = [i for i in items if (i in listed) == ans.startswith("yes")]
        return "YES: " + ", ".join(yes) + "\nNO: " + ", ".join(i for i in items if i not in yes)

    def _patient(self, messages, meta) -> str:
        if NOT_IN_RECORD in messages[-1]["content"]:
            return NO_INFO_REPLY
        return "Yes, I think so." if self.case["answer"] in _listed(messages[-1]["content"]) else "No."

    def _voa_sample_patient(self, messages, meta) -> str:
        """use_answer=sampling 의 표본 환자: 기록(system)과 질문에서 정해지는 가짜 응답 (yes / no / 기록에 없음)."""
        question = messages[-1]["content"]
        if NOT_IN_RECORD in question:
            return NO_INFO_REPLY
        pick = zlib.crc32((messages[0]["content"] + "|" + question).encode("utf-8")) % 4
        return ("Yes, I think so.", "No.", NO_INFO_REPLY, "Yes, I think so.")[pick]

    def _voa_q_prob(self, messages, meta):
        """use_answer=q_prob: 대화만 본 환자의 응답과 토큰 확률. 기록에 없는 것을 묻는 질문은 NO_INFO_REPLY,
        그 밖에는 질문이 나열한 선택지 중 지금까지의 응답과 모순되지 않는 것의 비율로 Yes 확률을 정한다."""
        question = messages[-1]["content"]
        if NOT_IN_RECORD in question:
            toks = NO_INFO_TOKENS
            positions = [{"token": toks[0], "prob": 0.9, "top": {toks[0]: 0.9, "Yes": 0.1}}]
            positions += [{"token": t, "prob": 0.98, "top": {t: 0.98, " x": 0.02}} for t in toks[1:]]
            return NO_INFO_REPLY, positions
        keep, listed = self._voa_consistent(meta.get("qa", [])), _listed(question)
        p_yes = min(0.8, max(0.1, sum(o in listed for o in keep) / max(len(keep), 1)))
        if p_yes >= 0.5:
            return "Yes, I think so.", [{"token": "Yes", "prob": p_yes, "top": {"Yes": p_yes, "No": 1 - p_yes}}]
        return "No.", [{"token": "No", "prob": 1 - p_yes, "top": {"No": 1 - p_yes, "Yes": p_yes}},
                       {"token": ".", "prob": 0.7, "top": {".": 0.7, ",": 0.3}}]

    def _target_check(self, messages, meta) -> str:
        gold = self.case["answer"]
        asked = messages[-1]["content"].split("The doctor asks:", 1)[1].split("\n", 1)[0]
        return f"You guessed it. I have {gold}." if gold in asked else "No."

    def _guess(self, messages, meta) -> str:
        guessed = [q for q in meta["asked"] if q.startswith("Are you experiencing")]
        pick = next((i for i in meta["items"] if not any(i in q for q in guessed)),
                    meta["items"][0] if meta["items"] else "flu")
        return f"Are you experiencing '{pick}'?"

    def _extract(self, messages, meta) -> str:
        return meta["rsp"]

    def _open_init(self, messages, meta) -> str:
        items = list(self.case["options"].values())
        return str(items + [f"Mock disease {i}" for i in range(1, meta["size"] - len(items) + 1)])

    def _renew(self, messages, meta) -> str:
        items = list(meta["items"])
        return str(items + [f"Mock renewed disease {i}" for i in range(1, meta["size"] - len(items) + 1)])

    # ------------------------------------------------------------------ Value_of_answer
    def _voa_consistent(self, qa) -> List[str]:
        """지금까지의 (질문, 응답)과 모순되지 않는 선택지."""
        keep = list(self.case["options"].values())
        for q, a in qa:
            listed = _listed(q)
            if listed:
                yes = a.strip().lower().startswith("yes")
                keep = [o for o in keep if (o in listed) == yes] or keep
        return keep

    def _voa_probs(self, qa) -> Dict[str, float]:
        keep = self._voa_consistent(qa)
        w = {k: (1.0 if v in keep else 0.1) for k, v in self.case["options"].items()}
        total = sum(w.values())
        return {k: v / total for k, v in w.items()}

    def chat_logprobs(self, messages, max_tokens=1, top_logprobs=20, temperature=None, tag="", meta=None):
        if self.no_logprobs:
            raise LogprobsUnsupported("mock: logprobs 미지원")
        self._count()
        if tag == "voa_q_prob":
            return self._voa_q_prob(messages, meta or {})
        qa = (meta or {}).get("qa", [])
        probs = self._voa_probs(qa)
        if tag == "voa_confidence_open":                       # 선택지 없이 답 이름을 생성: 단어마다 토큰 하나
            name, p = self._voa_consistent(qa)[0], max(probs.values())
            words = re.findall(r"\s*\S+", name)
            positions = [{"token": w, "prob": (p if i == 0 else 0.9), "top": {w: (p if i == 0 else 0.9), "x": 0.05}}
                         for i, w in enumerate(words)]
            positions.append({"token": ".", "prob": 0.99, "top": {".": 0.99}})     # 문장부호 토큰 (계산에서 빠져야 함)
            return name + ".", positions
        top = {"The": 0.001}                                   # 선택지 글자가 아닌 토큰
        for k, p in probs.items():                             # 같은 글자가 두 토큰으로 나뉜 경우
            top[k], top[" " + k] = 0.7 * p, 0.3 * p
        pred = max(probs, key=probs.get)
        return pred, [{"token": pred, "prob": top[pred], "top": top}]

    def _voa_confidence_open_verbalized(self, messages, meta) -> str:
        return json.dumps({"answer": self._voa_consistent(meta["qa"])[0],
                           "probability": round(max(self._voa_probs(meta["qa"]).values()), 4)})

    def _voa_confidence_verbalized(self, messages, meta) -> str:
        return json.dumps({k: round(v, 4) for k, v in self._voa_probs(meta["qa"]).items()})

    def _voa_generate(self, messages, meta) -> str:
        opts = self.case["options"]
        keep = self._voa_consistent(meta["known"])
        if meta["allow_answer"] and len(keep) == 1:            # 후보가 하나로 좁혀지면 '판단하기 충분'
            letter = next(k for k, v in opts.items() if v == keep[0])
            return f"ANSWER: {letter if meta['question_type'] == 'close' else keep[0]}"
        asked = set(meta["asked"])
        informative = [q for q in ("Does the patient have one of: " + " | ".join(c) + "?"
                                   for r in (1, 2) for c in combinations(sorted(opts.values()), r))
                       if q not in asked]
        out, i = [], 0
        while len(out) < meta["n"]:
            if len(out) % 3 == 1 or not informative:           # 기록에 없는 내용을 묻는 질문
                i += 1
                q = f"Is finding {i} documented {NOT_IN_RECORD}?"
                if q in asked:
                    continue
            else:
                q = informative.pop(0)
            out.append(q)
        return "\n".join(f"Question {j}: {q}" for j, q in enumerate(out, 1))

    def _voa_match(self, messages, meta) -> str:
        """자유 서술 답 → 같은 이름의 선택지 글자 (없으면 NONE)."""
        return next((k for k, v in self.case["options"].items() if v.lower() in meta["answer"].lower()), "NONE")


# ====================================================================== C-IP (run_cip_medqa.py --mock)
CIP_QUESTION_HEAD = "Is the following in the record: "


class CIPMockLLM:
    """run_cip_medqa.py 의 세 호출을 흉내 낸다 (predictor 와 환자를 한 객체가 맡는다).

    cip_convert                 사실 → 질문: "Is the following in the record: <사실>?"
    cip_answer / cip_est_answer 환자: 질문 속 사실이 자기 기록(system 프롬프트의 '- ...' 줄)에 있으면 "Yes, <사실>",
                                없으면 mean_tf 는 NO_INFO_REPLY, tf 는 "No."
    class_token_probs           프롬프트 문자열에서 정해지는 가짜 logit. 문항(질문 + 선택지)마다 '쏠리는' 선택지가 하나 있고
                                기록이 길어질수록, Yes 응답이 많을수록 그쪽으로 더 쏠린다 (정답과는 무관하다)."""

    backend = "mock"

    def __init__(self):
        self.model = "mock"
        self.n_calls = self.case_calls = 0

    def start_case(self) -> None:
        self.case_calls = 0

    def stats(self) -> Dict[str, int]:
        return {"calls": self.n_calls, "prompt_tokens": 0, "completion_tokens": 0}

    def _count(self) -> None:
        self.n_calls += 1
        self.case_calls += 1

    def chat(self, messages, max_tokens=None, temperature=None, tag="", meta=None) -> str:
        self._count()
        last = messages[-1]["content"]
        if tag == "cip_convert":
            fact = last.split("Medical fact:", 1)[1].strip()
            return f"{CIP_QUESTION_HEAD}{fact.rstrip('.')}?"
        system = messages[0]["content"]
        record = [line[2:].strip() for line in system.splitlines() if line.startswith("- ")]
        question = next(m["content"] for m in messages if m["role"] == "user")
        asked = question[len(CIP_QUESTION_HEAD):].rstrip("?").strip().lower()
        hit = next((f for f in record if f.rstrip(".").strip().lower() == asked), None)
        if hit:
            return f"Yes, {hit}"
        return NO_INFO_REPLY if NO_INFO_REPLY in system else "No."

    def class_token_probs(self, messages, prefill, classes, tag="", meta=None):
        self._count()
        user = messages[-1]["content"]
        stem = user.split("Question:", 1)[-1]                       # 질문 + 선택지 (기록과 무관한 부분)
        names = list(classes)
        favored = names[zlib.crc32(stem.encode("utf-8")) % len(names)]
        n_items = user.count("Patient's Answer:") + user.count("Patient's Fact:")
        n_yes = user.count("Patient's Answer: Yes") + user.count("Patient's Fact:")
        z = {}
        for c in names:
            noise = (zlib.crc32((user + "|" + c).encode("utf-8")) % 1000) / 1000.0    # 기록이 바뀌면 달라지는 값
            z[c] = 2.0 * noise + (0.4 + 0.15 * n_items + 0.35 * n_yes if c == favored else 0.0)
        total = sum(math.exp(v) for v in z.values())
        probs = {c: math.exp(v) / total for c, v in z.items()}
        order = sorted(names, key=lambda c: -z[c])
        return {"probs": probs, "logits": dict(z), "logprobs": {c: math.log(p * 0.98) for c, p in probs.items()},
                "ranks": {c: order.index(c) + 1 for c in names}, "mass": 0.98,
                "token_ids": {c: i for i, c in enumerate(names)}, "top_token": order[0]}
