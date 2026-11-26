"""medqa_dev_convo 형식(JSONL) 로더.

한 줄 = {id, question, context[list], options{A..}, answer, answer_idx, atomic_facts[list], ...}
ProMed no_train_demo 와 같은 규칙으로 정규화한다:
  * 초기 정보(의사가 처음부터 아는 것) = context[0] + question
  * 환자가 답할 때 보는 정보 = facts_old + atomic_facts (앞의 "1. " 번호 제거, 같은 문장은 한 번만)
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable, List, Optional

HERE = Path(__file__).resolve().parent
# 데이터는 Triage-QG/dataset 아래에서 찾는다 (sample_test 와 같은 층의 폴더). 환경변수 UOT_DATA_ROOT 로 바꿀 수 있다.
DATA_ROOT = Path(os.getenv("UOT_DATA_ROOT") or (HERE / ".." / "dataset")).resolve()
DEFAULT_DATA = "clean/medqa_dev_convo_sample8.jsonl"      # DATA_ROOT 기준 상대 경로

_NUM = re.compile(r"^\s*\d+\s*[.)]\s*")


def resolve_data_path(path: Optional[str] = None) -> Path:
    """--data 값을 실제 파일 경로로 바꾼다.

    절대 경로는 그대로 쓰고, 상대 경로는 DATA_ROOT(Triage-QG/dataset) 기준으로 먼저 찾은 뒤
    없으면 현재 작업 폴더 기준으로 찾는다."""
    p = Path(path or DEFAULT_DATA).expanduser()
    if p.is_absolute():
        tried = [p]
    else:
        tried = [DATA_ROOT / p, Path.cwd() / p]
    for t in tried:
        if t.is_file():
            return t.resolve()
    raise FileNotFoundError("데이터 파일을 찾지 못했습니다: " + " , ".join(str(t) for t in tried))


def normalize_record(r: dict) -> dict:
    ctx = r.get("context") or []
    if isinstance(ctx, str):
        ctx = [ctx]
    facts = r.get("atomic_facts") or r.get("facts") or ctx[1:]
    facts = [_NUM.sub("", f).strip() for f in facts if str(f).strip()]
    facts_old = [_NUM.sub("", f).strip() for f in (r.get("facts_old") or []) if str(f).strip()]
    options = dict(r["options"])
    answer_idx = r["answer_idx"]
    return {
        "id": r.get("id"),
        "question": r.get("question") or r.get("atomic_question") or "What is the most likely diagnosis?",
        "initial_info": (ctx[0] if ctx else "").strip(),
        "facts": facts,
        "facts_old": facts_old,
        "options": options,
        "answer_idx": answer_idx,
        "answer": options[answer_idx],
    }


def load_cases(path: Optional[str] = None, limit: Optional[int] = None,
               ids: Optional[Iterable] = None) -> List[dict]:
    p = resolve_data_path(path)
    want = {str(i) for i in ids} if ids else None
    cases = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = normalize_record(json.loads(line))
            if want is not None and str(c["id"]) not in want:
                continue
            cases.append(c)
            if limit and len(cases) >= limit:
                break
    return cases
