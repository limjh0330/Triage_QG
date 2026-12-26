"""medqa_dev_convo 형식(JSONL) 로더.

한 줄 = {id, question, context[list], options{A..}, answer, answer_idx, atomic_facts[list], ...}
ProMed no_train_demo 와 같은 규칙으로 정규화한다:
  * 초기 정보(의사가 처음부터 아는 것) = context[0] + question
  * 환자가 답할 때 보는 정보 = facts_old + atomic_facts (앞의 "1. " 번호 제거, 같은 문장은 한 번만)
  * facts_old 가 없는 데이터(MediQ, triage 등)는 facts_old 자리에 atomic_facts(facts) 를 쓴다
    (환자의 기본 정보원이 facts_old 라서, 비어 있으면 환자가 아무것도 모르는 상태가 된다)
  * atomic_facts 도 없는 데이터(medqa_train)는 context[1:] 의 문장을 사실로 쓴다

--data 에는 경로 대신 아래 DATASETS 의 짧은 이름을 써도 된다.  python medqa_data.py  로 목록을 본다.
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

# --data 에 쓸 수 있는 짧은 이름 → DATA_ROOT 기준 상대 경로
DATASETS = {
    "sample8":       "clean/medqa_dev_convo_sample8.jsonl",      # MedQA dev 8건 (빠른 점검용)
    "medqa_dev":     "medqa_dev_convo.jsonl",                    # MedQA dev 전체 (1272)
    "medqa_dig":     "medqa_dev_convo_dig.jsonl",                # MedQA dev 중 진단 문항 (198)
    "medqa_test":     "medqa_test_convo.jsonl",                # MedQA test 전체 (1273)
    "medqa_train":   "medqa_train.jsonl",                        # MedQA train (10178, make_medqa_train.py 로 생성. atomic_facts 없음)
    "mediq_dev":     "MediQ/all_dev_good.jsonl",                 # MediQ dev (1272)
    "mediq_test":    "MediQ/medqa_test_convo(mediQ).jsonl",      # MediQ test (1273)
    "triage_test":   "clean/triageagent_test_atomic_data.jsonl", # TriageAgent test (ESI, 77)
    "triage_train":  "clean/triageagent_train_atomic_data.jsonl",
    "triage_all":    "clean/triageagent_atomic_data.jsonl",
    "mietic":        "clean/mietic_atomic_data.jsonl",           # MIETIC (ESI, 134)
    "mimic":         "clean/mimic_atomic_data.jsonl",            # MIMIC-IV ED (ESI, 약 42만 건 → --limit 권장)
}

_NUM = re.compile(r"^\s*\d+\s*[.)]\s*")


def resolve_data_path(path: Optional[str] = None) -> Path:
    """--data 값을 실제 파일 경로로 바꾼다.

    DATASETS 의 짧은 이름이면 그 경로로 바꾸고, 절대 경로는 그대로 쓰고, 상대 경로는 DATA_ROOT(Triage-QG/dataset)
    기준으로 먼저 찾은 뒤 없으면 현재 작업 폴더 기준으로 찾는다."""
    path = DATASETS.get(path or "", path)
    p = Path(path or DEFAULT_DATA).expanduser()
    if p.is_absolute():
        tried = [p]
    else:
        tried = [DATA_ROOT / p, Path.cwd() / p]
    for t in tried:
        if t.is_file():
            return t.resolve()
    raise FileNotFoundError("데이터 파일을 찾지 못했습니다: " + " , ".join(str(t) for t in tried)
                            + f"  (짧은 이름: {', '.join(DATASETS)})")


def data_tag(path: Optional[str] = None) -> str:
    """결과 폴더 이름에 쓸 데이터 이름. 짧은 이름이면 그대로, 경로면 파일 이름(확장자 제외).
    '/' 나 괄호처럼 폴더 이름에 곤란한 문자는 '_' 로 바꾼다 (예전에는 'voa_clean/...' 처럼 폴더가 중첩됐다)."""
    path = path or DEFAULT_DATA
    name = path if path in DATASETS else Path(path).stem
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "data"


def folder_tag(name: Optional[str]) -> str:
    """결과 폴더(모델별 폴더) 이름에 쓸 수 있게 정리한 이름. '/' 처럼 곤란한 문자는 '_' 로 바꾼다."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name or "").strip("_") or "model"


def normalize_record(r: dict) -> dict:
    ctx = r.get("context") or []
    if isinstance(ctx, str):
        ctx = [ctx]
    facts = r.get("atomic_facts") or r.get("facts") or ctx[1:]
    facts = [_NUM.sub("", f).strip() for f in facts if str(f).strip()]
    facts_old = [_NUM.sub("", f).strip() for f in (r.get("facts_old") or []) if str(f).strip()] or list(facts)
    options = dict(r["options"])
    answer_idx = r["answer_idx"]
    return {
        "id": r.get("id"),
        "question": r.get("question") or r.get("atomic_question") or "What is the most likely diagnosis?",
        "initial_info": (ctx[0] if ctx else "").strip(),
        "context": [str(x).strip() for x in ctx if str(x).strip()],      # 원문 문장 전체 (run_cip_medqa.py 의 보정 기록)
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


if __name__ == "__main__":                                  # 짧은 이름 목록과 파일 존재 여부
    for k, v in DATASETS.items():
        f = DATA_ROOT / v
        n = sum(1 for line in open(f, encoding="utf-8") if line.strip()) if f.is_file() else None
        print(f"{k:<14} {v:<45} {'없음' if n is None else f'{n}건'}")
