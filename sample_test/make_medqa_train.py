#!/usr/bin/env python
"""MedQA 원본(dataset/medQA/questions/US/train.jsonl)을 medqa_dev_convo.jsonl 과 같은 대화형 형식으로 바꾼다.

    cd Triage-QG/sample_test
    python make_medqa_train.py                 # dataset/medqa_train.jsonl (선택지 4개, dev/test convo 와 같은 A~D)
    python make_medqa_train.py --n_options 5   # dataset/medqa_train_5options.jsonl (원본 그대로 A~E)
    python make_medqa_train.py --check         # 같은 규칙으로 dev/test 원본을 나눠 medqa_*_convo.jsonl 과 얼마나 같은지 확인

출력 한 줄 = {id, question, context, context_len, options, answer, answer_idx}
  question    원본 question 의 마지막 문장 (묻는 문장)
  context     그 앞의 내용을 문장 단위로 나눈 list. context[0] 이 의사가 처음 아는 초기 정보가 된다
  context_len len(context)
  id          원본 파일의 줄 번호 (0 부터)

문장을 나누는 규칙
  * 마침표·물음표·느낌표(+ 닫는 따옴표·괄호) 뒤에 공백이 오고 다음 글자가 대문자·숫자·여는 따옴표이면 문장 경계
    (Dr. / vs. / e.g. 같은 약어 뒤는 경계가 아님. 3.5 같은 소수점은 뒤에 공백이 없어 나뉘지 않는다)
  * 줄바꿈으로 적힌 표(검사 수치 등)는 앞 문장에 ' | ' 로 붙여 한 문장으로 둔다 (medqa_dev_convo.jsonl 과 같은 표기).
    표 바로 다음 줄의 질문은 표와 떼어 낸다
  * 묻는 문장 뒤에 짧은 덧붙임(Note, 표 머리글 등)이 있으면 question 에 함께 두고, 긴 자료(환자 차트 등)가 있으면 context 로 옮긴다

선택지: US/train.jsonl 은 5지선다(A~E)이고, MediQ 의 dev / test convo 는 MedQA 4지선다판(US/4_options)에서 만들어졌다.
C-IP 는 est 환자의 사후확률을 cal 에서 보정한 τ 와 비교하므로 est / cal / test 의 선택지 수가 같아야 한다. 그래서 기본은
같은 문항의 4지선다판(US/4_options/phrases_no_exclude_train.jsonl, 줄 순서와 question 이 train.jsonl 과 같음)에서
options / answer_idx 를 가져온다. 원본 5지선다를 그대로 쓰려면 --n_options 5.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_ROOT = (HERE / ".." / "dataset").resolve()
US = DATA_ROOT / "medQA" / "questions" / "US"

ABBREV = {"dr", "mr", "mrs", "ms", "vs", "approx", "e.g", "i.e", "etc", "st", "jr", "sr", "prof", "fig", "inc",
          "a.m", "p.m", "u.s"}
_BOUNDARY = re.compile(r'([.!?]+["”’\')\]]*)\s+(?=["“‘(\[]?[A-Z0-9])')
_SPACES = re.compile(r"[ \t\r\f\v]+")
MAX_TAIL_CHARS = 200          # 묻는 문장 뒤의 덧붙임을 question 에 붙여 둘 최대 길이


def split_sentences(text: str) -> list[str]:
    out, start = [], 0
    for m in _BOUNDARY.finditer(text):
        token = text[start:m.start()].split(" ")[-1].strip('("“‘[').lower()
        if token in ABBREV:
            continue
        out.append(text[start:m.end()].strip())
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def _join_lines(block: str) -> str:
    lines = [_SPACES.sub(" ", line).strip() for line in block.split("\n")]
    return " | ".join(line for line in lines if line)


def split_question(text: str) -> tuple[list[str], str]:
    """원본 question → (context 문장 list, 묻는 문장)."""
    text = text.replace("\r\n", "\n").strip()
    lines = text.split("\n")
    asked = [i for i, line in enumerate(lines) if "?" in line]
    cut = asked[-1] if asked else len(lines) - 1      # 묻는 문장이 있는 마지막 줄 (표와 떼어 낸다)
    head, after = lines[:cut], lines[cut + 1:]
    if len(_join_lines("\n".join(after))) > MAX_TAIL_CHARS:
        head, after = head + after, []                # 질문 줄 뒤의 긴 자료(환자 차트 등)는 context 로 옮긴다
    sents = split_sentences(_join_lines("\n".join(head))) + split_sentences(_join_lines("\n".join([lines[cut]] + after)))
    if not sents:
        return [], ""
    q = len(sents) - 1
    marks = [i for i, s in enumerate(sents) if "?" in s]
    if marks and marks[-1] < q and len(" ".join(sents[marks[-1] + 1:])) <= MAX_TAIL_CHARS:
        q = marks[-1]                                 # 묻는 문장 뒤의 짧은 덧붙임은 question 에 함께 둔다
    return sents[:q], " ".join(sents[q:])


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def convert(src: Path, src4: Path | None) -> list[dict]:
    rows = load_jsonl(src)
    rows4 = load_jsonl(src4) if src4 else None
    if rows4 is not None:
        if len(rows4) != len(rows) or any(a["question"] != b["question"] for a, b in zip(rows, rows4)):
            raise SystemExit(f"4지선다 파일이 원본과 줄 단위로 맞지 않습니다: {src4}")
    out = []
    for i, r in enumerate(rows):
        opt = rows4[i] if rows4 is not None else r
        options, answer_idx = dict(opt["options"]), opt["answer_idx"]
        if options[answer_idx] != r["answer"]:
            raise SystemExit(f"줄 {i}: 정답 문구가 선택지와 다릅니다 ({options[answer_idx]!r} != {r['answer']!r})")
        context, question = split_question(r["question"])
        out.append({"id": i, "question": question, "context": context, "context_len": len(context),
                    "options": options, "answer": r["answer"], "answer_idx": answer_idx})
    return out


def check(name: str, convo: Path, orig: Path) -> None:
    """같은 규칙으로 원본을 나눈 결과와 MediQ 의 convo 파일 비교 (공백·'|'·마침표 차이는 무시)."""
    norm = lambda s: re.sub(r"[\s|.]+", " ", s).strip()
    conv, rows = load_jsonl(convo), load_jsonl(orig)
    same_q = same_c0 = same_len = 0
    for c, r in zip(conv, rows):
        context, question = split_question(r["question"])
        same_q += norm(c["question"]) == norm(question)
        same_c0 += norm(c["context"][0] if c["context"] else "") == norm(context[0] if context else "")
        same_len += len(c["context"]) == len(context)
    n = len(conv)
    print(f"[check] {name}: {n}건 | question 같음 {same_q} ({same_q / n:.1%}) | context[0] 같음 {same_c0} "
          f"({same_c0 / n:.1%}) | context 문장 수 같음 {same_len} ({same_len / n:.1%})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(US / "train.jsonl"))
    ap.add_argument("--src4", default=str(US / "4_options" / "phrases_no_exclude_train.jsonl"),
                    help="같은 문항의 4지선다판 (--n_options 4 일 때 options / answer_idx 를 여기서 가져온다)")
    ap.add_argument("--n_options", type=int, choices=[4, 5], default=4)
    ap.add_argument("--out", default=None, help="기본: dataset/medqa_train.jsonl (5지선다는 medqa_train_5options.jsonl)")
    ap.add_argument("--check", action="store_true", help="dev / test 원본을 같은 규칙으로 나눠 convo 파일과 비교만 한다")
    args = ap.parse_args()
    if args.check:
        check("dev", DATA_ROOT / "medqa_dev_convo.jsonl", US / "4_options" / "phrases_no_exclude_dev.jsonl")
        check("test", DATA_ROOT / "medqa_test_convo.jsonl", US / "4_options" / "phrases_no_exclude_test.jsonl")
        return
    out = Path(args.out) if args.out else DATA_ROOT / ("medqa_train.jsonl" if args.n_options == 4
                                                         else "medqa_train_5options.jsonl")
    rows = convert(Path(args.src), Path(args.src4) if args.n_options == 4 else None)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = [r["context_len"] for r in rows]
    print(f"[out] {out}  ({len(rows)}건, 선택지 {args.n_options}개)")
    print(f"  context_len: 평균 {sum(lens) / len(lens):.2f}, 최소 {min(lens)}, 최대 {max(lens)}, "
          f"0 인 문항 {sum(n == 0 for n in lens)}건, 1 인 문항 {sum(n == 1 for n in lens)}건")
    print(f"  question 에 '?' 없음: {sum('?' not in r['question'] for r in rows)}건")
    print(f"  answer_idx: {dict(sorted(Counter(r['answer_idx'] for r in rows).items()))}")


if __name__ == "__main__":
    main()
