#!/usr/bin/env python
"""sub_answer_llm 모델이 logprobs 요청에 실제로 무엇을 돌려주는지 확인한다 (요청 5건, 토큰 수백 개).

    cd Triage-QG/sample_test
    python check_logprobs.py                       # gpt-6-luna, top_logprobs=5
    python check_logprobs.py --model gpt-4o-mini --top_logprobs 20

run_voa_medqa.py 의 close 확신도 프롬프트(초기 정보만 있는 t=0)를 그대로 보내고, 출력 토큰 한도만 바꿔 가며
finish_reason / 보이는 응답 / 사용 토큰 / 토큰 logprobs 유무를 출력한다.
  한도 1  : EIG / EIS 참고 코드의 설정 (max_tokens=1)
  한도 3  : 처음 구현의 설정 ("응답에 logprobs 가 없음" 이 나온 요청)
  한도 16 : 현재 설정 (voa_method.LOGPROB_MAX_TOKENS)
  한도 없음
  Responses API : Chat Completions 로 받지 못할 때의 대안인지 확인
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import llm_client                                              # noqa: E402
import voa_prompts as P                                        # noqa: E402
from medqa_data import load_cases                              # noqa: E402


def _top(entries) -> str:
    return "  ".join(f"{e.token!r}={math.exp(e.logprob):.3f}" for e in (entries or []))


def show_chat(resp) -> None:
    ch = resp.choices[0]
    usage = resp.usage
    details = getattr(usage, "completion_tokens_details", None)
    content = getattr(ch.logprobs, "content", None) if ch.logprobs is not None else None
    print(f"  finish_reason={ch.finish_reason}  content={ch.message.content!r}")
    print(f"  completion_tokens={getattr(usage, 'completion_tokens', None)}  "
          f"reasoning_tokens={getattr(details, 'reasoning_tokens', None)}")
    print(f"  logprobs: {'null' if ch.logprobs is None else ('빈 목록' if not content else f'{len(content)}개 위치')}")
    for pos in (content or [])[:3]:
        print(f"    {pos.token!r} p={math.exp(pos.logprob):.3f} | top: {_top(pos.top_logprobs)}")


def show_responses(resp) -> None:
    usage = resp.usage
    details = getattr(usage, "output_tokens_details", None)
    print(f"  status={resp.status}  incomplete_details={getattr(resp, 'incomplete_details', None)}")
    print(f"  output_tokens={getattr(usage, 'output_tokens', None)}  "
          f"reasoning_tokens={getattr(details, 'reasoning_tokens', None)}")
    found = False
    for item in resp.output:
        if item.type != "message":
            print(f"  (출력 항목 {item.type})")
            continue
        for part in item.content:
            if part.type != "output_text":
                continue
            found = True
            lps = getattr(part, "logprobs", None)
            print(f"  text={part.text!r}  logprobs: {'없음' if not lps else f'{len(lps)}개 위치'}")
            for pos in (lps or [])[:3]:
                print(f"    {pos.token!r} p={math.exp(pos.logprob):.3f} | top: {_top(pos.top_logprobs)}")
    if not found:
        print("  보이는 출력 텍스트 없음")


def main():
    ap = argparse.ArgumentParser(description="logprobs 응답 확인")
    ap.add_argument("--model", default=None, help="기본 UOT_MODEL 또는 gpt-6-luna")
    ap.add_argument("--top_logprobs", type=int, default=5)
    ap.add_argument("--reasoning_effort", default=None, help="기본 UOT_REASONING_EFFORT 또는 none. ''이면 보내지 않음")
    ap.add_argument("--env_file", default=str(HERE / ".env"))
    args = ap.parse_args()
    llm_client.load_env(args.env_file)
    model = args.model or os.getenv("UOT_MODEL") or llm_client.DEFAULT_MODEL
    effort = args.reasoning_effort if args.reasoning_effort is not None else os.getenv(
        "UOT_REASONING_EFFORT", llm_client.DEFAULT_REASONING_EFFORT)
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.getenv("OPENAI_BASE_URL") or None,
                    timeout=120, max_retries=0)

    case = load_cases(limit=1)[0]
    options = "\n".join(f"{k}. {v}" for k, v in case["options"].items())
    prompt = P.sub_answer_prompt.format(info=case["initial_info"], question=case["question"], options=options)
    messages = [{"role": "user", "content": prompt}]
    extra = {"reasoning_effort": effort} if effort else None
    print(f"model={model}  reasoning_effort={effort or '-'}  top_logprobs={args.top_logprobs}  temperature=0")

    for limit in (1, 3, 16, None):
        print(f"\n== Chat Completions, 출력 토큰 한도 {limit if limit else '없음'}")
        kw = dict(model=model, messages=messages, temperature=0.0, logprobs=True, top_logprobs=args.top_logprobs)
        if limit:
            kw["max_completion_tokens"] = limit
        if extra:
            kw["extra_body"] = extra
        try:
            show_chat(client.chat.completions.create(**kw))
        except Exception as e:                                  # noqa: BLE001  (진단용: 오류도 그대로 보여 준다)
            print(f"  오류 {type(e).__name__}: {str(e)[:300]}")

    print("\n== Responses API, 출력 토큰 한도 16")
    kw = dict(model=model, input=prompt, temperature=0.0, max_output_tokens=16, top_logprobs=args.top_logprobs,
              include=["message.output_text.logprobs"])
    if effort:
        kw["reasoning"] = {"effort": effort}
    try:
        show_responses(client.responses.create(**kw))
    except Exception as e:                                      # noqa: BLE001
        print(f"  오류 {type(e).__name__}: {str(e)[:300]}")


if __name__ == "__main__":
    main()
