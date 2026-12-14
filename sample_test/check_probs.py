#!/usr/bin/env python
"""sub_answer_llm 이 선택지 라벨(A, B, C, D)의 확률을 올바르게 내는지 모델별로 점검한다 (로컬·API 모델 공통).

예전 check_local_probs.py(로컬 모델의 C-IP 방식 확률)와 check_logprobs.py(API 모델의 logprobs 응답)를 합친 것이다.
모델마다 backend 를 판단해(run_voa_medqa.py 와 같은 규칙) 그 모델이 쓰는 확률 경로를 점검한다.

    cd Triage-QG/sample_test
    python check_probs.py                                                  # API 기본 모델 (UOT_MODEL 또는 gpt-6-luna)
    python check_probs.py --model all --trust_remote_code                  # 로컬 네 모델을 차례로 (한 번에 하나씩 올림)
    python check_probs.py --model gpt-6-luna qwen2.5-7b --n_cases 5        # API·로컬을 섞어도 됨
    python check_probs.py --model all --tokenizer_only --trust_remote_code # 로컬: 라벨 토큰 id·프롬프트만 (가중치 없이)
    python check_probs.py --model gpt-4o-mini --top_logprobs 20            # API: top_logprobs 를 바꿔 보기
    python check_probs.py --mock                                           # API 키 없이 logprob 경로만 점검

phi-3-small 은 모델 저장소의 코드를 실행해야 하므로 --trust_remote_code 가 있어야 하고, 없으면 그 모델만 오류로 남기고 넘어간다.
확률은 run_voa_medqa.py 의 close 확신도와 같은 프롬프트(초기 정보만 있는 t=0)로 구한다.

로컬 모델 (transformers. 전체 어휘 logit 을 읽을 수 있음)
  [1] 라벨 토큰 id: 확률을 읽는 토큰이 정말 선택지 글자 A, B, C, D 인지 (토크나이저만 필요)
        single     : 글자만 따로 토큰화하면 토큰 1개이고 hf_client.class_token_id 와 같다
        decode     : 그 id 를 풀어 쓰면 정확히 그 글자다 (앞 공백 ' A' 같은 다른 토큰이 아님)
        in-context : 실제 프롬프트 끝에 글자를 붙여 토큰화하면 '프롬프트 토큰 + [그 id]' 다
                     = 모델이 그 자리에서 그 글자를 낼 때 실제로 쓰는 토큰이 이 id 다 (prefill 과 합쳐지지 않음)
        distinct   : 네 글자의 id 가 서로 다르다
        known      : KNOWN_CLASS_IDS 에 적어 둔 값과 같다 (Llama 는 C-IP 공식 코드의 값)
  [2] 프롬프트: assistant 턴이 prefill({"answer": ")에서 열려 있다. thinking 모델(Qwen3.5)은 빈 <think></think> 뒤다
  [3] logit 방식 라벨 확률 (C-IP 방식. --confidence_mode logit / 로컬 entropy, UoT·all_info 의 최종 답이 쓰는 경로)
        official   : C-IP 공식 코드의 계산 순서(닫힌 턴 렌더링 → 턴 종료 문자열 자르기 → 다시 토큰화 →
                     generate(max_new_tokens=1, output_logits=True) → softmax(logits[:, class_ids]))로 따로 구한 값과 같다
        identity   : 라벨 확률 = 전체 어휘 확률 P(id) 를 네 글자 합으로 나눈 값 (index 가 다른 토큰을 가리키면 어긋남)
        mass       : 전체 어휘 확률 중 네 글자 토큰의 합 (option_mass). 낮으면 모델이 글자 대신 다른 토큰을 내려는 것
        variant    : ' A', 'A.' 처럼 같은 글자를 뜻하는 다른 토큰에 실린 확률 (높으면 글자 토큰만 읽어 확률을 놓침)
        greedy     : prefill 뒤 greedy 로 실제 생성한 첫 토큰이 확률이 가장 큰 글자의 id 와 같다
  [4] logprob 방식 라벨 확률 (아래 API 와 같은 점검. 로컬 모델에 --confidence_mode logprob 을 줄 때의 경로)
  [5] 생성 점검 1건: doctor / patient 가 쓰는 chat 경로

API 모델 (OpenAI 호환. 상위 top_logprobs 개의 토큰 확률만 받음)
  [A] API 응답 진단: 같은 프롬프트를 출력 토큰 한도만 바꿔 보내고 finish_reason / 보이는 응답 / 사용 토큰 /
      토큰 logprobs 유무를 출력한다 (판정 없음. 원인을 찾을 때 본다. --no_raw 로 생략)
        한도 1 : EIG / EIS 참고 코드의 설정 (max_tokens=1)   한도 3 : 처음 구현의 설정 ("응답에 logprobs 가 없음")
        한도 16: 현재 설정 (voa_method.LOGPROB_MAX_TOKENS)    한도 없음 / Responses API (대안인지 확인)
  [4] logprob 방식 라벨 확률: 실제 코드(llm_client.chat_logprobs → voa_method._close_logprob)로 라벨 확률을 뽑는다
        lp-present : 응답에 토큰 logprobs 가 있다
        lp-letter  : 선택지 글자 토큰이 top_logprobs 에 나온다 (첫 위치가 아니면 모델이 글자 앞에 다른 토큰을 쓴 것)
        lp-mass    : 그 위치의 top_logprobs 중 선택지 글자('B', ' B' 를 합침)에 실린 확률 합 (정규화 전)
        lp-missing : top_logprobs 안에 없어 확률 0 으로 둔 선택지가 없다 (있으면 entropy·switch_margin 값이 달라짐)
        lp-greedy  : 모델이 실제로 쓴 답 글자 = 확률이 가장 큰 글자

판정: PASS 맞음 / WARN 계산은 맞지만 확인이 필요 / FAIL 라벨 id 나 확률 계산이 틀림 / ERROR 실행하지 못함
      (SKIP / INFO 는 판정에 넣지 않음). FAIL 이나 ERROR 가 있으면 종료 코드 1.
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hf_client                                               # noqa: E402
import llm_client                                              # noqa: E402
import voa_method                                              # noqa: E402
import voa_prompts as P                                        # noqa: E402
from medqa_data import load_cases                              # noqa: E402

ALL_MODELS = ["llama-3.1-8b", "qwen2.5-7b", "qwen3.5-9b", "phi-3-small"]     # --model all

# C-IP 공식 코드가 모델별로 잘라 내는 턴 종료 문자열 (src/20q/*.py, src/mediq/*.py 의 compute_posteriors)
OFFICIAL_SUFFIX = {
    "meta-llama/Meta-Llama-3.1-8B-Instruct": "<|eot_id|>",                 # inp_str[:-10]
    "Qwen/Qwen2.5-7B-Instruct": "<|im_end|>\n",                            # inp_str[:-11]
    "microsoft/Phi-3-small-128k-instruct": "<|end|>\n<|endoftext|>",
}
# 선택지 글자 A, B, C, D 의 토큰 id 와 그 출처. Llama 만 C-IP 공식 코드(mediq_conformal.py)에 적힌 값이고, 나머지는
# 공식 코드에 값이 없어 토크나이저로 확인해 적었다 (2026-12-14). 네 모델 모두 바이트 수준 BPE 어휘가 '!'=0 부터 시작해
# A~D 가 32~35 다 (Phi-3-small 은 tiktoken cl100k_base 그대로). 글자 단독·prefill 뒤 모두 토큰 1개.
KNOWN_CLASS_IDS = {
    "meta-llama/Meta-Llama-3.1-8B-Instruct": ([32, 33, 34, 35], "C-IP 공식 코드"),
    "Qwen/Qwen2.5-7B-Instruct": ([32, 33, 34, 35], "토크나이저 확인"),
    "Qwen/Qwen3.5-9B": ([32, 33, 34, 35], "토크나이저 확인"),
    "microsoft/Phi-3-small-128k-instruct": ([32, 33, 34, 35], "tiktoken cl100k_base"),
}

# 판정 기준
TOL_OFFICIAL = 1e-3          # 공식 코드 순서로 구한 확률과의 최대 차이 (같은 입력·같은 모델이라 거의 0 이어야 함)
TOL_IDENTITY = 1e-4          # 전체 어휘 확률을 다시 정규화한 값과의 차이 (같은 logit 에서 계산)
MASS_PASS, MASS_WARN = 0.9, 0.5
VARIANT_WARN = 0.05

# 요약 표의 묶음 (묶음 안에서 가장 나쁜 판정을 보여 준다)
GROUPS = [
    ("불러오기", ["load", "weights"]),
    ("토큰 id", ["single", "decode", "in-context", "distinct", "known"]),
    ("프롬프트", ["prompt"]),
    ("logit 확률", ["official", "official-b", "identity", "mass", "variant", "greedy"]),
    ("logprob 확률", ["lp-present", "lp-letter", "lp-mass", "lp-missing", "lp-greedy"]),
    ("생성", ["chat"]),
]
_RANK = {"PASS": 0, "WARN": 1, "FAIL": 2, "ERROR": 3}


def fmt(d, nd=4) -> str:
    return "  ".join(f"{k}={v:.{nd}f}" for k, v in d.items())


class Report:
    """검사 결과 모음. 판정은 PASS / WARN / FAIL / ERROR, 판정에 넣지 않는 SKIP / INFO."""

    def __init__(self, model: str, backend: str = "-"):
        self.model = model
        self.backend = backend
        self.rows: List[tuple] = []

    def add(self, name: str, status: str, detail: str = "") -> None:
        self.rows.append((name, status, detail))
        print(f"    [{status:<4}] {name:<11} {detail}")

    def worst(self, names=None) -> str:
        st = [s for n, s, _ in self.rows if (names is None or n in names) and s in _RANK]
        return max(st, key=_RANK.get) if st else "-"


def _ok(cond: bool) -> str:
    return "PASS" if cond else "FAIL"


def _encode(tok, text: str) -> List[int]:
    try:
        return list(tok(text, add_special_tokens=False)["input_ids"])
    except TypeError:
        return list(tok(text)["input_ids"])


def _letter_variants(tok, n_vocab: int, letters: List[str], class_ids: List[int]) -> Dict[str, List[int]]:
    """어휘 전체에서 공백·따옴표·괄호·마침표를 떼면 선택지 글자와 같아지는 토큰 (선택지 글자 토큰 자체는 뺌)."""
    try:
        pieces = tok.batch_decode([[i] for i in range(n_vocab)])
    except Exception:                                                           # noqa: BLE001
        pieces = []
        for i in range(n_vocab):
            try:
                pieces.append(tok.decode([i]))
            except Exception:                                                   # noqa: BLE001
                pieces.append("")
    out: Dict[str, List[int]] = {c: [] for c in letters}
    skip = set(class_ids)
    for i, s in enumerate(pieces):
        key = (s or "").strip().strip("\"'*()[]{}.,:;").strip()
        if key in out and i not in skip:
            out[key].append(i)
    return out


# ====================================================================== 로컬 모델: [1] ~ [3], [5]
def check_local(name: str, args, cases: List[dict], rep: Report):
    """반환: 확률 점검([4])에 쓸 HFChatClient (tokenizer_only 이면 None)."""
    import torch
    prefill = P.CIP_ANSWER_PREFILL
    full_name = hf_client.resolve_model_name(name)
    if args.tokenizer_only:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(full_name, trust_remote_code=args.trust_remote_code)
        shared = hf_client.HFModel(name, trust_remote_code=args.trust_remote_code, tokenizer=tok)
        model = None
        rep.add("load", "PASS", "토크나이저만 불러옴")
    else:
        shared = hf_client.HFModel(name, args.device, args.dtype, args.trust_remote_code,
                                   args.attn_implementation).load()
        tok, model = shared.tokenizer, shared.model
        rep.add("load", "PASS", f"device={shared.device} | dtype={next(model.parameters()).dtype} | "
                                f"torch {torch.__version__} | transformers {__import__('transformers').__version__}")
        if shared.missing_keys:
            rep.add("weights", "FAIL", f"체크포인트에 없어 무작위 초기화된 가중치 {len(shared.missing_keys)}개")

    letters = list(cases[0]["options"])
    msgs_all = [voa_method.cip_predictor_messages(SimpleNamespace(case=c, letters=list(c["options"])), [])
                for c in cases]
    prompts = [shared.render(m, prefill) for m in msgs_all]

    # ------------------------------------------------------------------ [1] 라벨 토큰 id
    print("\n[1] 라벨 토큰 id (확률을 읽는 토큰이 선택지 글자인지)")
    class_ids = [shared.class_token_id(prefill, c) for c in letters]
    singles = {c: _encode(tok, c) for c in letters}
    p_ids = _encode(tok, prompts[0])
    print(f"    {'글자':<4}{'class_token_id':>15}{'글자만 토큰화':>16}{'풀어 쓴 문자열':>16}   프롬프트 끝에 붙인 토큰화")
    in_ctx_all = True
    for c, i in zip(letters, class_ids):
        ctx = _encode(tok, prompts[0] + c)
        ok_ctx = ctx[:len(p_ids)] == p_ids and ctx[len(p_ids):] == [i]
        in_ctx_all &= ok_ctx
        print(f"    {c:<4}{i:>15}{str(singles[c]):>16}{tok.decode([i])!r:>16}   "
              f"{'+[' + str(i) + '] 맞음' if ok_ctx else '다름: 뒤 ' + str(ctx[len(p_ids) - 1:])}")
    for prompt in prompts[1:]:                                       # 나머지 케이스의 프롬프트에서도 같은지
        base = _encode(tok, prompt)
        in_ctx_all &= all(_encode(tok, prompt + c) == base + [i] for c, i in zip(letters, class_ids))
    rep.add("single", _ok(all(singles[c] == [i] for c, i in zip(letters, class_ids))),
            "글자만 토큰화하면 토큰 1개이고 class_token_id 와 같음")
    rep.add("decode", _ok(all(tok.decode([i]) == c for c, i in zip(letters, class_ids))),
            "id 를 풀어 쓰면 정확히 그 글자 (앞 공백 없음)")
    rep.add("in-context", _ok(in_ctx_all), f"케이스 {len(prompts)}개의 실제 프롬프트 끝에서도 같은 토큰")
    rep.add("distinct", _ok(len(set(class_ids)) == len(class_ids)), str(dict(zip(letters, class_ids))))
    known = KNOWN_CLASS_IDS.get(shared.name)
    if known:
        want = dict(zip("ABCD", known[0]))
        got = {c: i for c, i in zip(letters, class_ids) if c in want}
        rep.add("known", _ok(all(want[c] == i for c, i in got.items())), f"{known[1]} 값 {known[0]} 와 비교")
    else:
        rep.add("known", "SKIP", "KNOWN_CLASS_IDS 에 없는 모델")

    # ------------------------------------------------------------------ [2] 프롬프트
    print("\n[2] 프롬프트 (assistant 턴이 prefill 에서 열려 있어야 함)")
    print("    끝 120자: " + repr(prompts[0][-120:]))
    think = shared.template_kwargs().get("enable_thinking") is False
    rep.add("prompt", _ok(all(p.endswith(prefill) for p in prompts)
                          and (not think or prompts[0].endswith("</think>\n\n" + prefill))),
            f"prefill 로 끝남 | 토큰 {len(p_ids)}개 | 첫 토큰 2개 {[tok.decode([i]) for i in p_ids[:2]]}"
            + (" | thinking 끔: 빈 <think></think> 뒤" if think else ""))

    if model is None:
        return None

    # ------------------------------------------------------------------ [3] logit 방식 라벨 확률
    print(f"\n[3] logit 방식 라벨 확률 (C-IP 방식, 케이스 {len(cases)}개)")
    client = hf_client.HFChatClient(shared, temperature=0.0)
    index = torch.tensor(class_ids, dtype=torch.long)
    n_vocab = min(len(tok), int(shared.next_token_logits(msgs_all[0], prefill)[0].numel()))
    variants = _letter_variants(tok, n_vocab, letters, class_ids)
    print("    같은 글자를 뜻하는 다른 토큰 수: " + "  ".join(f"{c}={len(v)}" for c, v in variants.items()))
    var_index = torch.tensor([i for v in variants.values() for i in v], dtype=torch.long)

    stats = {"off_a": [], "off_b": [], "ident": [], "mass": [], "variant": [], "greedy": 0, "top1": 0}
    for k, (case, msgs, prompt) in enumerate(zip(cases, msgs_all, prompts)):
        out = client.class_token_probs(msgs, prefill, letters)
        mine = torch.tensor([out["probs"][c] for c in letters])
        logits, _ = shared.next_token_logits(msgs, prefill)
        full = torch.softmax(logits.float(), dim=-1)
        renorm = full[index] / full[index].sum()                               # 전체 어휘 확률을 네 글자로 다시 정규화
        stats["ident"].append(float((renorm - mine).abs().max()))
        stats["mass"].append(out["mass"])
        stats["variant"].append(float(full[var_index].sum()) if var_index.numel() else 0.0)
        top1 = int(torch.argmax(full))
        stats["top1"] += top1 in class_ids
        # 공식 코드 순서: 닫힌 턴으로 렌더링 → 턴 종료 문자열 자르기 → 다시 토큰화 → generate 의 첫 logit
        closed = tok.apply_chat_template([msgs + [{"role": "assistant", "content": prefill}]], add_generation_prompt=False,
                                         tokenize=False, **shared.template_kwargs())[0]
        suffix = OFFICIAL_SUFFIX.get(shared.name)
        cut_ok = suffix is not None and closed.endswith(suffix)
        official_str = closed[: -len(suffix)] if cut_ok else closed[: closed.rfind(prefill) + len(prefill)]
        for key, flag in (("off_a", False), ("off_b", True)):
            enc = tok([official_str], return_tensors="pt", padding=True, add_special_tokens=flag)
            enc = {kk: v.to(model.device) for kk, v in enc.items() if kk in ("input_ids", "attention_mask")}
            with torch.no_grad():
                o = model.generate(**enc, max_new_tokens=1, output_logits=True, return_dict_in_generate=True,
                                   pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
            ref = torch.softmax(o["logits"][0].float().cpu()[:, index], dim=-1)[0]
            stats[key].append((float((ref - mine).abs().max()), enc["input_ids"].shape[1]))
        # greedy 로 prefill 뒤 실제 생성한 첫 토큰
        new_ids, _, _ = shared.generate(msgs, 3, 0.0, prefill=prefill)
        pred = max(out["probs"], key=out["probs"].get)
        stats["greedy"] += bool(new_ids) and new_ids[0] == out["token_ids"][pred]
        if k == 0:
            print("    공식 코드의 턴 종료 문자열: " + (f"{suffix!r} 로 잘라 냄 (템플릿 결과와 맞음)" if cut_ok else
                  f"공식 코드에 없거나 템플릿과 다름 → prefill 뒤 {closed[len(official_str):]!r} 을 잘라 냄"))
            print(f"    잘라 낸 문자열 = hf_client 프롬프트: {official_str == prompt}")
        if args.verbose or k == 0:
            print(f"    case id={case['id']} (정답 {case['answer_idx']})")
            print("      확률  " + fmt(out["probs"]) + f"   → 예상 {pred}")
            print("      logit " + fmt(out["logits"], 3) + f" | 전체 어휘 순위 {out['ranks']}")
            print(f"      option_mass={out['mass']:.4f} | 다른 표기 토큰 확률 {stats['variant'][-1]:.4f} | "
                  f"전체 어휘 1위 {tok.decode([top1])!r} | greedy 생성 {tok.decode(new_ids)!r}")

    n = len(cases)
    off_a = max(d for d, _ in stats["off_a"])
    off_b = max(d for d, _ in stats["off_b"])
    n_a, n_b = stats["off_a"][0][1], stats["off_b"][0][1]
    rep.add("official", "PASS" if off_a < TOL_OFFICIAL else "WARN",
            f"공식 코드 순서(특수 토큰 안 붙임)와 최대 차이 {off_a:.2e}")
    # (b) 공식 코드처럼 기본 설정으로 토큰화: BOS 를 한 번 더 붙이는 모델(Llama)은 입력이 달라 값이 조금 다르다.
    #     공식 코드 쪽의 차이라 판정에는 넣지 않는다 (INFO)
    rep.add("official-b", "INFO" if n_b > n_a else "PASS" if off_b < TOL_OFFICIAL else "WARN",
            f"공식 코드 기본 토큰화(토큰 {n_b}개 vs {n_a}개)와 최대 차이 {off_b:.2e}"
            + (" ← 토크나이저가 BOS 를 한 번 더 붙임 (공식 코드 쪽의 차이)" if n_b > n_a else ""))
    rep.add("identity", "PASS" if max(stats["ident"]) < TOL_IDENTITY else "FAIL",
            f"전체 어휘 확률을 다시 정규화한 값과 최대 차이 {max(stats['ident']):.2e}")
    mmin, mmean = min(stats["mass"]), sum(stats["mass"]) / n
    rep.add("mass", "PASS" if mmin >= MASS_PASS else "WARN" if mmin >= MASS_WARN else "FAIL",
            f"option_mass 최소 {mmin:.4f} / 평균 {mmean:.4f} | 전체 어휘 1위가 글자 토큰 {stats['top1']}/{n}")
    vmax = max(stats["variant"])
    rep.add("variant", "PASS" if vmax < VARIANT_WARN else "WARN", f"다른 표기 토큰 확률 최대 {vmax:.4f}")
    rep.add("greedy", "PASS" if stats["greedy"] == n else "WARN",
            f"greedy 첫 토큰 = 확률 최대 글자 {stats['greedy']}/{n}")
    return client


def check_local_chat(client, rep: Report) -> None:
    print("\n[5] 생성 점검")
    reply = client.chat([{"role": "user", "content": "Reply with the single word OK."}], max_tokens=8)
    rep.add("chat", "PASS" if reply.strip() else "WARN", f"생성 {reply!r}")


# ====================================================================== API 모델: [A] 응답 진단
def _top(entries) -> str:
    return "  ".join(f"{e.token!r}={math.exp(e.logprob):.3f}" for e in (entries or []))


def _show_chat(resp) -> None:
    ch = resp.choices[0]
    usage = resp.usage
    details = getattr(usage, "completion_tokens_details", None)
    content = getattr(ch.logprobs, "content", None) if ch.logprobs is not None else None
    print(f"    finish_reason={ch.finish_reason}  content={ch.message.content!r}")
    print(f"    completion_tokens={getattr(usage, 'completion_tokens', None)}  "
          f"reasoning_tokens={getattr(details, 'reasoning_tokens', None)}")
    print(f"    logprobs: {'null' if ch.logprobs is None else ('빈 목록' if not content else f'{len(content)}개 위치')}")
    for pos in (content or [])[:3]:
        print(f"      {pos.token!r} p={math.exp(pos.logprob):.3f} | top: {_top(pos.top_logprobs)}")


def _show_responses(resp) -> None:
    usage = resp.usage
    details = getattr(usage, "output_tokens_details", None)
    print(f"    status={resp.status}  incomplete_details={getattr(resp, 'incomplete_details', None)}")
    print(f"    output_tokens={getattr(usage, 'output_tokens', None)}  "
          f"reasoning_tokens={getattr(details, 'reasoning_tokens', None)}")
    found = False
    for item in resp.output:
        if item.type != "message":
            print(f"    (출력 항목 {item.type})")
            continue
        for part in item.content:
            if part.type != "output_text":
                continue
            found = True
            lps = getattr(part, "logprobs", None)
            print(f"    text={part.text!r}  logprobs: {'없음' if not lps else f'{len(lps)}개 위치'}")
            for pos in (lps or [])[:3]:
                print(f"      {pos.token!r} p={math.exp(pos.logprob):.3f} | top: {_top(pos.top_logprobs)}")
    if not found:
        print("    보이는 출력 텍스트 없음")


def check_api_raw(model: str, effort, args, case: dict) -> None:
    """API 에 직접 요청해 응답을 그대로 보여 준다 (요청 5건, 토큰 수백 개). 판정 없음."""
    from openai import OpenAI
    print(f"\n[A] API 응답 진단 (reasoning_effort={effort or '-'}, top_logprobs={args.top_logprobs}, temperature=0)")
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.getenv("OPENAI_BASE_URL") or None,
                    timeout=120, max_retries=0)
    options = "\n".join(f"{k}. {v}" for k, v in case["options"].items())
    prompt = P.sub_answer_prompt.format(info=case["initial_info"], question=case["question"], options=options)
    messages = [{"role": "user", "content": prompt}]
    for limit in (1, 3, voa_method.LOGPROB_MAX_TOKENS, None):
        print(f"  == Chat Completions, 출력 토큰 한도 {limit if limit else '없음'}")
        kw = dict(model=model, messages=messages, temperature=0.0, logprobs=True, top_logprobs=args.top_logprobs)
        if limit:
            kw["max_completion_tokens"] = limit
        if effort:
            kw["extra_body"] = {"reasoning_effort": effort}
        try:
            _show_chat(client.chat.completions.create(**kw))
        except Exception as e:                                  # noqa: BLE001  (진단용: 오류도 그대로 보여 준다)
            print(f"    오류 {type(e).__name__}: {str(e)[:300]}")
    print(f"  == Responses API, 출력 토큰 한도 {voa_method.LOGPROB_MAX_TOKENS}")
    kw = dict(model=model, input=prompt, temperature=0.0, max_output_tokens=voa_method.LOGPROB_MAX_TOKENS,
              top_logprobs=args.top_logprobs, include=["message.output_text.logprobs"])
    if effort:
        kw["reasoning"] = {"effort": effort}
    try:
        _show_responses(client.responses.create(**kw))
    except Exception as e:                                      # noqa: BLE001
        print(f"    오류 {type(e).__name__}: {str(e)[:300]}")


# ====================================================================== 로컬·API 공통: [4] logprob 방식
class _Recorder:
    """sub_answer_llm 을 감싸 마지막 chat_logprobs 응답(텍스트, 위치별 확률)을 남긴다. 나머지는 그대로 넘긴다."""

    def __init__(self, inner):
        self.inner = inner
        self.last = ("", [])

    def chat_logprobs(self, *a, **kw):
        self.last = self.inner.chat_logprobs(*a, **kw)
        return self.last

    def __getattr__(self, key):
        return getattr(self.inner, key)


def check_logprob_path(llm, args, cases: List[dict], rep: Report) -> None:
    """voa_method 의 logprob 방식(--confidence_mode logprob, API 의 entropy)과 같은 코드로 라벨 확률을 뽑아 점검한다."""
    print(f"\n[4] logprob 방식 라벨 확률 (답 글자 위치의 top_logprobs, 요청 top_logprobs={args.top_logprobs}, "
          f"케이스 {len(cases)}개)")
    rec = _Recorder(llm)
    task = voa_method.VoATask(SimpleNamespace(
        n_sub_q=0, max_turn=0, min_turn=0, question_type="close", answer_type="mean_tf", patient_sources=["facts_old"],
        confidence_metric="max", confidence_mode="logprob", top_logprobs=args.top_logprobs), rec, rec, rec)
    st = {"present": 0, "pos": [], "mass": [], "missing": 0, "greedy": 0}
    for k, case in enumerate(cases):
        task.start_case(case)
        try:
            conf = voa_method.answer_confidence(task, [])
        except llm_client.LogprobsUnsupported as e:
            rep.add("lp-present", "FAIL", f"모델이 logprobs 를 받지 않음: {' '.join(str(e).split())[:160]}")
            return
        text, positions = rec.last
        letters = list(case["options"])
        pos = next((j for j, p in enumerate(positions)
                    if any(voa_method._token_letter(t, letters) for t in p["top"])), None)
        written = voa_method.parse_letter(text, case)
        st["present"] += bool(positions)
        st["pos"].append(pos)
        if pos is not None:
            st["mass"].append(conf["option_mass"])
        st["missing"] += bool(conf.get("missing"))
        st["greedy"] += written == conf["pred"]
        if args.verbose or k == 0:
            print(f"    case id={case['id']} (정답 {case['answer_idx']}) | 응답 {text!r} | 위치 {len(positions)}개")
            if pos is not None:
                top = positions[pos]["top"]
                print(f"      글자가 나온 위치 {pos}: top {', '.join(f'{t!r}={p:.3f}' for t, p in top.items())}")
            print("      확률  " + fmt(conf["probs"]) + f"   → 예상 {conf['pred']} | 쓴 답 {written}")
            print(f"      option_mass={conf['option_mass']:.4f} | top_logprobs 밖이라 0 으로 둔 선택지 {conf.get('missing') or '없음'}")

    n = len(cases)
    used = getattr(llm, "max_top_logprobs", None)
    rep.add("lp-present", "PASS" if st["present"] == n else "FAIL", f"토큰 logprobs 를 받은 케이스 {st['present']}/{n}")
    found = [p for p in st["pos"] if p is not None]
    rep.add("lp-letter", "FAIL" if len(found) < n else "PASS" if all(p == 0 for p in found) else "WARN",
            f"선택지 글자가 top_logprobs 에 나온 케이스 {len(found)}/{n} | 위치 {st['pos']} (0 = 첫 토큰)")
    if st["mass"]:
        mmin = min(st["mass"])
        rep.add("lp-mass", "PASS" if mmin >= MASS_PASS else "WARN" if mmin >= MASS_WARN else "FAIL",
                f"top_logprobs 중 선택지 글자에 실린 확률 최소 {mmin:.4f} / 평균 {sum(st['mass']) / len(st['mass']):.4f}")
    rep.add("lp-missing", "PASS" if st["missing"] == 0 else "WARN",
            f"top_logprobs 밖이라 확률 0 으로 둔 선택지가 있는 케이스 {st['missing']}/{n}"
            + (f" (모델 상한으로 top_logprobs={used} 로 줄여 요청)" if used and used < args.top_logprobs else ""))
    rep.add("lp-greedy", "PASS" if st["greedy"] == n else "WARN", f"모델이 쓴 답 글자 = 확률 최대 글자 {st['greedy']}/{n}")


# ====================================================================== 모델 하나
def check_model(name: str, args, cases: List[dict]) -> Report:
    is_local = not args.mock and (args.backend == "hf" or (args.backend == "auto" and hf_client.is_local_model(name)))
    backend = "hf" if is_local else ("mock" if args.mock else "api")
    rep = Report(name, backend)
    full = hf_client.resolve_model_name(name) if is_local else name
    print("\n" + "=" * 100 + f"\n모델 {name}  ({full}, backend={backend})\n" + "=" * 100)
    if is_local:
        client = check_local(name, args, cases, rep)
        if client is not None:
            check_logprob_path(client, args, cases, rep)
            check_local_chat(client, rep)
        return rep
    if args.mock:
        from mock_llm import MockLLM
        llm = MockLLM()
        rep.add("load", "PASS", "가짜 LLM (API 키 불필요)")
    else:
        effort = args.reasoning_effort if args.reasoning_effort is not None else os.getenv(
            "UOT_REASONING_EFFORT", llm_client.DEFAULT_REASONING_EFFORT)
        llm = llm_client.LLMClient(model=name, reasoning_effort=effort, temperature=0.0)
        _ = llm.client                                          # 키/패키지 문제를 바로 알림
        rep.add("load", "PASS", f"API | reasoning_effort={effort or '-'}")
        if not args.no_raw:
            check_api_raw(name, effort, args, cases[0])
    check_logprob_path(llm, args, cases, rep)
    return rep


def release() -> None:
    """다음 모델을 올리기 전에 메모리를 비운다."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description="모델별 라벨(A~D) 확률 점검: 로컬 모델은 C-IP 방식 logit, API 모델은 logprobs")
    ap.add_argument("--model", nargs="+", default=None,
                    help=f"모델 여러 개 가능. API 모델 이름, 로컬 별칭({', '.join(ALL_MODELS)}), Hugging Face id, 모델 폴더, "
                         "또는 all(로컬 네 모델). 기본은 API 기본 모델 (UOT_MODEL 또는 gpt-6-luna)")
    ap.add_argument("--backend", choices=["auto", "api", "hf"], default="auto",
                    help="auto: 이름이 별칭·org/name·폴더이면 로컬(hf), 아니면 API")
    ap.add_argument("--data", default=None)
    ap.add_argument("--case", type=int, default=0, help="첫 케이스 위치 (0부터)")
    ap.add_argument("--n_cases", type=int, default=3, help="확률을 볼 케이스 수 (--case 부터)")
    ap.add_argument("--verbose", action="store_true", help="케이스마다 확률을 출력")
    g = ap.add_argument_group("로컬 모델")
    g.add_argument("--tokenizer_only", action="store_true", help="[1][2] 토큰 id·프롬프트만 (모델 가중치를 올리지 않음)")
    g.add_argument("--device", default=None)
    g.add_argument("--dtype", default=None)
    g.add_argument("--trust_remote_code", action="store_true", help="phi-3-small 에 필요 (모델 저장소의 코드를 실행)")
    g.add_argument("--attn_implementation", default=None)
    g = ap.add_argument_group("API 모델")
    g.add_argument("--top_logprobs", type=int, default=5,
                   help="위치마다 읽을 상위 토큰 수 (run_voa_medqa.py 기본값과 같음. 로컬 모델의 [4] 에도 씀)")
    g.add_argument("--reasoning_effort", default=None, help="기본 UOT_REASONING_EFFORT 또는 none. ''이면 보내지 않음")
    g.add_argument("--env_file", default=str(HERE / ".env"))
    g.add_argument("--no_raw", action="store_true", help="[A] API 응답 진단(요청 5건)을 생략")
    g.add_argument("--mock", action="store_true", help="가짜 LLM 으로 [4] 만 (API 키 불필요)")
    args = ap.parse_args()

    llm_client.load_env(args.env_file)
    if not args.model:
        args.model = [os.getenv("UOT_MODEL") or llm_client.DEFAULT_MODEL]
    models = ALL_MODELS if [m.lower() for m in args.model] == ["all"] else args.model
    cases = load_cases(args.data)[args.case: args.case + max(args.n_cases, 1)]
    if not cases:
        raise SystemExit(f"--case {args.case} 에 해당하는 케이스가 없습니다")

    reports: List[Report] = []
    for name in models:
        try:
            rep = check_model(name, args, cases)
        except (Exception, SystemExit) as e:                                   # 한 모델이 실패해도 다음 모델로
            rep = Report(name)
            msg = " ".join(str(e).split())                                     # 여러 줄 오류를 한 줄로
            print(f"\n[오류] {name}: {type(e).__name__}: {msg[:300]}")
            rep.rows.append(("load", "ERROR", f"{type(e).__name__}: {msg[:160]}"))
        reports.append(rep)
        release()

    # ------------------------------------------------------------------ 요약
    print("\n" + "=" * 100 + f"\n요약 (케이스 {len(cases)}개{', 로컬은 토큰 id 만' if args.tokenizer_only else ''})")
    print(f"{'모델':<16}{'backend':<8}{'전체':<7}" + "".join(f"{g:<13}" for g, _ in GROUPS))
    for rep in reports:
        short = hf_client.short_name(rep.model) if rep.backend == "hf" else rep.model
        print(f"{short[:15]:<16}{rep.backend:<8}{rep.worst():<7}" + "".join(f"{rep.worst(c):<13}" for _, c in GROUPS))
        for n, s, d in rep.rows:
            if s in ("WARN", "FAIL", "ERROR"):
                print(f"    {s} {n}: {d}")
    print("PASS 맞음 / WARN 계산은 맞지만 확인이 필요 / FAIL 라벨 id 나 확률 계산이 틀림 / ERROR 실행하지 못함 / - 해당 없음")
    if any(r.worst() in ("FAIL", "ERROR") for r in reports):
        sys.exit(1)


if __name__ == "__main__":
    main()
