#!/usr/bin/env python
"""로컬 모델에서 C-IP 방식 확률이 의도대로 나오는지 확인한다 (모델을 한 번 올리고 forward 몇 번).

    cd Triage-QG/sample_test
    python check_local_probs.py --model llama-3.1-8b
    python check_local_probs.py --model qwen2.5-7b --case 3
    python check_local_probs.py --model phi-3-small --trust_remote_code

run_voa_medqa.py 의 close + logit 확신도와 같은 프롬프트(초기 정보만 있는 t=0)를 써서 다음을 출력한다.
  1. chat template 을 적용한 프롬프트의 끝부분: assistant 턴이 {"answer": " 에서 열려 있어야 한다
  2. 선택지 글자 토큰 id: Llama-3.1 은 C-IP 공식 코드에 적힌 32, 33, 34, 35 여야 한다
  3. 다음 토큰 상위 10개(전체 어휘 확률)와 선택지 글자 토큰이 차지하는 확률 합(option_mass)
  4. 선택지 확률 = softmax(선택지 글자 토큰의 logit)
  5. C-IP 공식 코드의 계산 순서와의 비교
       닫힌 assistant 턴으로 렌더링 → 턴 종료 문자열 자르기 → 문자열을 다시 토큰화 → generate(max_new_tokens=1,
       output_logits=True) → softmax(logits[:, class_indices])
     (a) 특수 토큰을 더 붙이지 않고 토큰화: hf_client 와 같은 입력이므로 값이 같아야 한다
     (b) 공식 코드처럼 기본 설정으로 토큰화: 토크나이저가 BOS 를 한 번 더 붙이는 모델(Llama)은 값이 조금 달라진다
  6. 짧은 생성 1건: doctor / patient 가 쓰는 chat 경로
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hf_client                                               # noqa: E402
import voa_method                                              # noqa: E402
import voa_prompts as P                                        # noqa: E402
from medqa_data import load_cases                              # noqa: E402

# C-IP 공식 코드가 모델별로 잘라 내는 턴 종료 문자열 (src/20q/*.py, src/mediq/*.py 의 compute_posteriors)
OFFICIAL_SUFFIX = {
    "meta-llama/Meta-Llama-3.1-8B-Instruct": "<|eot_id|>",                 # inp_str[:-10]
    "Qwen/Qwen2.5-7B-Instruct": "<|im_end|>\n",                            # inp_str[:-11]
    "microsoft/Phi-3-small-128k-instruct": "<|end|>\n<|endoftext|>",
}
OFFICIAL_CLASS_IDS = {"meta-llama/Meta-Llama-3.1-8B-Instruct": [32, 33, 34, 35]}   # mediq_conformal.py (A, B, C, D)


def fmt(d, nd=4) -> str:
    return "  ".join(f"{k}={v:.{nd}f}" for k, v in d.items())


def main() -> None:
    ap = argparse.ArgumentParser(description="로컬 모델의 C-IP 방식 확률 점검")
    ap.add_argument("--model", required=True, help="별칭(llama-3.1-8b, qwen2.5-7b, phi-3-small, qwen3.5-9b), Hugging Face id, 또는 모델 폴더")
    ap.add_argument("--data", default=None)
    ap.add_argument("--case", type=int, default=0, help="몇 번째 케이스로 볼지 (0부터)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--attn_implementation", default=None)
    args = ap.parse_args()

    try:
        import torch
        import transformers
    except ImportError:
        raise SystemExit("로컬 모델에는 torch 와 transformers 가 필요합니다:  pip install -r requirements-local.txt")

    case = load_cases(args.data)[args.case]
    letters = list(case["options"])
    prefill = P.CIP_ANSWER_PREFILL
    shared = hf_client.get_shared_model(args.model, args.device, args.dtype, args.trust_remote_code,
                                        args.attn_implementation).load()
    client = hf_client.HFChatClient(shared, temperature=0.0)
    tok, model = shared.tokenizer, shared.model
    print(f"모델 {shared.name} | device={shared.device} | dtype={next(model.parameters()).dtype} | "
          f"torch {torch.__version__} | transformers {transformers.__version__}")
    print(f"케이스 id={case['id']} | 정답 {case['answer_idx']}")

    msgs = voa_method.cip_predictor_messages(SimpleNamespace(case=case, letters=letters), [])

    # ------------------------------------------------------------------ 1. 프롬프트
    prompt = shared.render(msgs, prefill)
    ids = shared._encode_text(prompt)
    print("\n[1] 프롬프트 끝 120자 (assistant 턴이 prefill 에서 열려 있어야 함)")
    print("    " + repr(prompt[-120:]))
    print(f"    prefill 로 끝남: {prompt.endswith(prefill)} | 토큰 {len(ids)}개 | "
          f"첫 토큰 2개: {[tok.decode([i]) for i in ids[:2]]}")

    # ------------------------------------------------------------------ 2. 선택지 글자 토큰
    class_ids = [shared.class_token_id(prefill, c) for c in letters]
    print("\n[2] 선택지 글자 토큰 id")
    print("    " + "  ".join(f"{c}→{i} ({tok.decode([i])!r})" for c, i in zip(letters, class_ids)))
    official_ids = OFFICIAL_CLASS_IDS.get(shared.name)
    if official_ids:
        print(f"    C-IP 공식 코드 값 {official_ids} 와 {'같음' if class_ids == official_ids else '다름 ← 확인 필요'}")
    if any(tok.decode([i]).strip() != c for c, i in zip(letters, class_ids)):
        print("    ← 토큰을 풀어 쓴 문자열이 선택지 글자와 다릅니다. 토큰화를 확인하세요.")

    # ------------------------------------------------------------------ 3, 4. 다음 토큰 분포와 선택지 확률
    out = client.class_token_probs(msgs, prefill, letters)
    logits, _ = shared.next_token_logits(msgs, prefill)
    full = torch.softmax(logits, dim=-1)
    top_p, top_i = torch.topk(full, 10)
    print("\n[3] 다음 토큰 상위 10개 (전체 어휘 확률)")
    print("    " + "  ".join(f"{tok.decode([i])!r}={p:.3f}" for p, i in zip(top_p.tolist(), top_i.tolist())))
    print(f"    option_mass={out['mass']:.4f} (1 에 가까워야 함) | 전체 어휘에서의 순위 {out['ranks']}")
    print("\n[4] 선택지 확률 = softmax(선택지 글자 logit)")
    print("    확률  " + fmt(out["probs"]))
    print("    logit " + fmt(out["logits"], 3))
    pred = max(out["probs"], key=out["probs"].get)
    print(f"    예상 정답 {pred} (정답 {case['answer_idx']})")

    # ------------------------------------------------------------------ 5. 공식 코드의 계산 순서와 비교
    print("\n[5] C-IP 공식 코드의 계산 순서와 비교")
    full_msgs = msgs + [{"role": "assistant", "content": prefill}]
    closed = tok.apply_chat_template([full_msgs], add_generation_prompt=False, tokenize=False)[0]
    suffix = OFFICIAL_SUFFIX.get(shared.name)
    if suffix is not None and closed.endswith(suffix):
        official_str = closed[: -len(suffix)]
        print(f"    공식 코드가 자르는 끝 문자열 {suffix!r}: 템플릿 결과와 맞음")
    else:
        official_str = closed[: closed.rfind(prefill) + len(prefill)]
        if suffix is not None:
            print(f"    공식 코드가 자르는 끝 문자열 {suffix!r} 이 템플릿 결과의 끝 {closed[-30:]!r} 과 다름 ← 템플릿 버전 확인")
        else:
            print(f"    공식 코드에 없는 모델: prefill 뒤 {closed[closed.rfind(prefill) + len(prefill):]!r} 을 잘라 냄")
    print(f"    잘라 낸 문자열 = hf_client 프롬프트: {official_str == prompt}")
    index = torch.tensor(class_ids, dtype=torch.long)
    mine = torch.tensor([out["probs"][c] for c in letters])

    def official(add_special_tokens: bool):
        enc = tok([official_str], return_tensors="pt", padding=True, add_special_tokens=add_special_tokens)
        enc = {k: v.to(model.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=1, output_logits=True, return_dict_in_generate=True,
                               pad_token_id=tok.eos_token_id)
        return torch.softmax(o["logits"][0].float().cpu()[:, index], dim=-1)[0], enc["input_ids"].shape[1]

    for label, flag in (("(a) 특수 토큰을 더 붙이지 않음", False), ("(b) 공식 코드와 같은 기본 토큰화", True)):
        try:
            ref, n = official(flag)
        except Exception as e:                                                  # noqa: BLE001
            print(f"    {label}: 실행 실패 ({type(e).__name__}: {e})")
            continue
        diff = float((ref - mine).abs().max())
        print(f"    {label}: 토큰 {n}개 | " + fmt(dict(zip(letters, ref.tolist()))) + f" | hf_client 와 최대 차이 {diff:.2e}")
    print("    (a) 의 차이는 0 에 가까워야 한다. (b) 는 토큰 수가 1 많으면 BOS 가 두 번 들어간 것이다.")

    # ------------------------------------------------------------------ 6. 생성
    reply = client.chat([{"role": "user", "content": "Reply with the single word OK."}], max_tokens=8)
    print(f"\n[6] 생성 점검: {reply!r}")


if __name__ == "__main__":
    main()
