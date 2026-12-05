"""로컬 transformers 모델 호출기 (Llama-3.1-8B / Qwen2.5-7B / Phi-3-small 등).

``LLMClient`` 와 같은 인터페이스(``chat``, ``chat_logprobs``, ``start_case``, ``stats``)에 더해,
C-IP(Conformal Information Pursuit, NeurIPS 2025) 공식 코드와 같은 방식으로 확률을 구하는
``class_token_probs()`` 를 제공한다.

C-IP 의 확률 계산 (공식 코드 ``compute_posteriors`` / ``get_class_probs_from_logits``)
  1. predictor 메시지 뒤에 assistant 턴을 ``{"answer": "`` 로 미리 채운다 (prefill)
  2. chat template 을 적용하되 assistant 턴을 닫지 않는다 → 모델의 다음 토큰이 곧 답 글자
  3. 그 위치의 전체 어휘 logit 에서 클래스 토큰(A, B, C, D) 의 logit 만 골라 softmax
        P(y | history) = exp(z_y) / sum_{y' in Y} exp(z_y')
  공식 코드는 ``generate(max_new_tokens=1, output_logits=True)`` 의 첫 logit 을 쓴다. 여기서는 forward 한 번의
  마지막 위치 logit 을 쓰며 두 값은 같다. assistant 턴을 닫지 않는 처리는 공식 코드가 모델별로 끝 문자열을
  잘라 내는 것(Llama ``<|eot_id|>``, Qwen ``<|im_end|>\\n``, Phi-3-small ``<|end|>\\n<|endoftext|>``)과 같은 결과다.

세 역할(doctor / patient / sub_answer)이 같은 모델 id 를 쓰면 모델은 한 번만 올리고 공유한다 (C-IP 와 같음).
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from llm_client import BudgetExceeded

# C-IP 논문(부록 G.3)이 쓴 Hugging Face 모델 id
MODEL_ALIASES = {
    "llama-3.1-8b": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "phi-3-small": "microsoft/Phi-3-small-128k-instruct",
}
_NEEDS_REMOTE_CODE = ("phi-3-small",)        # 모델 저장소의 코드를 실행해야 불러올 수 있는 모델 (이름 일부)


def resolve_model_name(name: str) -> str:
    """별칭(llama-3.1-8b 등)을 Hugging Face id 로 바꾼다. 별칭이 아니면 그대로."""
    return MODEL_ALIASES.get((name or "").strip().lower(), name)


def is_local_model(name: str) -> bool:
    """로컬(transformers)로 불러올 모델인지: 별칭, ``org/name`` 형태의 Hugging Face id, 또는 모델 폴더."""
    n = (name or "").strip()
    return n.lower() in MODEL_ALIASES or "/" in n or os.path.isdir(os.path.expanduser(n))


def short_name(name: str) -> str:
    """결과 폴더 이름에 쓸 짧은 이름 (경로 구분자 없음)."""
    full = resolve_model_name(name)
    for alias, hf_id in MODEL_ALIASES.items():
        if hf_id == full:
            return alias
    return full.rstrip("/").split("/")[-1]


def _pick_device(device: Optional[str]) -> str:
    import torch
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _pick_dtype(dtype: Optional[str], device: str):
    import torch
    if dtype and dtype != "auto":
        return getattr(torch, dtype)
    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16   # C-IP MediQ 코드는 bfloat16
    if device == "mps":
        return torch.float16
    return torch.float32


class HFModel:
    """모델·토크나이저 한 벌. 여러 역할의 ``HFChatClient`` 가 공유한다."""

    def __init__(self, name: str, device: Optional[str] = None, dtype: Optional[str] = None,
                 trust_remote_code: bool = False, attn_implementation: Optional[str] = None,
                 model=None, tokenizer=None):
        self.name = resolve_model_name(name)
        self.device_arg = device
        self.dtype_arg = dtype
        self.trust_remote_code = trust_remote_code
        self.attn_implementation = attn_implementation
        self.model = model                     # 테스트에서는 이미 만든 모델·토크나이저를 넣을 수 있다
        self.tokenizer = tokenizer
        self.device = None
        self._class_ids: Dict[Tuple[str, str], int] = {}
        self._stop_ids: Optional[set] = None
        if model is not None:
            self.device = str(next(model.parameters()).device)

    # ------------------------------------------------------------------ 불러오기
    def load(self) -> "HFModel":
        if self.model is not None:
            return self
        try:
            import torch                                                    # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise SystemExit("로컬 모델에는 torch 와 transformers 가 필요합니다:  "
                             "pip install -r requirements-local.txt") from exc
        if any(key in self.name.lower() for key in _NEEDS_REMOTE_CODE) and not self.trust_remote_code:
            raise SystemExit(f"{self.name} 은 모델 저장소에 든 코드를 실행해야 불러올 수 있습니다. "
                             "내용을 확인한 뒤 --trust_remote_code 를 붙여 다시 실행하세요 (tiktoken 패키지도 필요).")
        sharded = self.device_arg == "auto"
        dev = _pick_device(None if sharded else self.device_arg)
        dtype = _pick_dtype(self.dtype_arg, dev)
        print(f"[HF] {self.name} 불러오는 중 (device={'auto' if sharded else dev}, dtype={str(dtype).split('.')[-1]})",
              flush=True)
        tok = AutoTokenizer.from_pretrained(self.name, trust_remote_code=self.trust_remote_code)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        kw: Dict[str, Any] = {"trust_remote_code": self.trust_remote_code}
        if sharded:
            kw["device_map"] = "auto"          # 여러 GPU 에 나눠 올림 (accelerate 필요). C-IP 코드와 같은 설정
        if self.attn_implementation:
            kw["attn_implementation"] = self.attn_implementation
        try:
            from packaging.version import Version 
            dtype_kwargs = (
                {"dtype": dtype}
                if Version(transformers.__version__) >= Version("5.0.0")
                else {"torch_dtype": dtype}
            )

            model = AutoModelForCausalLM.from_pretrained(
                self.name,
                **dtype_kwargs,
                **kw
            )
        except TypeError:                      # 오래된 transformers 는 torch_dtype 이름을 쓴다
            model = AutoModelForCausalLM.from_pretrained(self.name, torch_dtype=dtype, **kw)
        if not sharded:
            model.to(dev)
        model.eval()
        self.model, self.tokenizer = model, tok
        self.device = dev if not sharded else str(next(model.parameters()).device)
        return self

    # ------------------------------------------------------------------ 프롬프트
    def render(self, messages: List[Dict[str, str]], prefill: Optional[str] = None) -> str:
        """chat template 을 적용한 프롬프트 문자열.

        prefill 이 없으면 assistant 턴의 머리말까지 (모델이 새 턴을 시작).
        prefill 이 있으면 assistant 턴을 prefill 로 시작하고 닫지 않는다 (모델이 이어 쓴다)."""
        tok = self.tokenizer
        if prefill is None:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        msgs = list(messages) + [{"role": "assistant", "content": prefill}]
        text = None
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False,
                                           continue_final_message=True)
        except (TypeError, ValueError):
            text = None
        if not isinstance(text, str) or not text.endswith(prefill):
            # C-IP 공식 코드와 같은 처리: 닫힌 턴으로 렌더링한 뒤 prefill 뒤에 붙은 턴 종료 문자열을 잘라 낸다
            full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            cut = full.rfind(prefill)
            if cut < 0:
                raise RuntimeError(f"{self.name}: chat template 결과에서 prefill 을 찾지 못했습니다")
            text = full[: cut + len(prefill)]
        return text

    def _encode_text(self, text: str) -> List[int]:
        """문자열 → 토큰 id. chat template 이 BOS 를 이미 넣으므로 특수 토큰을 더 붙이지 않는다."""
        tok = self.tokenizer
        try:
            return list(tok(text, add_special_tokens=False)["input_ids"])
        except TypeError:
            return list(tok(text)["input_ids"])

    def _inputs(self, prompt: str):
        import torch
        ids = torch.tensor([self._encode_text(prompt)], dtype=torch.long, device=self.device)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def stop_ids(self) -> set:
        """턴 종료·특수 토큰 id (생성 내용에 포함하지 않는다)."""
        if self._stop_ids is None:
            ids = set(getattr(self.tokenizer, "all_special_ids", None) or [])
            eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
            if isinstance(eos, int):
                ids.add(eos)
            elif eos:
                ids.update(int(e) for e in eos)
            self._stop_ids = ids
        return self._stop_ids

    # ------------------------------------------------------------------ 생성
    def generate(self, messages: List[Dict[str, str]], max_new_tokens: int, temperature: Optional[float],
                 prefill: Optional[str] = None, want_logits: bool = False):
        """반환: (새로 생성한 토큰 id 목록, 위치별 전체 어휘 logit 목록 또는 None, 프롬프트 토큰 수).

        temperature > 0 이면 그 온도로 표본 추출(C-IP: do_sample=True, temperature=0.7), 아니면 greedy.
        logit 은 온도·반복 벌점 등을 적용하기 전의 원래 값이다 (C-IP 가 쓰는 ``output_logits`` 와 같음)."""
        import torch
        inputs = self._inputs(self.render(messages, prefill))
        n_prompt = inputs["input_ids"].shape[1]
        kw: Dict[str, Any] = {"max_new_tokens": int(max_new_tokens), "pad_token_id": self.tokenizer.pad_token_id}
        if temperature and temperature > 0:
            kw.update(do_sample=True, temperature=float(temperature))
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        if want_logits:
            kw.update(output_logits=True, return_dict_in_generate=True)
        with torch.no_grad():
            out = self.model.generate(**inputs, **kw)
        seq = out.sequences[0] if want_logits else out[0]
        new_ids = seq[n_prompt:].tolist()
        logits = [step[0].float().cpu() for step in out.logits] if want_logits else None
        return new_ids, logits, n_prompt

    def next_token_logits(self, messages: List[Dict[str, str]], prefill: Optional[str] = None):
        """프롬프트 바로 다음 토큰의 전체 어휘 logit (1차원 float32, cpu) 과 프롬프트 토큰 수."""
        import torch
        inputs = self._inputs(self.render(messages, prefill))
        with torch.no_grad():
            out = self.model(**inputs)
        return out.logits[0, -1].float().cpu(), inputs["input_ids"].shape[1]

    def class_token_id(self, prefill: str, name: str) -> int:
        """클래스 이름의 첫 토큰 id (C-IP: 이름이 여러 토큰이면 첫 토큰).

        prefill 바로 뒤에 올 때의 토큰화를 기준으로 한다. Llama-3.1 에서 A, B, C, D 는 32, 33, 34, 35 로
        공식 코드에 적힌 값과 같다."""
        key = (prefill, name)
        if key not in self._class_ids:
            base = self._encode_text(prefill)
            full = self._encode_text(prefill + name)
            if len(full) > len(base) and full[: len(base)] == base:
                tid = full[len(base)]
            else:                                  # prefill 끝과 합쳐져 토큰 경계가 달라지는 경우: 이름만 따로 토큰화
                alone = self._encode_text(name)
                if not alone:
                    raise RuntimeError(f"{self.name}: 클래스 '{name}' 을 토큰화하지 못했습니다")
                tid = alone[0]
            self._class_ids[key] = int(tid)
        return self._class_ids[key]


_SHARED: Dict[tuple, HFModel] = {}


def get_shared_model(name: str, device: Optional[str] = None, dtype: Optional[str] = None,
                     trust_remote_code: bool = False, attn_implementation: Optional[str] = None) -> HFModel:
    """같은 설정의 모델은 한 번만 만든다 (세 역할이 같은 모델을 쓰면 메모리에 한 벌만 올라간다)."""
    key = (resolve_model_name(name), device, dtype, trust_remote_code, attn_implementation)
    if key not in _SHARED:
        _SHARED[key] = HFModel(name, device, dtype, trust_remote_code, attn_implementation)
    return _SHARED[key]


class HFChatClient:
    """한 역할(doctor / patient / sub_answer)의 호출기. 역할마다 temperature 와 호출 수를 따로 가진다."""

    backend = "hf"

    def __init__(self, shared: HFModel, temperature: Optional[float] = 0.0, max_calls_per_case: int = 0):
        self.shared = shared
        self.model = shared.name                  # LLMClient.model 과 같은 자리 (모델 이름)
        self.temperature = temperature
        self.max_calls_per_case = max_calls_per_case
        self.n_calls = self.prompt_tokens = self.completion_tokens = 0
        self.case_calls = 0

    def start_case(self) -> None:
        self.case_calls = 0

    def stats(self) -> Dict[str, int]:
        return {"calls": self.n_calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens}

    def _count(self, n_prompt: int, n_new: int) -> None:
        self.n_calls += 1
        self.case_calls += 1
        self.prompt_tokens += int(n_prompt)
        self.completion_tokens += int(n_new)

    def _check_budget(self) -> None:
        if self.max_calls_per_case and self.case_calls >= self.max_calls_per_case:
            raise BudgetExceeded(f"케이스당 LLM 호출 상한({self.max_calls_per_case}) 초과")

    def _content_ids(self, new_ids: Sequence[int]) -> List[int]:
        stop = self.shared.stop_ids()
        out: List[int] = []
        for tid in new_ids:
            if tid in stop:
                break
            out.append(tid)
        return out

    # ------------------------------------------------------------------ LLMClient 와 같은 호출
    def chat(self, messages: List[Dict[str, str]], max_tokens: Optional[int] = None,
             temperature: Optional[float] = None, tag: str = "", meta: Optional[dict] = None) -> str:
        """messages -> 응답 텍스트."""
        self._check_budget()
        m = self.shared.load()
        temp = self.temperature if temperature is None else temperature
        new_ids, _, n_prompt = m.generate(messages, max_tokens or 512, temp)
        self._count(n_prompt, len(new_ids))
        return m.tokenizer.decode(self._content_ids(new_ids), skip_special_tokens=True)

    def chat_logprobs(self, messages: List[Dict[str, str]], max_tokens: int = 16, top_logprobs: int = 20,
                      temperature: Optional[float] = None, tag: str = "", meta: Optional[dict] = None):
        """생성한 토큰마다의 확률 분포. 반환 형식은 ``LLMClient.chat_logprobs`` 와 같다:
        (응답 텍스트, [{"token": 생성된 토큰, "prob": 그 확률, "top": {토큰: 확률}} ...]).

        확률은 전체 어휘 softmax 값이고 ``top`` 은 상위 ``top_logprobs`` 개다. API 와 달리 상한이 없어
        top-5 / top-20 절단을 같은 모델에서 흉내 낼 수 있다."""
        import torch
        self._check_budget()
        m = self.shared.load()
        temp = self.temperature if temperature is None else temperature
        new_ids, logits, n_prompt = m.generate(messages, max_tokens, temp, want_logits=True)
        self._count(n_prompt, len(new_ids))
        tok = m.tokenizer
        content = self._content_ids(new_ids)
        positions: List[Dict[str, Any]] = []
        for tid, step in zip(content, logits):
            probs = torch.softmax(step, dim=-1)
            top_p, top_i = torch.topk(probs, min(int(top_logprobs), probs.numel()))
            top: Dict[str, float] = {}
            for p, i in zip(top_p.tolist(), top_i.tolist()):
                piece = tok.decode([i])
                top[piece] = top.get(piece, 0.0) + float(p)
            token, prob = tok.decode([tid]), float(probs[tid])
            top.setdefault(token, prob)
            positions.append({"token": token, "prob": prob, "top": top})
        return tok.decode(content, skip_special_tokens=True), positions

    # ------------------------------------------------------------------ C-IP 방식 확률
    def class_token_probs(self, messages: List[Dict[str, str]], prefill: str, classes: Sequence[str],
                          tag: str = "", meta: Optional[dict] = None) -> Dict[str, Any]:
        """C-IP 방식: assistant 턴을 prefill 로 시작시킨 뒤, 다음 토큰의 logit 중 클래스 토큰만 골라 softmax.

        반환
          probs     : {클래스: 확률}    softmax(z_클래스)  ← C-IP 의 P(y | history)
          logits    : {클래스: logit}   원래 logit
          logprobs  : {클래스: 로그확률} 전체 어휘 기준 (API 의 logprob 과 같은 값)
          ranks     : {클래스: 순위}    전체 어휘에서 그 토큰의 순위 (1 = 가장 높음). top-K 절단을 사후에 흉내 낼 때 사용
          mass      : 전체 어휘 확률 중 클래스 토큰들이 차지하는 합
          token_ids : {클래스: 토큰 id}
          top_token : 전체 어휘에서 logit 이 가장 큰 토큰 (클래스 글자가 아니면 프롬프트·prefill 을 의심)"""
        import torch
        self._check_budget()
        m = self.shared.load()
        logits, n_prompt = m.next_token_logits(messages, prefill)
        self._count(n_prompt, 0)
        names = list(classes)
        ids = [m.class_token_id(prefill, c) for c in names]
        if len(set(ids)) != len(ids):
            raise RuntimeError(f"{m.name}: 서로 다른 클래스가 같은 첫 토큰을 씁니다: {dict(zip(names, ids))}")
        index = torch.tensor(ids, dtype=torch.long)
        z = logits[index]
        probs = torch.softmax(z, dim=-1)
        logp = torch.log_softmax(logits, dim=-1)
        return {
            "probs": dict(zip(names, probs.tolist())),
            "logits": dict(zip(names, z.tolist())),
            "logprobs": dict(zip(names, logp[index].tolist())),
            "ranks": {c: int((logits > logits[i]).sum().item()) + 1 for c, i in zip(names, ids)},
            "mass": float(torch.exp(torch.logsumexp(logp[index], dim=-1))),
            "token_ids": dict(zip(names, ids)),
            "top_token": m.tokenizer.decode([int(torch.argmax(logits))]),
        }
