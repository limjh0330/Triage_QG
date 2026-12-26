"""로컬 transformers 모델 호출기 (Llama-3.1-8B / Qwen2.5-7B / Phi-3-small / Qwen3.5-9B 등).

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

Qwen3.5-9B (Qwen/Qwen3.5-9B)
  - 비전 인코더가 붙은 모델(Qwen3_5ForConditionalGeneration)이지만 AutoModelForCausalLM 으로 부르면 transformers 가
    텍스트 부분(Qwen3_5ForCausalLM)만 올린다 (비전 가중치는 버림). qwen3_5 를 아는 transformers(5.x)가 필요하다.
  - 기본이 thinking 모드라 chat template 이 assistant 턴을 '<think>\n' 으로 연다. chat template 이 enable_thinking 을
    받는 모델은 enable_thinking=False 로 렌더링해 빈 '<think>\n\n</think>\n\n' 뒤에서 바로 답하게 한다
    (prefill 이 있는 C-IP 방식도 같은 빈 블록 뒤에 prefill 이 붙는다).
  - 저장소에 generation_config.json 이 없어 모델 설정의 eos 가 <|endoftext|> 뿐이다. 턴 끝 토큰(<|im_end|>)에서
    생성을 멈추도록 토크나이저의 eos 를 eos_token_id 에 더한다.
  - 24/32 층이 Gated DeltaNet(선형 어텐션)이고 그 캐시는 crop 이 없어, continuation_logprobs 는 문자열마다 전체를 다시
    계산한다. flash-linear-attention, causal-conv1d 가 없으면 transformers 가 느린 torch 구현을 쓴다 (경고가 나옴).
    두 커널은 setup_qwen35.sh 로 설치한다. 쓰면 위험하거나 돌지 않는 커널(Blackwell GPU 에서 triton<3.7.1 인 fla, 이
    환경의 torch·GPU 와 맞지 않는 causal-conv1d)은 모델을 불러오기 전에 막고 이유를 알린다
    (``_prepare_linear_attention_kernels``, 환경 변수 TRIAGE_FLA=auto|on|off).

배치 생성 (``HFModel.enable_batching``)
  여러 스레드가 동시에 ``HFChatClient.chat()`` 을 부르면 그 요청들을 모아 왼쪽 패딩한 배치 하나로 ``generate`` 한다.
  Phi-3-small 처럼 원격 코드의 Python·커널 실행 비용이 큰 모델은 디코딩 한 스텝의 시간이 배치 크기와 거의 무관해서
  (RTX PRO 4500 실측: bs=1 70ms, bs=4 73ms) 동시에 진행하는 케이스 수만큼 처리량이 늘어난다.
  배치 연산은 bs=1 과 부동소수점 누적 순서가 달라 greedy 출력이 bs=1 과 자주 갈린다 (실측: 프롬프트 8개 중 5개).
  logit 을 읽는 호출(class_token_probs, chat_logprobs, score_continuations)은 묶지 않고 요청한 스레드에서 한 번에 하나씩
  계산한다 (모델·토크나이저는 ``HFModel._lock`` 으로 한 스레드씩만 쓴다). 그래서 그 확률은 순차 실행과 같은 값이다.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from llm_client import BudgetExceeded

# C-IP 논문(부록 G.3)이 쓴 Hugging Face 모델 id
MODEL_ALIASES = {
    "llama-3.1-8b": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "phi-3-small": "microsoft/Phi-3-small-128k-instruct",
    "qwen3.5-9b": "Qwen/Qwen3.5-9B",                 # C-IP 논문 밖의 추가 모델 (thinking 은 끄고 씀)
    "qwen-3.5-9b": "Qwen/Qwen3.5-9B",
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


# ---------------------------------------------------------------------- 선형 어텐션 커널 (Qwen3.5)
# Gated DeltaNet 층은 GPU 에서 두 패키지의 커널을 쓴다. transformers 는 모델 코드를 import 할 때 이 패키지들을 import 해
# 보고, 안 되면 "... is falling back to its reference PyTorch implementation ..." 경고를 내고 torch 구현을 쓴다.
#   flash-linear-attention (import 이름 fla): chunk / fused_recurrent_gated_delta_rule  (Triton 커널)
#   causal-conv1d: causal_conv1d_fn / causal_conv1d_update                               (CUDA 확장)
FLA_MIN_TRITON_BLACKWELL = "3.7.1"     # fla.utils.env: Blackwell(sm_100/sm_120)에서 이보다 낮은 triton 은 illegal memory access 위험
_KERNEL_HINT = "설치는 bash setup_qwen35.sh, 실행은 그 가상환경(기본 /root/venvs/qwen3.5_9)에서"
_kernels_prepared = False


def _has_linear_attention(cfg) -> bool:
    """설정에 선형 어텐션 층이 있는지 (Qwen3.5 는 text_config.layer_types 에 'linear_attention')."""
    for c in (cfg, getattr(cfg, "text_config", None)):
        if c is not None and "linear_attention" in (getattr(c, "layer_types", None) or ()):
            return True
    return False


def _block_import(name: str) -> None:
    """이 프로세스에서 ``import name`` 이 ImportError 를 내게 한다. transformers 는 그 패키지가 없는 것으로 보고 torch
    구현을 쓴다 (5.2x: import 실패 → torch 구현, 5.4: importlib.util.find_spec 이 None → 쓰지 않음)."""
    import sys
    sys.modules[name] = None      # type: ignore[assignment]


def _dist_version(*dists: str) -> Optional[str]:
    from importlib import metadata
    for dist in dists:
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            pass
    return None


def _triton_version() -> Optional[str]:
    """실제로 import 되는 triton 의 버전 (fla 가 검사하는 값과 같음). 가상환경과 기본 환경에 서로 다른 triton 이 있으면
    sys.path 에서 먼저 오는 쪽이다."""
    try:
        import triton
        return str(triton.__version__)
    except Exception:
        return None


def _probe_causal_conv1d(device: str, dtype) -> None:
    """causal-conv1d 를 import 해 이 GPU 에서 작은 입력으로 한 번 돌린다. 쓸 수 없으면 예외."""
    import torch
    from causal_conv1d import causal_conv1d_fn
    x = torch.randn(1, 64, 8, device=device, dtype=dtype)
    w = torch.randn(64, 4, device=device, dtype=dtype)
    causal_conv1d_fn(x, w, None, activation="silu")
    torch.cuda.synchronize(device)


def _prepare_linear_attention_kernels(dev: str, sharded: bool, dtype) -> None:
    """선형 어텐션 층의 커널 패키지를 쓸지 모델 코드를 import 하기 전에 정한다 (프로세스당 한 번).

    - fla: Blackwell GPU(sm_100/sm_120)에서 triton < 3.7.1 이면 fla 의 Triton 커널이 CUDA illegal memory access 를 낼 수
      있다 (fla 가 import 할 때 내는 경고). 이 오류는 CUDA 컨텍스트를 망가뜨려 그 뒤 모든 케이스가 실패하므로 이 조합에서는
      fla 를 막고 torch 구현(느리지만 정확)을 쓴다. 환경 변수 TRIAGE_FLA=on 이면 막지 않고, off 면 항상 막는다.
    - causal-conv1d: 설치돼 있으면 이 GPU 에서 한 번 돌려 보고, 실패하면(다른 torch 로 빌드돼 import 가 안 됨, 이 GPU 용
      커널이 없음 등) 실제 오류를 알리고 막는다. transformers 의 경고는 이유를 알려 주지 않고, 5.4 는 import 실패에서 멈춘다.
    """
    global _kernels_prepared
    import importlib.util
    import torch
    if _kernels_prepared or not torch.cuda.is_available() or not (sharded or dev.startswith("cuda")):
        return                                     # CPU·MPS 에서는 transformers 가 어차피 torch 구현을 쓴다
    _kernels_prepared = True
    if sharded:
        probe_dev = "cuda:0"
        caps = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    else:
        probe_dev = dev
        caps = [torch.cuda.get_device_capability(torch.device(dev))]
    gpu = ", ".join(sorted({f"sm_{a}{b}" for a, b in caps}))
    slow = "정확하지만 느림. 이어서 나오는 transformers 의 'falling back' 경고는 이 때문"

    # ---- causal-conv1d
    if importlib.util.find_spec("causal_conv1d") is None:
        print(f"[HF] causal-conv1d 가 설치돼 있지 않아 합성곱을 torch 구현으로 계산합니다 ({slow}). {_KERNEL_HINT}",
              flush=True)
    else:
        try:
            _probe_causal_conv1d(probe_dev, dtype)
        except Exception as exc:                   # ImportError(undefined symbol 등), RuntimeError(no kernel image 등)
            _block_import("causal_conv1d")
            msg = (str(exc).strip().splitlines() or [""])[0][:300]
            print(f"[HF] 경고: causal-conv1d {_dist_version('causal-conv1d')} 를 이 환경(torch {torch.__version__}, {gpu})에서 "
                  f"쓸 수 없어 torch 구현으로 계산합니다 ({slow}).\n"
                  f"     {type(exc).__name__}: {msg}\n"
                  f"     다른 torch 로 빌드됐거나(pip 의 격리 빌드) 이 GPU 용 커널이 없는 경우입니다. {_KERNEL_HINT}",
                  flush=True)

    # ---- flash-linear-attention
    mode = os.environ.get("TRIAGE_FLA", "auto").strip().lower()
    triton_ver = _triton_version()
    if mode in ("off", "0", "false", "no"):
        _block_import("fla")
        print("[HF] TRIAGE_FLA=off: flash-linear-attention 을 쓰지 않고 Gated DeltaNet 층을 torch 구현으로 계산합니다.",
              flush=True)
    elif importlib.util.find_spec("fla") is None:
        print(f"[HF] flash-linear-attention 이 설치돼 있지 않아 Gated DeltaNet 층을 torch 구현으로 계산합니다 ({slow}). "
              f"{_KERNEL_HINT}", flush=True)
    elif mode not in ("on", "1", "true", "yes", "force"):
        from packaging.version import Version
        old = triton_ver is None or Version(triton_ver) < Version(FLA_MIN_TRITON_BLACKWELL)
        if old and any(major in (10, 12) for major, _ in caps):
            _block_import("fla")
            print(f"[HF] 경고: Blackwell GPU({gpu})에서 triton {triton_ver} 으로 flash-linear-attention 을 쓰면 CUDA illegal "
                  f"memory access 가 날 수 있습니다 (triton {FLA_MIN_TRITON_BLACKWELL} 이상 필요). 이번 실행은 fla 를 끄고 "
                  f"torch 구현으로 계산합니다 ({slow}).\n"
                  f"     {_KERNEL_HINT} (가상환경의 triton 3.7.1 을 씀). 위험을 감수하고 그대로 쓰려면 TRIAGE_FLA=on",
                  flush=True)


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
        self._lock = threading.RLock()        # 모델·토크나이저를 한 번에 한 스레드만 쓰도록
        self.batcher: Optional["_Batcher"] = None
        self.missing_keys: List[str] = []      # 불러올 때 체크포인트에 없어 무작위로 초기화된 가중치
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
                             "pip install -r requirements.txt (phi-3-small 은 phi-3-small-requirements.txt)") from exc
        if any(key in self.name.lower() for key in _NEEDS_REMOTE_CODE) and not self.trust_remote_code:
            raise SystemExit(f"{self.name} 은 모델 저장소에 든 코드를 실행해야 불러올 수 있습니다. "
                             "내용을 확인한 뒤 --trust_remote_code 를 붙여 다시 실행하세요 (패키지: phi-3-small-requirements.txt).")
        try:                                   # transformers 가 모델 구조를 모르면 (예: 오래된 버전에 qwen3_5) 바로 알린다
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(self.name, trust_remote_code=self.trust_remote_code)
        except (ValueError, KeyError) as exc:
            if "does not recognize this architecture" in str(exc) or "model type" in str(exc):
                raise SystemExit(f"설치된 transformers 가 {self.name} 의 모델 구조를 모릅니다. "
                                 f"transformers 를 올려 주세요 (pip install -U transformers):\n  {exc}") from exc
            raise
        sharded = self.device_arg == "auto"
        dev = _pick_device(None if sharded else self.device_arg)
        dtype = _pick_dtype(self.dtype_arg, dev)
        print(f"[HF] {self.name} 불러오는 중 (device={'auto' if sharded else dev}, dtype={str(dtype).split('.')[-1]})",
              flush=True)
        if _has_linear_attention(cfg):         # 모델 코드를 import 하기 전에 정해야 한다 (그때 커널 패키지를 찾음)
            _prepare_linear_attention_kernels(dev, sharded, dtype)
        tok = AutoTokenizer.from_pretrained(self.name, trust_remote_code=self.trust_remote_code)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        kw: Dict[str, Any] = {"trust_remote_code": self.trust_remote_code}
        if sharded:
            kw["device_map"] = "auto"          # 여러 GPU 에 나눠 올림 (accelerate 필요). C-IP 코드와 같은 설정
        if self.attn_implementation:
            kw["attn_implementation"] = self.attn_implementation
        try:
            import transformers
            from packaging.version import Version 
            dtype_kwargs = (
                {"dtype": dtype}
                if Version(transformers.__version__) >= Version("5.0.0")
                else {"torch_dtype": dtype}
            )

            model, info = AutoModelForCausalLM.from_pretrained(
                self.name,
                output_loading_info=True,
                **dtype_kwargs,
                **kw
            )
        except TypeError:                      # 오래된 transformers 는 torch_dtype 이름을 쓴다
            model, info = AutoModelForCausalLM.from_pretrained(self.name, torch_dtype=dtype, output_loading_info=True,
                                                               **kw)
        # 체크포인트에서 찾지 못한 가중치는 무작위로 초기화된다 (오류 없이 실행되지만 결과가 의미 없음).
        # 예: Qwen3.5 처럼 비전 모델 체크포인트에서 텍스트 부분만 올릴 때 가중치 이름 변환이 맞지 않는 transformers 버전
        missing = sorted(map(str, (info or {}).get("missing_keys") or []))
        if missing:
            print(f"[HF] 경고: {self.name} 의 가중치 {len(missing)}개를 체크포인트에서 찾지 못해 무작위로 초기화했습니다 "
                  f"(예: {missing[:3]}). transformers 버전을 확인하세요.", flush=True)
        self.missing_keys = missing
        if not sharded:
            model.to(dev)
        model.eval()
        self.model, self.tokenizer = model, tok
        self.device = dev if not sharded else str(next(model.parameters()).device)
        return self

    # ------------------------------------------------------------------ 프롬프트
    def template_kwargs(self) -> Dict[str, Any]:
        """chat template 에 넘길 추가 인자. thinking 모드가 있는 모델(Qwen3.5 등)은 끈다: chat template 이
        enable_thinking 을 받으면 False 를 넘긴다. 다른 모델은 빈 dict (렌더링 결과가 그대로)."""
        tmpl = getattr(self.tokenizer, "chat_template", None)
        text = tmpl if isinstance(tmpl, str) else json.dumps(tmpl, default=str) if tmpl else ""
        return {"enable_thinking": False} if "enable_thinking" in text else {}

    def render(self, messages: List[Dict[str, str]], prefill: Optional[str] = None) -> str:
        """chat template 을 적용한 프롬프트 문자열.

        prefill 이 없으면 assistant 턴의 머리말까지 (모델이 새 턴을 시작).
        prefill 이 있으면 assistant 턴을 prefill 로 시작하고 닫지 않는다 (모델이 이어 쓴다)."""
        tok = self.tokenizer
        kw = self.template_kwargs()            # Qwen3.5 등: thinking 끔 (빈 <think></think> 뒤에서 답함)
        if prefill is None:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
        msgs = list(messages) + [{"role": "assistant", "content": prefill}]
        text = None
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False,
                                           continue_final_message=True, **kw)
        except (TypeError, ValueError):
            text = None
        if not isinstance(text, str) or not text.endswith(prefill):
            # C-IP 공식 코드와 같은 처리: 닫힌 턴으로 렌더링한 뒤 prefill 뒤에 붙은 턴 종료 문자열을 잘라 낸다
            full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, **kw)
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
        with self._lock:
            inputs = self._inputs(self.render(messages, prefill))
            n_prompt = inputs["input_ids"].shape[1]
            kw = self._gen_kwargs(max_new_tokens, temperature)
            if want_logits:
                kw.update(output_logits=True, return_dict_in_generate=True)
            with torch.no_grad():
                out = self.model.generate(**inputs, **kw)
            seq = out.sequences[0] if want_logits else out[0]
            new_ids = seq[n_prompt:].tolist()
            logits = [step[0].float().cpu() for step in out.logits] if want_logits else None
        return new_ids, logits, n_prompt

    def _extra_eos(self) -> Optional[List[int]]:
        """모델 설정의 eos 에 토크나이저의 eos(턴 끝 토큰)가 없으면 둘을 합친 목록, 이미 있으면 None (설정 그대로).
        Qwen3.5-9B 는 generation_config.json 이 없어 eos 가 <|endoftext|> 뿐이라, 이대로면 <|im_end|> 뒤로도
        max_new_tokens 까지 생성한다 (내용은 _content_ids 가 잘라 내지만 시간이 든다)."""
        eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        ids = [eos] if isinstance(eos, int) else [int(e) for e in (eos or [])]
        t = getattr(self.tokenizer, "eos_token_id", None)
        return ids + [int(t)] if (t is not None and int(t) not in ids) else None

    def _gen_kwargs(self, max_new_tokens: int, temperature: Optional[float]) -> Dict[str, Any]:
        kw: Dict[str, Any] = {"max_new_tokens": int(max_new_tokens), "pad_token_id": self.tokenizer.pad_token_id}
        eos = self._extra_eos()
        if eos:
            kw["eos_token_id"] = eos
        if temperature and temperature > 0:
            kw.update(do_sample=True, temperature=float(temperature))
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        return kw

    def generate_batch(self, requests: Sequence[Tuple[List[Dict[str, str]], int]],
                       temperature: Optional[float]) -> List[Tuple[List[int], int]]:
        """여러 요청을 왼쪽 패딩한 배치 하나로 생성. requests = [(messages, max_new_tokens), ...].

        반환: 요청마다 (새로 생성한 토큰 id 목록, 프롬프트 토큰 수). 토큰 목록은 그 요청의 max_new_tokens 로 자르며,
        턴 종료 토큰 뒤는 패딩이므로 ``HFChatClient._content_ids`` 처럼 첫 종료 토큰에서 끊어 쓴다."""
        import torch
        if len(requests) == 1:
            msgs, mx = requests[0]
            new_ids, _, n_prompt = self.generate(msgs, mx, temperature)
            return [(new_ids, n_prompt)]
        with self._lock:
            encs = [self._encode_text(self.render(msgs)) for msgs, _ in requests]
            limits = [int(mx) for _, mx in requests]
            width = max(map(len, encs))
            pad = self.tokenizer.pad_token_id
            ids = torch.tensor([[pad] * (width - len(e)) + e for e in encs], dtype=torch.long, device=self.device)
            mask = torch.tensor([[0] * (width - len(e)) + [1] * len(e) for e in encs], dtype=torch.long,
                                device=self.device)
            kw = self._gen_kwargs(max(limits), temperature)
            if len(set(limits)) > 1:      # 자기 상한에 닿은 행은 끝난 것으로 표시 (모든 행이 끝나면 배치가 끝남)
                from transformers import StoppingCriteriaList
                kw["stopping_criteria"] = StoppingCriteriaList([_row_max_new_tokens(width, limits, self.device)])
            with torch.no_grad():
                out = self.model.generate(input_ids=ids, attention_mask=mask, **kw)
            rows = out[:, width:].tolist()
        return [(row[:lim], len(e)) for row, lim, e in zip(rows, limits, encs)]

    def enable_batching(self, max_batch: int, gather_timeout: Optional[float] = None) -> "_Batcher":
        """``HFChatClient.chat()`` 요청을 모아 최대 max_batch 개씩 배치로 생성하도록 한다 (스레드 여러 개에서 호출할 때).
        케이스를 진행하는 스레드는 ``register_worker()`` / ``unregister_worker()`` 로 알려야 한다."""
        if self.batcher is None:
            self.batcher = _Batcher(self, max_batch, gather_timeout)
        return self.batcher

    def next_token_logits(self, messages: List[Dict[str, str]], prefill: Optional[str] = None):
        """프롬프트 바로 다음 토큰의 전체 어휘 logit (1차원 float32, cpu) 과 프롬프트 토큰 수."""
        import torch
        with self._lock:
            inputs = self._inputs(self.render(messages, prefill))
            with torch.no_grad():
                out = self.model(**inputs)
            return out.logits[0, -1].float().cpu(), inputs["input_ids"].shape[1]

    def continuation_logprobs(self, messages: List[Dict[str, str]], continuations: Sequence[str]):
        """assistant 턴이 시작된 직후(render(messages)) 각 문자열이 답으로 나올 로그확률을 토큰별로 (teacher forcing).

        문자열 토큰 = 그 문자열만 따로 토큰화한 것 (모델이 그 턴을 새로 쓰기 시작할 때와 같은 경계). 턴 종료 토큰은 넣지
        않는다 = "답이 이 문자열로 시작할 확률". 프롬프트는 한 번만 계산하고 KV 캐시를 잘라 가며 재사용한다
        (캐시를 자를 수 없는 모델은 문자열마다 전체를 다시 계산).
        반환: ([[(토큰 id, 로그확률), ...] 문자열마다], 프롬프트 토큰 수)"""
        import torch
        with self._lock:
            base = self._encode_text(self.render(messages))
            conts = [self._encode_text(c) for c in continuations]
            rows: List[List[Tuple[int, float]]] = []
            with torch.no_grad():
                first = self.model(input_ids=torch.tensor([base], dtype=torch.long, device=self.device), use_cache=True)
                cache = first.past_key_values
                head = torch.log_softmax(first.logits[0, -1].float(), dim=-1)     # 첫 토큰 위치의 분포
                del first
                for ids in conts:
                    if not ids:
                        rows.append([])
                        continue
                    if hasattr(cache, "crop"):
                        x = torch.tensor([ids], dtype=torch.long, device=self.device)
                        out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
                        cache.crop(-len(ids))       # 방금 붙인 토큰만 덜어 프롬프트까지로 되돌린다 (양수 길이는 최신 transformers 가 거부)
                        steps = [head] + list(torch.log_softmax(out.logits[0, :-1].float(), dim=-1))
                    else:
                        x = torch.tensor([base + ids], dtype=torch.long, device=self.device)
                        out = self.model(input_ids=x)
                        steps = list(torch.log_softmax(out.logits[0, len(base) - 1:-1].float(), dim=-1))
                    rows.append([(int(t), float(s[t])) for t, s in zip(ids, steps)])
        return rows, len(base)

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


def _row_max_new_tokens(prompt_width: int, limits: Sequence[int], device):
    """행마다 다른 max_new_tokens 를 적용하는 StoppingCriteria (transformers 4.39+ 는 행별 bool 텐서를 받는다)."""
    import torch
    from transformers import StoppingCriteria

    class RowMaxNewTokens(StoppingCriteria):
        def __init__(self):
            self.limits = torch.tensor(list(limits), dtype=torch.long, device=device)

        def __call__(self, input_ids, scores, **kwargs):
            return (input_ids.shape[-1] - prompt_width) >= self.limits

    return RowMaxNewTokens()


# 배치 생성기들이 함께 쓰는 상태. 작업 스레드(케이스를 진행하는 스레드)는 register_worker / unregister_worker 로
# 알리고, 생성기는 등록된 스레드가 모두 어떤 생성기에서 응답을 기다리게 될 때까지 요청을 모은다 (lockstep).
_COORD = threading.Condition()
_WORKERS = {"active": 0}
_BATCHERS: List["_Batcher"] = []


def register_worker() -> None:
    with _COORD:
        _WORKERS["active"] += 1


def unregister_worker() -> None:
    with _COORD:
        _WORKERS["active"] -= 1
        _COORD.notify_all()


def _n_waiting() -> int:
    return sum(len(b._pending) + b._inflight for b in _BATCHERS)


class _Request:
    __slots__ = ("messages", "max_new_tokens", "temperature", "order", "done", "result", "error")

    def __init__(self, messages, max_new_tokens, temperature):
        self.messages, self.max_new_tokens, self.temperature = messages, int(max_new_tokens), temperature
        self.order = threading.current_thread().name          # 배치 안의 행 순서를 실행마다 같게
        self.done = threading.Event()
        self.result: Optional[Tuple[str, int, int]] = None
        self.error: Optional[BaseException] = None


class _Batcher:
    """여러 스레드의 ``chat()`` 요청을 모아 ``HFModel.generate_batch`` 로 한 번에 생성하는 작업 스레드.

    요청이 들어오면 등록된 작업 스레드가 모두 응답을 기다리는 상태가 될 때까지 (또는 max_batch 개가 찰 때까지) 모은다.
    gather_timeout 이 None 이면 시간 제한 없이 기다리므로, 케이스를 스레드에 고정 배정하면 배치 구성이 실행마다 같다.
    토크나이저는 이 스레드에서만 쓴다 (fast tokenizer 는 여러 스레드가 동시에 쓰면 오류가 난다)."""

    def __init__(self, model: HFModel, max_batch: int, gather_timeout: Optional[float] = None):
        self.model = model
        self.max_batch = max(1, int(max_batch))
        self.gather_timeout = gather_timeout
        self._pending: List[_Request] = []
        self._inflight = 0
        self._thread: Optional[threading.Thread] = None
        self.batch_sizes: List[int] = []
        self.busy_sec = 0.0
        with _COORD:
            _BATCHERS.append(self)

    def stats(self) -> Dict[str, Any]:
        n = len(self.batch_sizes)
        return {"batches": n, "requests": sum(self.batch_sizes),
                "mean_batch_size": round(sum(self.batch_sizes) / n, 2) if n else 0,
                "max_batch_size": max(self.batch_sizes, default=0), "generate_sec": round(self.busy_sec, 1)}

    def submit(self, messages, max_new_tokens: int, temperature: Optional[float]) -> Tuple[str, int, int]:
        """반환: (응답 텍스트, 프롬프트 토큰 수, 생성 토큰 수)."""
        req = _Request(messages, max_new_tokens, temperature)
        with _COORD:
            if self._thread is None:
                self._thread = threading.Thread(target=self._loop, name="hf-batcher", daemon=True)
                self._thread.start()
            self._pending.append(req)
            _COORD.notify_all()
        req.done.wait()
        if req.error is not None:
            raise req.error
        return req.result

    def _take(self) -> List[_Request]:
        with _COORD:
            while not self._pending:
                _COORD.wait()
            deadline = None if self.gather_timeout is None else time.monotonic() + self.gather_timeout
            while len(self._pending) < self.max_batch and _n_waiting() < _WORKERS["active"]:
                left = None if deadline is None else deadline - time.monotonic()
                if left is not None and left <= 0:
                    break
                _COORD.wait(left)
            temp = self._pending[0].temperature                 # 온도가 같은 요청끼리만 묶는다
            batch = sorted((r for r in self._pending if r.temperature == temp), key=lambda r: r.order)
            batch = batch[: self.max_batch]
            for r in batch:
                self._pending.remove(r)
            self._inflight = len(batch)
        return batch

    def _run(self, batch: List[_Request]) -> None:
        import torch
        m = self.model
        try:
            outs = m.generate_batch([(r.messages, r.max_new_tokens) for r in batch], batch[0].temperature)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
            torch.cuda.empty_cache()                            # 메모리가 모자라면 반씩 나눠 다시
            half = len(batch) // 2
            self._run(batch[:half])
            self._run(batch[half:])
            return
        stop = m.stop_ids()
        with m._lock:               # 토크나이저는 한 번에 한 스레드만 (작업 스레드가 logit 을 읽으며 인코딩할 수 있다)
            for r, (new_ids, n_prompt) in zip(batch, outs):
                content: List[int] = []
                for tid in new_ids:
                    if tid in stop:
                        break
                    content.append(tid)
                n_new = min(len(content) + 1, len(new_ids))      # 종료 토큰까지 (bs=1 과 같은 집계)
                r.result = (m.tokenizer.decode(content, skip_special_tokens=True), n_prompt, n_new)

    def _loop(self) -> None:
        while True:
            batch = self._take()
            t = time.time()
            try:
                self._run(batch)
            except BaseException as exc:                        # noqa: BLE001  요청한 스레드에서 다시 raise
                for r in batch:
                    if r.result is None:
                        r.error = exc
            self.batch_sizes.append(len(batch))
            self.busy_sec += time.time() - t
            with _COORD:
                self._inflight = 0
                _COORD.notify_all()
            for r in batch:
                r.done.set()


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

    def __init__(self, shared: HFModel, temperature: Optional[float] = 0.0, max_calls_per_case: int = 0,
                 cache_greedy: bool = False):
        """cache_greedy: greedy(temperature 0) 호출에서 케이스 안의 같은 요청(메시지·max_tokens)은 다시 생성하지 않고
        처음 응답을 돌려준다. greedy 디코딩은 같은 입력에 같은 출력을 내므로 결과는 같고, 파싱 실패 후 같은 프롬프트로
        다시 묻는 재시도 같은 중복 생성만 없어진다. 호출 수·토큰 집계는 실제로 생성한 것처럼 그대로 센다."""
        self.shared = shared
        self.model = shared.name                  # LLMClient.model 과 같은 자리 (모델 이름)
        self.temperature = temperature
        self.max_calls_per_case = max_calls_per_case
        self.cache_greedy = cache_greedy
        self._cache: Dict[Tuple[str, int], Tuple[str, int, int]] = {}
        self._count_lock = threading.Lock()       # 호출 수·토큰 집계 (여러 스레드가 한 호출기를 같이 쓸 때)
        self.n_calls = self.prompt_tokens = self.completion_tokens = 0
        self.case_calls = 0
        self.cache_hits = 0

    def start_case(self) -> None:
        self.case_calls = 0
        self._cache.clear()

    def stats(self) -> Dict[str, int]:
        out = {"calls": self.n_calls, "prompt_tokens": self.prompt_tokens,
               "completion_tokens": self.completion_tokens}
        if self.cache_greedy:
            out["cache_hits"] = self.cache_hits
        return out

    def _count(self, n_prompt: int, n_new: int) -> None:
        with self._count_lock:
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
        max_new = max_tokens or 512
        key = None
        if self.cache_greedy and not (temp and temp > 0):
            key = (json.dumps(messages, ensure_ascii=False, sort_keys=True), int(max_new))
            hit = self._cache.get(key)
            if hit is not None:
                self.cache_hits += 1
                self._count(hit[1], hit[2])
                return hit[0]
        if m.batcher is not None:                 # 다른 스레드의 요청과 묶어 배치로 생성
            text, n_prompt, n_new = m.batcher.submit(messages, max_new, temp)
        else:
            with m._lock:                         # 생성과 디코딩을 한 스레드씩 (토크나이저는 동시에 쓰면 오류가 난다)
                new_ids, _, n_prompt = m.generate(messages, max_new, temp)
                text, n_new = m.tokenizer.decode(self._content_ids(new_ids), skip_special_tokens=True), len(new_ids)
        self._count(n_prompt, n_new)
        if key is not None:
            self._cache[key] = (text, n_prompt, n_new)
        return text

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
        with m._lock:                             # 생성 + 디코딩 (토크나이저는 한 번에 한 스레드만)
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

    def score_continuations(self, messages: List[Dict[str, str]], continuations: Sequence[str],
                            tag: str = "", meta: Optional[dict] = None) -> List[Dict[str, Any]]:
        """각 문자열이 assistant 답으로 나올 확률 (teacher forcing, 전체 어휘 softmax 기준). API 로는 구할 수 없는 값.
        반환: 문자열마다 {"text", "logprob": 토큰 로그확률의 합, "tokens": [(토큰, 확률) ...]}. 호출 1번으로 센다."""
        self._check_budget()
        m = self.shared.load()
        with m._lock:                             # 계산 + 디코딩 (토크나이저는 한 번에 한 스레드만)
            rows, n_prompt = m.continuation_logprobs(messages, continuations)
            self._count(n_prompt, 0)
            dec = m.tokenizer.decode
            return [{"text": text, "logprob": sum(lp for _, lp in row),
                     "tokens": [(dec([tid]), math.exp(lp)) for tid, lp in row]}
                    for text, row in zip(continuations, rows)]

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
        names = list(classes)
        with m._lock:                             # forward + 토큰화·디코딩 (토크나이저는 한 번에 한 스레드만)
            logits, n_prompt = m.next_token_logits(messages, prefill)
            ids = [m.class_token_id(prefill, c) for c in names]
            top_token = m.tokenizer.decode([int(torch.argmax(logits))])
        self._count(n_prompt, 0)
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
            "top_token": top_token,
        }
