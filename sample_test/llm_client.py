"""OpenAI 호출기 + .env 로더.

* sample_test/.env 의 OPENAI_API_KEY 를 읽어 사용 (.env 값이 셸 환경변수보다 우선)
* 기본 모델 gpt-6-luna, reasoning.effort = none (Chat Completions 의 ``reasoning_effort`` 로 전송)
* 모델이 거부하는 파라미터(temperature / max_tokens ...)는 400 응답을 보고 빼고 재시도
* rate limit / 네트워크 오류는 지수 백오프 재시도. rate limit 은 서버가 알려 준 Retry-After 를 따르고, 같은 연결을 쓰는
  호출기(clone)들이 그동안 함께 쉰다 (케이스를 동시에 진행할 때 요청이 몰려 계속 거절되는 것을 막는다)
* 여러 스레드에서 동시에 불러도 된다 (집계는 잠금으로 보호). 케이스를 동시에 진행할 때는 ``clone()`` 으로 케이스 묶음마다
  호출기를 따로 만든다: 연결과 모델이 알려 준 제약은 함께 쓰고, 호출 수·케이스별 상한은 따로 센다
* 케이스별 호출 수 상한(BudgetExceeded)으로 파싱 실패 재시도 폭주를 막음
* ``chat_logprobs()`` : 다음 토큰의 확률 분포(top_logprobs)를 읽음. 모델이 logprobs 를 거부하면 LogprobsUnsupported
  - top_logprobs 상한(예: gpt-6-luna 는 5)을 넘으면 오류 문장에서 상한을 읽어 줄여서 다시 요청
  - 응답에 토큰 logprobs 가 없으면 출력 토큰 한도를 늘리거나 같은 요청을 다시 보내고, 끝내 없으면 응답 상태를 오류에 적음
"""
from __future__ import annotations

import math
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_REASONING_EFFORT = "none"
LOGPROB_ATTEMPTS = 3                  # chat_logprobs: 토큰 logprobs 가 비어 왔을 때 다시 시도하는 횟수 (첫 요청 포함)
RATE_LIMIT_RETRIES = 12               # rate limit(429) 은 max_retries 보다 오래 버틴다 (동시 요청이 많을 때 잠깐씩 걸린다)


class BudgetExceeded(BaseException):
    """케이스당 LLM 호출 상한 초과. (원본 코드의 ``except Exception`` 재시도를 뚫고 나가도록 BaseException)"""


class LogprobsUnsupported(RuntimeError):
    """모델/엔드포인트가 logprobs 를 받지 않거나 응답에 logprobs 가 없을 때."""


def load_env(path: Optional[str] = None, override: bool = True) -> Dict[str, str]:
    """``KEY=VALUE`` 형식의 .env 를 읽어 os.environ 에 넣는다. 빈 값은 무시."""
    p = Path(path) if path else HERE / ".env"
    loaded: Dict[str, str] = {}
    if not p.exists():
        return loaded
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
        else:
            val = val.split(" #", 1)[0].strip()
        if not val:
            continue
        if override or key not in os.environ:
            os.environ[key] = val
        loaded[key] = val
    return loaded


def _retry_after(exc) -> Optional[float]:
    """rate limit 응답의 Retry-After 헤더(초). 없거나 읽지 못하면 None. 너무 길면 120초로 자른다."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    for name in ("retry-after-ms", "retry-after"):
        try:
            value = float(headers.get(name))
        except (TypeError, ValueError):
            continue
        return max(0.0, min(120.0, value / 1000.0 if name.endswith("ms") else value))
    return None


class LLMClient:
    def __init__(self, model: str = DEFAULT_MODEL, reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
                 temperature: Optional[float] = 0.0, api_key: Optional[str] = None,
                 base_url: Optional[str] = None, max_retries: int = 6, timeout: float = 120.0,
                 max_calls_per_case: int = 0):
        self.model = model
        self.reasoning_effort = reasoning_effort or None
        self.temperature = temperature
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL") or None
        self.max_retries = max_retries
        self.timeout = timeout
        self.max_calls_per_case = max_calls_per_case
        self._client = None
        self._disabled: set = set()
        # clone() 으로 만든 호출기들이 함께 쓰는 값
        #   max_top_logprobs   : 모델이 알려 준 top_logprobs 상한 (400 응답에서 읽음)
        #   logprob_min_tokens : 토큰 logprobs 를 받는 데 필요했던 출력 토큰 한도 (잘림을 겪은 뒤 기억)
        #   cooldown_until     : rate limit 을 만난 뒤 이 시각(time.time())까지는 새 요청을 보내지 않는다
        self._shared: Dict[str, Any] = {"max_top_logprobs": None, "logprob_min_tokens": 0, "cooldown_until": 0.0}
        self._lock = threading.Lock()                    # 호출 수·토큰 집계 (여러 스레드가 한 호출기를 같이 쓸 때)
        self.n_calls = self.prompt_tokens = self.completion_tokens = 0
        self.case_calls = 0

    # ------------------------------------------------------------------ helpers
    @property
    def max_top_logprobs(self) -> Optional[int]:
        return self._shared["max_top_logprobs"]

    @max_top_logprobs.setter
    def max_top_logprobs(self, value: Optional[int]) -> None:
        self._shared["max_top_logprobs"] = value

    @property
    def logprob_min_tokens(self) -> int:
        return self._shared["logprob_min_tokens"]

    @logprob_min_tokens.setter
    def logprob_min_tokens(self, value: int) -> None:
        self._shared["logprob_min_tokens"] = value

    def clone(self, temperature: Any = "same") -> "LLMClient":
        """같은 연결(OpenAI client)과 모델이 알려 준 제약(뺀 파라미터, top_logprobs 상한, rate limit 대기)을 함께 쓰는
        새 호출기. 호출 수·토큰·케이스별 호출 상한은 따로 센다. 케이스를 동시에 진행할 때 케이스 묶음마다 하나씩 만든다."""
        other = LLMClient(model=self.model, reasoning_effort=self.reasoning_effort,
                          temperature=self.temperature if temperature == "same" else temperature,
                          api_key=self.api_key, base_url=self.base_url, max_retries=self.max_retries,
                          timeout=self.timeout, max_calls_per_case=self.max_calls_per_case)
        other._client = self.client
        other._disabled = self._disabled
        other._shared = self._shared
        return other

    @property
    def client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise SystemExit("openai 패키지가 필요합니다:  pip install -r requirements.txt") from exc
            if not self.api_key:
                raise SystemExit(f"OPENAI_API_KEY 가 비어 있습니다. {HERE / '.env'} 에 키를 넣어 주세요.")
            kw: Dict[str, Any] = {"api_key": self.api_key, "timeout": self.timeout, "max_retries": 0}
            if self.base_url:
                kw["base_url"] = self.base_url
            self._client = OpenAI(**kw)
        return self._client

    def start_case(self) -> None:
        self.case_calls = 0

    def stats(self) -> Dict[str, int]:
        return {"calls": self.n_calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens}

    def _build(self, messages, max_tokens, temperature, top_logprobs: Optional[int] = None) -> Dict[str, Any]:
        kw: Dict[str, Any] = {"model": self.model, "messages": messages}
        temp = self.temperature if temperature is None else temperature
        if temp is not None and "temperature" not in self._disabled:
            kw["temperature"] = temp
        if max_tokens:
            name = "max_tokens" if "max_completion_tokens" in self._disabled else "max_completion_tokens"
            kw[name] = int(max_tokens)
        if top_logprobs:
            kw["logprobs"] = True
            kw["top_logprobs"] = min(int(top_logprobs), self.max_top_logprobs or int(top_logprobs))
        if self.reasoning_effort and "reasoning_effort" not in self._disabled:
            # reasoning.effort = none. extra_body 로 보내 SDK 버전과 무관하게 전달
            kw["extra_body"] = {"reasoning_effort": self.reasoning_effort}
        return kw

    def _drop_unsupported(self, msg: str, kw: Dict[str, Any]) -> bool:
        m = msg.lower()
        limit = re.search(r"top_logprobs.*?less than or equal to (\d+)", m)
        if "top_logprobs" in kw and limit and int(limit.group(1)) < kw["top_logprobs"]:
            # 예: "Invalid value for 'top_logprobs': must be less than or equal to 5." → 상한으로 줄여 다시 요청
            self.max_top_logprobs = kw["top_logprobs"] = int(limit.group(1))
            print(f"[LLM:{self.model}] top_logprobs 상한이 {self.max_top_logprobs} → 줄여서 재시도")
            return True
        if "logprobs" in kw and "logprob" in m:
            # reasoning 검사보다 먼저 본다: 오류 문장에 'reasoning' 이 함께 나와도 reasoning_effort 를 빼지 않도록
            self._disabled.add("logprobs")
            raise LogprobsUnsupported(f"{self.model}: {msg[:300]}")
        if "max_tokens" in kw and "max_tokens" in m:
            kw["max_completion_tokens"] = kw.pop("max_tokens")
            self._disabled.discard("max_completion_tokens")
            return True
        if "max_completion_tokens" in kw and "max_completion_tokens" in m:
            kw["max_tokens"] = kw.pop("max_completion_tokens")
            self._disabled.add("max_completion_tokens")
            return True
        if "temperature" in kw and "temperature" in m:
            kw.pop("temperature")
            self._disabled.add("temperature")
            print(f"[LLM:{self.model}] temperature 미지원 → 빼고 재시도")
            return True
        if "reasoning" in m and "extra_body" in kw:
            kw.pop("extra_body")
            self._disabled.add("reasoning_effort")
            print(f"[LLM:{self.model}] 경고: reasoning_effort={self.reasoning_effort!r} 가 거부되어 빼고 호출합니다: {msg[:200]}")
            return True
        return False

    # ------------------------------------------------------------------ main
    def _request(self, kw: Dict[str, Any]):
        """요청 1건을 보내 응답 객체를 돌려준다. 미지원 파라미터 제거, 백오프 재시도, 호출 수·토큰 집계 포함."""
        if self.max_calls_per_case and self.case_calls >= self.max_calls_per_case:
            raise BudgetExceeded(f"케이스당 LLM 호출 상한({self.max_calls_per_case}) 초과")
        import openai
        attempt = fixes = limited = 0
        while True:
            wait = self._shared["cooldown_until"] - time.time()      # 다른 스레드가 rate limit 을 만났으면 함께 쉰다
            if wait > 0:
                time.sleep(wait + random.random())
            try:
                resp = self.client.chat.completions.create(**kw)
                break
            except openai.BadRequestError as e:
                if fixes < 4 and self._drop_unsupported(str(e), kw):
                    fixes += 1
                    continue
                raise
            except openai.RateLimitError as e:
                if "insufficient_quota" in str(e):                   # 한도 소진은 기다려도 풀리지 않는다
                    raise
                limited += 1
                if limited > max(self.max_retries, RATE_LIMIT_RETRIES):
                    raise
                delay = _retry_after(e)
                if delay is None:
                    delay = min(60.0, 2 ** min(limited, 6) + random.random())
                until = time.time() + delay
                first = until > self._shared["cooldown_until"] + 1.0  # 같은 대기를 스레드마다 다시 알리지 않는다
                self._shared["cooldown_until"] = max(self._shared["cooldown_until"], until)
                if first:
                    print(f"[LLM:{self.model}] RateLimitError → {delay:.1f}s 동안 요청을 멈춤 "
                          f"(이 요청의 재시도 {limited}/{max(self.max_retries, RATE_LIMIT_RETRIES)})", flush=True)
            except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
                attempt += 1
                if attempt > self.max_retries:
                    raise
                delay = min(60.0, 2 ** attempt + random.random())
                print(f"[LLM:{self.model}] {type(e).__name__} → {delay:.1f}s 후 재시도 ({attempt}/{self.max_retries})",
                      flush=True)
                time.sleep(delay)
        usage = getattr(resp, "usage", None)
        with self._lock:
            self.n_calls += 1
            self.case_calls += 1
            self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
        return resp

    def chat(self, messages: List[Dict[str, str]], max_tokens: Optional[int] = None,
             temperature: Optional[float] = None, tag: str = "", meta: Optional[dict] = None) -> str:
        """messages -> 응답 텍스트. ``meta`` 는 mock 전용(실제 호출에서는 무시)."""
        resp = self._request(self._build(messages, max_tokens, temperature))
        return (resp.choices[0].message.content or "") if resp.choices else ""

    def chat_logprobs(self, messages: List[Dict[str, str]], max_tokens: int = 16, top_logprobs: int = 20,
                      temperature: Optional[float] = None, tag: str = "", meta: Optional[dict] = None):
        """다음 토큰의 확률 분포를 읽는다 (EIG / EIS 참고 코드의 ``get_log_probs`` 에 해당).

        반환: (응답 텍스트, 생성 위치별 기록 목록). 위치 기록 = ``{"token": 실제로 생성된 토큰, "prob": 그 확률,
        "top": {토큰: 확률}}`` 이고 확률 = exp(logprob), ``top`` 은 그 위치의 상위 ``top_logprobs`` 개다.

        요청은 받아들여졌는데(200) 응답에 토큰 logprobs 가 없는 경우가 있다:
          * 출력이 토큰 한도에서 잘려(finish_reason=length) 보이는 토큰이 하나도 없을 때 → 한도를 4배로 늘려 다시 요청하고,
            성공한 한도를 기억해 다음 호출부터 그 값으로 시작한다
          * 그 외 (간헐적으로 logprobs 가 null 로 오는 경우) → 같은 요청을 다시 보낸다
        LOGPROB_ATTEMPTS 번 안에 받지 못하면 마지막 응답의 상태를 적어 LogprobsUnsupported 를 올린다.
        모델이 logprobs 파라미터 자체를 거부하면(400) 바로 LogprobsUnsupported."""
        if "logprobs" in self._disabled:
            raise LogprobsUnsupported(f"{self.model}: logprobs 미지원 (이전 호출에서 거부됨)")
        budget = max(int(max_tokens), self.logprob_min_tokens)
        choice, content, state = None, None, ""
        for attempt in range(LOGPROB_ATTEMPTS):
            resp = self._request(self._build(messages, budget, temperature, top_logprobs=top_logprobs))
            choice = resp.choices[0] if resp.choices else None
            content = getattr(getattr(choice, "logprobs", None), "content", None)
            if content:
                if attempt and budget > max_tokens:
                    self.logprob_min_tokens = budget
                break
            usage = getattr(resp, "usage", None)
            details = getattr(usage, "completion_tokens_details", None)
            finish = getattr(choice, "finish_reason", None)
            state = (f"finish_reason={finish}, content={(getattr(getattr(choice, 'message', None), 'content', None) or '')[:40]!r}, "
                     f"completion_tokens={getattr(usage, 'completion_tokens', None)}, "
                     f"reasoning_tokens={getattr(details, 'reasoning_tokens', None)}, 출력 토큰 한도={budget}, "
                     f"logprobs={'null' if getattr(choice, 'logprobs', None) is None else '빈 목록'}")
            if attempt + 1 < LOGPROB_ATTEMPTS:
                if finish == "length":
                    budget *= 4
                print(f"[LLM:{self.model}] 응답에 토큰 logprobs 가 없음 ({state}) → 출력 토큰 한도 {budget} 로 다시 요청")
        if not content:
            raise LogprobsUnsupported(f"{self.model}: 응답에 logprobs 가 없음 ({state})")
        positions: List[Dict[str, Any]] = []
        for pos in content:
            top = {e.token: math.exp(e.logprob) for e in (getattr(pos, "top_logprobs", None) or [])}
            prob = math.exp(pos.logprob)
            top.setdefault(pos.token, prob)                      # 생성된 토큰이 top 목록에 없을 때
            positions.append({"token": pos.token, "prob": prob, "top": top})
        return (choice.message.content or ""), positions
