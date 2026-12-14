#!/usr/bin/env bash
# qwen3.5-9b 의 선형 어텐션(Gated DeltaNet) 층을 빠른 GPU 커널로 돌리기 위한 설치·점검 스크립트.
# requirements.txt 를 설치한 기본 환경에서 실행한다 (phi3 가상환경 안에서 실행하지 않는다).
#   bash setup_qwen35.sh           설치 + 점검
#   bash setup_qwen35.sh --check   점검만
#
# 1. qwen-3.5-9b-requirements.txt: flash-linear-attention 0.6.1, triton 3.7.1
#    pip 가 "torch 2.8.0 requires triton==3.4.0 ... incompatible" 를 알리는 것은 예상된 것이다 (파일 머리말 참고).
# 2. causal-conv1d 1.7.0: 설치된 torch·CUDA·Python 에 맞게 미리 빌드된 wheel (GitHub release, CUDA 12.9 로 빌드돼 sm_120 포함).
#    맞는 wheel 이 없으면 소스 빌드 (--no-build-isolation, nvcc 필요).
# 3. 점검: 버전, GPU, causal-conv1d·fla 커널을 이 GPU 에서 돌려 torch 기준 구현과 비교.
#
# 실행할 때 hf_client 가 같은 조건을 다시 확인한다. 쓰면 위험한 커널(Blackwell 에서 triton<3.7.1 인 fla)이나 이 환경에서
# 돌지 않는 커널(causal-conv1d)은 막고 torch 구현을 쓴다. 환경 변수 TRIAGE_FLA=on|off 로 fla 를 강제로 켜거나 끌 수 있다.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ="$SCRIPT_DIR/qwen-3.5-9b-requirements.txt"
CAUSAL_CONV1D_VERSION="1.7.0"

if [[ "${VIRTUAL_ENV:-}" == *phi3* ]]; then
    echo "phi3 가상환경($VIRTUAL_ENV) 안입니다. deactivate 한 뒤 기본 환경에서 실행하세요." >&2
    exit 1
fi

if [[ "${1:-}" != "--check" ]]; then
    # 1. flash-linear-attention, triton
    python -m pip install -r "$REQ"

    # 2. causal-conv1d: 설치된 torch 에 맞는 wheel 주소
    CC_URL=$(python - "$CAUSAL_CONV1D_VERSION" <<'PY'
import platform, sys
import torch
ver = sys.argv[1]
if torch.version.cuda is None:
    sys.exit("torch 가 CUDA 빌드가 아닙니다 (causal-conv1d 는 NVIDIA GPU 용)")
t = torch.__version__.split("+")[0].split(".")
cu = torch.version.cuda.split(".")[0]
abi = str(torch._C._GLIBCXX_USE_CXX11_ABI).upper()
py = f"cp{sys.version_info.major}{sys.version_info.minor}"
name = f"causal_conv1d-{ver}+cu{cu}torch{t[0]}.{t[1]}cxx11abi{abi}-{py}-{py}-linux_{platform.machine()}.whl"
print(f"https://github.com/Dao-AILab/causal-conv1d/releases/download/v{ver}/{name.replace('+', '%2B')}")
PY
)
    echo "causal-conv1d wheel: $CC_URL"
    # --force-reinstall: 이전에 다른 torch 로 빌드돼 import 가 안 되는 causal-conv1d 를 덮어쓴다
    if ! python -m pip install --no-deps --force-reinstall "$CC_URL"; then
        echo "맞는 wheel 이 없어 소스에서 빌드합니다 (nvcc 필요, 몇 분 걸림)"
        python -m pip install --no-deps --force-reinstall --no-build-isolation "causal-conv1d==$CAUSAL_CONV1D_VERSION"
    fi
fi

# 3. 점검
python - <<'PY'
import sys
from importlib import metadata

import torch
import torch.nn.functional as F
from packaging.version import Version


def ver(*dists):
    for d in dists:
        try:
            return metadata.version(d)
        except metadata.PackageNotFoundError:
            pass
    return None


ok = True
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), Python {sys.version.split()[0]}")
for d in ("transformers", "triton", "flash-linear-attention", "fla-core", "causal-conv1d"):
    print(f"  {d:24s} {ver(d)}")
if not torch.cuda.is_available():
    sys.exit("FAIL: CUDA GPU 가 보이지 않습니다")
dev = "cuda:0"
cap = torch.cuda.get_device_capability(0)
print(f"GPU {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]})")

triton_v = ver("triton", "pytorch-triton")
if cap[0] in (10, 12) and (triton_v is None or Version(triton_v) < Version("3.7.1")):
    print(f"FAIL triton {triton_v}: Blackwell 에서 flash-linear-attention 은 triton>=3.7.1 이 필요합니다")
    ok = False
if Version(ver("transformers") or "0") < Version("5.6.2"):
    print(f"FAIL transformers {ver('transformers')}: flash-linear-attention 0.6.1 은 transformers>=5.6.2 가 필요합니다")
    ok = False

torch.manual_seed(0)
with torch.inference_mode():
    # causal-conv1d (Qwen3.5: kernel 4, silu) vs torch 의 depthwise conv1d
    try:
        from causal_conv1d import causal_conv1d_fn
        D, T, W = 256, 37, 4
        x = torch.randn(2, D, T, device=dev, dtype=torch.bfloat16)
        w = torch.randn(D, W, device=dev, dtype=torch.bfloat16)
        b = torch.randn(D, device=dev, dtype=torch.bfloat16)
        out = causal_conv1d_fn(x, w, b, activation="silu").float()
        ref = F.silu(F.conv1d(x.float(), w.float().unsqueeze(1), b.float(), padding=W - 1, groups=D)[..., :T])
        err = ((out - ref).abs().max() / ref.abs().max()).item()
        good = err < 2e-2
        print(f"{'OK  ' if good else 'FAIL'} causal-conv1d      상대 오차 {err:.2e}")
        ok &= good
    except Exception as exc:
        print(f"FAIL causal-conv1d      {type(exc).__name__}: {exc}")
        ok = False

    # flash-linear-attention GDN (prefill: chunk, 디코딩: fused_recurrent) vs fla 의 torch 기준 구현
    try:
        from fla.ops.gated_delta_rule import (chunk_gated_delta_rule, fused_recurrent_gated_delta_rule,
                                              naive_recurrent_gated_delta_rule)
        B, T, H, K, V = 1, 300, 4, 128, 128
        q = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1).to(torch.bfloat16)
        k = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1).to(torch.bfloat16)
        v = torch.randn(B, T, H, V, device=dev, dtype=torch.bfloat16)
        g = F.logsigmoid(torch.randn(B, T, H, device=dev))           # Qwen3.5 처럼 float32 log 감쇠
        beta = torch.sigmoid(torch.randn(B, T, H, device=dev)).to(torch.bfloat16)
        ref, _ = naive_recurrent_gated_delta_rule(q, k, v, beta, g)
        for name, fn in (("chunk", chunk_gated_delta_rule), ("fused_recurrent", fused_recurrent_gated_delta_rule)):
            o, _ = fn(q, k, v, g=g, beta=beta)
            torch.cuda.synchronize()
            err = ((o.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
            good = err < 5e-2
            print(f"{'OK  ' if good else 'FAIL'} fla {name:15s} 상대 오차 {err:.2e}")
            ok &= good
    except Exception as exc:
        print(f"FAIL flash-linear-attention {type(exc).__name__}: {exc}")
        ok = False

if ok:
    print("qwen3.5-9b 커널 점검 통과")
else:
    print("qwen3.5-9b 커널 점검 실패 (위 FAIL 참고). 실행은 된다: causal-conv1d 는 hf_client 가 돌려 보고 안 되면 끄고, "
          "fla 는 Blackwell 에서 triton<3.7.1 이면 끈다. fla 가 다른 이유로 FAIL 이면 TRIAGE_FLA=off 로 실행하세요.")
sys.exit(0 if ok else 1)
PY
