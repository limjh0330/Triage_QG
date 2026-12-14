#!/usr/bin/env bash
# qwen3.5-9b 의 선형 어텐션(Gated DeltaNet) 층을 빠른 GPU 커널로 돌리기 위한 설치·점검 스크립트.
# setup_phi3.sh 처럼 --system-site-packages 가상환경(기본 /root/venvs/qwen3.5_9, QWEN35_VENV 로 바꿈)을 만들어 그 안에 설치한다.
# torch·transformers 등은 기본 환경(requirements.txt)의 것을 그대로 쓰고, triton 만 가상환경 안에서 3.7.1 로 덮어써
# 기본 환경과 phi3 가상환경의 triton 3.4.0 은 그대로 둔다.
#   bash setup_qwen35.sh           설치 + 점검
#   bash setup_qwen35.sh --check   점검만
# qwen3.5-9b 실행은 이 가상환경에서:
#   source /root/venvs/qwen3.5_9/bin/activate      (또는 bash run_shell.sh --python /root/venvs/qwen3.5_9/bin/python ...)
#
# 1. qwen-3.5-9b-requirements.txt: flash-linear-attention 0.6.1, triton 3.7.1
#    torch 2.8.0 이 triton==3.4.0 을 고정해 두어 pip 가 설치 끝에 "ERROR: ... torch 2.8.0+cu129 requires triton==3.4.0 ...
#    incompatible" 를 출력한다. 설치가 끝난 뒤 내는 안내라 설치는 성공한 것이다 (pip 도 성공으로 끝남).
#    이 프로젝트는 torch.compile 을 쓰지 않아 torch 가 triton 을 쓰지 않는다. 그래서 --no-warn-conflicts 로 그 안내를 끈다.
#    "Not uninstalling triton at .../dist-packages, outside environment" 는 기본 환경의 3.4.0 을 지우지 않는다는 뜻으로 정상이다
#    (가상환경 안의 3.7.1 이 먼저 import 된다).
# 2. causal-conv1d 1.7.0: 설치된 torch·CUDA·Python 에 맞게 미리 빌드된 wheel (GitHub release, CUDA 12.9 로 빌드돼 sm_120 포함).
#    맞는 wheel 이 없으면 소스 빌드 (--no-build-isolation, nvcc 필요).
# 3. 점검: 버전, GPU, causal-conv1d·fla 커널을 이 GPU 에서 돌려 torch 기준 구현과 비교.
#
# 실행할 때 hf_client 가 같은 조건을 다시 확인한다. 쓰면 위험한 커널(Blackwell 에서 triton<3.7.1 인 fla)이나 이 환경에서
# 돌지 않는 커널(causal-conv1d)은 막고 torch 구현을 쓴다. 환경 변수 TRIAGE_FLA=on|off 로 fla 를 강제로 켜거나 끌 수 있다.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ="$SCRIPT_DIR/qwen-3.5-9b-requirements.txt"
VENV_DIR="${QWEN35_VENV:-/root/venvs/qwen3.5_9}"
CAUSAL_CONV1D_VERSION="1.7.0"

# 0. 가상환경 (없으면 만든다. 기본 환경의 패키지를 그대로 보도록 --system-site-packages)
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv --system-site-packages "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
echo "가상환경: $VENV_DIR ($(python --version))"

if [[ "${1:-}" != "--check" ]]; then
    # 1. flash-linear-attention, triton (torch 2.8.0 의 triton 고정과의 충돌 안내는 끔: 위 설명 참고)
    python -m pip install --no-warn-conflicts -r "$REQ"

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

try:                       # 실제로 import 되는 triton (가상환경의 3.7.1 이 기본 환경의 3.4.0 보다 먼저여야 함)
    import triton
    triton_v = triton.__version__
    print(f"triton import: {triton_v} ({triton.__file__})")
except Exception as exc:
    triton_v = None
    print(f"triton import 실패: {type(exc).__name__}: {exc}")
if cap[0] in (10, 12) and (triton_v is None or Version(triton_v) < Version("3.7.1")):
    print(f"FAIL triton {triton_v}: Blackwell 에서 flash-linear-attention 은 triton>=3.7.1 이 필요합니다 "
          f"(가상환경 {sys.prefix} 이 켜져 있는지 확인)")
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
