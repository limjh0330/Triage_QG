#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="/workspace/Triage_QG"
VENV_DIR="/root/venvs/phi3"

# 1. 가상환경 생성
if [ ! -d "$VENV_DIR" ]; then
    python -m venv \
        --system-site-packages "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

# 2. Phi-3-small 의존성 설치
python -m pip install \
    -r "$PROJECT_DIR/sample_test/phi-3-small-requirements.txt"

# 3. FlashAttention wheel 호환 조건 확인
python - <<'PY'
import sys
import torch
import platform

assert sys.version_info[:2] == (3, 12), \
    "Python version mismatch"

assert torch.__version__.split("+")[0] == "2.8.0", \
    "PyTorch version mismatch"

assert torch.version.cuda == "12.9", \
    "CUDA version mismatch"

assert torch._C._GLIBCXX_USE_CXX11_ABI, \
    "CXX11 ABI mismatch"

assert platform.machine() == "x86_64", \
    "Architecture mismatch"

print("Wheel compatibility checks passed")
PY

# 4. FlashAttention 설치
python -m pip install --no-deps \
"https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"

# 5. Linux 유틸리티 설치
if ! command -v column >/dev/null 2>&1; then
    apt-get update
    apt-get install -y bsdextrautils
fi

# 6. 설치 결과 확인
python - <<'PY'
import torch
import transformers
import flash_attn

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("Transformers:", transformers.__version__)
print("FlashAttention:", flash_attn.__version__)

assert transformers.__version__ == "4.40.2"

print("Phi-3-small environment setup completed")
PY