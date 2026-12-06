#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export UV_PROJECT_ENVIRONMENT=.venv
uv sync --python 3.15 --no-install-package torch
python_path=.venv/bin/python
if [[ -n ${ROCM_TORCH_BACKEND:-} ]]; then
    uv pip install --python "$python_path" --torch-backend "$ROCM_TORCH_BACKEND" \
        --reinstall-package torch 'torch>=2.9'
else
    # This PyTorch nightly publishes a wheel for CPython 3.15.
    uv pip install --python "$python_path" --index-url https://download.pytorch.org/whl/nightly/rocm10.2 \
        --reinstall-package torch 'torch==2.17.0.dev20261206+rocm10.2'
fi

"$python_path" - <<'PY'
import torch

if not torch.version.hip:
    raise SystemExit("Installed PyTorch does not have ROCm/HIP support.")

print(f"PyTorch {torch.__version__}, HIP {torch.version.hip}")
if torch.cuda.is_available():
    print(f"GPU ready for training: {torch.cuda.get_device_name(0)}")
else:
    print("PyTorch has ROCm support, but no GPU is visible. Automatic training will use CPU.")
PY
