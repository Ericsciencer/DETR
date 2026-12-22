#!/usr/bin/env bash
# Create / refresh the DETR conda environment.
# PyTorch CUDA wheels are large; if a matching local env already has them,
# this script reuses that install. Other packages come from Tsinghua PyPI.
set -euo pipefail

ENV_NAME="${ENV_NAME:-detr}"
PY_VER="${PY_VER:-3.10}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

source /home/ygz/anaconda3/etc/profile.d/conda.sh

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -n "$ENV_NAME" "python=${PY_VER}" -y
fi
conda activate "$ENV_NAME"

python -m pip install -i "$PIP_INDEX" --upgrade pip
python -m pip install -i "$PIP_INDEX" numpy pillow scipy matplotlib cython pycocotools tqdm

python - <<'PY'
import torch, torchvision
print("torch", torch.__version__, "torchvision", torchvision.__version__)
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
import pycocotools, scipy
print("pycocotools/scipy ok")
PY

echo "Environment ${ENV_NAME} is ready."
echo "Activate with: conda activate ${ENV_NAME}"
echo "Repo: ${ROOT}/detr"
