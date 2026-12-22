#!/usr/bin/env bash
# Fine-tune official DETR-R50 on the mini COCO split.
# batch_size=1 fits an 8GB laptop GPU; image size stays at the paper default.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COCO_MINI="${COCO_MINI:-/media/ygz/4A6C05796C056155/datasets/coco_mini}"
WEIGHTS="${WEIGHTS:-${ROOT}/weights/detr-r50-e632da11.pth}"
OUT="${OUT:-${ROOT}/outputs/mini_r50}"
EPOCHS="${EPOCHS:-20}"
LR_DROP="${LR_DROP:-15}"

source /home/ygz/anaconda3/etc/profile.d/conda.sh
conda activate detr

cd "${ROOT}/detr"
python main.py \
  --coco_path "$COCO_MINI" \
  --batch_size 1 \
  --epochs "$EPOCHS" \
  --lr_drop "$LR_DROP" \
  --lr 1e-5 \
  --lr_backbone 1e-6 \
  --num_workers 0 \
  --resume "$WEIGHTS" \
  --output_dir "$OUT"
