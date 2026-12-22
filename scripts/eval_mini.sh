#!/usr/bin/env bash
# Evaluate a checkpoint on the mini COCO val split.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COCO_MINI="${COCO_MINI:-/media/ygz/4A6C05796C056155/datasets/coco_mini}"
WEIGHTS="${1:-${ROOT}/weights/detr-r50-e632da11.pth}"
OUT="${OUT:-${ROOT}/outputs/mini_eval}"

source /home/ygz/anaconda3/etc/profile.d/conda.sh
conda activate detr

cd "${ROOT}/detr"
python main.py \
  --coco_path "$COCO_MINI" \
  --batch_size 1 \
  --num_workers 0 \
  --no_aux_loss \
  --eval \
  --resume "$WEIGHTS" \
  --output_dir "$OUT"
