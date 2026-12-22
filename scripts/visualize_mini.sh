#!/usr/bin/env bash
# Draw detection overlays, attention maps, and metric charts for the mini split.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COCO_MINI="${COCO_MINI:-/media/ygz/4A6C05796C056155/datasets/coco_mini}"
WEIGHTS="${WEIGHTS:-${ROOT}/weights/detr-r50-e632da11.pth}"
OUT="${OUT:-${ROOT}/outputs/viz}"

source /home/ygz/anaconda3/etc/profile.d/conda.sh
conda activate detr

python "${ROOT}/scripts/visualize_mini.py" \
  --coco_path "$COCO_MINI" \
  --weights "$WEIGHTS" \
  --eval_pth "${ROOT}/outputs/mini_eval/eval.pth" \
  --smoke_log "${ROOT}/outputs/mini_smoke/log.txt" \
  --output_dir "$OUT"
