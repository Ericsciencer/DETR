#!/usr/bin/env bash
# Download COCO val2017 + annotations, then build a small train/val split
# that the official DETR loader can read unchanged.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/media/ygz/4A6C05796C056155/datasets}"
DOWNLOAD_DIR="${DATA_ROOT}/downloads"
COCO_FULL="${DATA_ROOT}/coco"
COCO_MINI="${DATA_ROOT}/coco_mini"
WEIGHTS="${ROOT}/weights/detr-r50-e632da11.pth"
NUM_TRAIN="${NUM_TRAIN:-800}"
NUM_VAL="${NUM_VAL:-200}"

mkdir -p "$DOWNLOAD_DIR" "$COCO_FULL/annotations" "$COCO_FULL/train2017" "$COCO_FULL/val2017" "${ROOT}/weights"

download() {
  local url="$1"
  local out="$2"
  local min_bytes="$3"
  if [ -f "$out" ] && [ "$(stat -c%s "$out")" -ge "$min_bytes" ]; then
    echo "already have $out"
    return
  fi
  echo "downloading $url"
  wget -c --timeout=30 --tries=5 -O "$out" "$url"
}

download "http://images.cocodataset.org/zips/val2017.zip" \
  "${DOWNLOAD_DIR}/val2017.zip" 800000000
download "http://images.cocodataset.org/annotations/annotations_trainval2017.zip" \
  "${DOWNLOAD_DIR}/annotations_trainval2017.zip" 250000000
download "https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth" \
  "$WEIGHTS" 160000000

if [ ! -d "${COCO_FULL}/val2017" ] || [ "$(find "${COCO_FULL}/val2017" -name '*.jpg' | wc -l)" -lt 5000 ]; then
  unzip -qo "${DOWNLOAD_DIR}/val2017.zip" -d "$COCO_FULL"
fi

if [ ! -f "${COCO_FULL}/annotations/instances_val2017.json" ]; then
  unzip -qo "${DOWNLOAD_DIR}/annotations_trainval2017.zip" -d "$COCO_FULL"
fi

# Official DETR expects train2017/ + instances_train2017.json.
# The mini set is sampled from val2017, so both splits live under coco_mini/.
source /home/ygz/anaconda3/etc/profile.d/conda.sh
conda activate detr
python "${ROOT}/scripts/prepare_coco_mini.py" \
  --src-images "${COCO_FULL}/val2017" \
  --src-ann "${COCO_FULL}/annotations/instances_val2017.json" \
  --dst "$COCO_MINI" \
  --num-train "$NUM_TRAIN" \
  --num-val "$NUM_VAL" \
  --copy

echo "Mini COCO ready at ${COCO_MINI}"
echo "Weights ready at ${WEIGHTS}"
