#!/usr/bin/env python3
"""Build a small COCO-format subset that official DETR can load unchanged.

The official loader expects:
    coco_path/
      train2017/
      val2017/
      annotations/instances_train2017.json
      annotations/instances_val2017.json

This script samples images from COCO val2017, then writes a mini split
with the original COCO category ids so DETR-R50 pretrained weights load
without changing the classification head.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-images", type=Path, required=True)
    parser.add_argument("--src-ann", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--num-train", type=int, default=320)
    parser.add_argument("--num-val", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy", action="store_true", help="copy images instead of symlink")
    return parser.parse_args()


def filter_split(coco, image_ids):
    image_ids = set(image_ids)
    images = [img for img in coco["images"] if img["id"] in image_ids]
    annotations = [
        ann
        for ann in coco["annotations"]
        if ann["image_id"] in image_ids and not ann.get("iscrowd", 0)
    ]
    return {
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
        "images": images,
        "annotations": annotations,
        "categories": coco["categories"],
    }


def link_or_copy(src: Path, dst: Path, copy: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        dst.write_bytes(src.read_bytes())
    else:
        os.symlink(src.resolve(), dst)


def main():
    args = parse_args()
    with args.src_ann.open() as f:
        coco = json.load(f)

    anns_by_image = defaultdict(list)
    for ann in coco["annotations"]:
        if not ann.get("iscrowd", 0):
            anns_by_image[ann["image_id"]].append(ann)

    candidates = [
        img
        for img in coco["images"]
        if anns_by_image[img["id"]] and (args.src_images / img["file_name"]).exists()
    ]
    rng = random.Random(args.seed)
    rng.shuffle(candidates)

    need = args.num_train + args.num_val
    if len(candidates) < need:
        raise SystemExit(f"only {len(candidates)} usable images, need {need}")

    train_imgs = candidates[: args.num_train]
    val_imgs = candidates[args.num_train : need]

    splits = {
        "train": (train_imgs, args.dst / "train2017", args.dst / "annotations" / "instances_train2017.json"),
        "val": (val_imgs, args.dst / "val2017", args.dst / "annotations" / "instances_val2017.json"),
    }

    (args.dst / "annotations").mkdir(parents=True, exist_ok=True)
    for split, (images, img_dir, ann_path) in splits.items():
        img_dir.mkdir(parents=True, exist_ok=True)
        for img in images:
            link_or_copy(args.src_images / img["file_name"], img_dir / img["file_name"], args.copy)
        subset = filter_split(coco, [img["id"] for img in images])
        with ann_path.open("w") as f:
            json.dump(subset, f)
        print(
            f"{split}: {len(subset['images'])} images, "
            f"{len(subset['annotations'])} boxes -> {ann_path}"
        )


if __name__ == "__main__":
    main()
