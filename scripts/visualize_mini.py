#!/usr/bin/env python3
"""Generate DETR mini-repro figures: detections, attention, and COCO metrics."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as TVT
from PIL import Image, ImageDraw, ImageFont
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "detr"))

from models import build_model  # noqa: E402
from models.detr import PostProcess  # noqa: E402
from util.misc import nested_tensor_from_tensor_list  # noqa: E402

COCO_CLASSES = [
    "N/A", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "N/A",
    "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
    "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "N/A", "backpack",
    "umbrella", "N/A", "N/A", "handbag", "tie", "suitcase", "frisbee", "skis",
    "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "N/A", "wine glass",
    "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "N/A", "dining table", "N/A",
    "N/A", "toilet", "N/A", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "N/A", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]
assert len(COCO_CLASSES) == 91

SAMPLE_FILES = [
    "000000006894.jpg",  # person, elephant
    "000000241326.jpg",  # dog, cat, couch
    "000000434479.jpg",  # pizza
    "000000143931.jpg",  # bus, person
    "000000497867.jpg",  # bus, people
    "000000451879.jpg",  # baseball
    "000000108026.jpg",  # person, laptop
    "000000409424.jpg",  # fruit
    "000000286708.jpg",  # cat
    "000000431896.jpg",  # train
    "000000434459.jpg",  # crowded scene
]

ATTN_FILES = ["000000006894.jpg", "000000241326.jpg", "000000143931.jpg"]

GT_COLOR = (46, 160, 67)
PRED_COLOR = (220, 70, 70)
PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
    (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200), (128, 0, 0),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--coco_path", default="/media/ygz/4A6C05796C056155/datasets/coco_mini")
    p.add_argument("--weights", default=str(ROOT / "weights" / "detr-r50-e632da11.pth"))
    p.add_argument("--eval_pth", default=str(ROOT / "outputs" / "mini_eval" / "eval.pth"))
    p.add_argument("--smoke_log", default=str(ROOT / "outputs" / "mini_smoke" / "log.txt"))
    p.add_argument("--output_dir", default=str(ROOT / "outputs" / "viz"))
    p.add_argument("--score_thr", type=float, default=0.7)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def setup_matplotlib():
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["savefig.dpi"] = 140
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25


def load_font(size: int):
    path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if path.exists():
        return ImageFont.truetype(str(path), size=size, index=0)
    return ImageFont.load_default()


def class_name(cid: int) -> str:
    if 0 <= cid < len(COCO_CLASSES):
        return COCO_CLASSES[cid]
    return str(cid)


def color_for(cid: int):
    return PALETTE[cid % len(PALETTE)]


class ModelArgs:
    dataset_file = "coco"
    device = "cuda"
    backbone = "resnet50"
    dilation = False
    position_embedding = "sine"
    hidden_dim = 256
    dropout = 0.1
    nheads = 8
    dim_feedforward = 2048
    enc_layers = 6
    dec_layers = 6
    pre_norm = False
    num_queries = 100
    aux_loss = False
    masks = False
    lr_backbone = 1e-5
    bbox_loss_coef = 5
    giou_loss_coef = 2
    mask_loss_coef = 1
    dice_loss_coef = 1
    eos_coef = 0.1
    set_cost_class = 1
    set_cost_bbox = 5
    set_cost_giou = 2


def load_model(weights: str, device: torch.device):
    args = ModelArgs()
    args.device = str(device)
    model, _, _ = build_model(args)
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model


def resize_for_detr(img: Image.Image, short=800, max_size=1333) -> Image.Image:
    w, h = img.size
    scale = short / min(w, h)
    if max(w, h) * scale > max_size:
        scale = max_size / max(w, h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    return img.resize((nw, nh), Image.BILINEAR)


def preprocess(img: Image.Image, device: torch.device):
    resized = resize_for_detr(img.convert("RGB"))
    tensor = TVT.Compose([
        TVT.ToTensor(),
        TVT.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])(resized)
    return nested_tensor_from_tensor_list([tensor.to(device)]), resized.size


@torch.no_grad()
def predict(model, img: Image.Image, device: torch.device, score_thr: float):
    samples, _ = preprocess(img, device)
    outputs = model(samples)
    orig_size = torch.tensor([[img.size[1], img.size[0]]], device=device)
    result = PostProcess()(outputs, orig_size)[0]
    keep = result["scores"] >= score_thr
    boxes = result["boxes"][keep].cpu().numpy()
    labels = result["labels"][keep].cpu().numpy()
    scores = result["scores"][keep].cpu().numpy()
    return boxes, labels, scores, outputs


def draw_boxes(img: Image.Image, boxes, labels, scores=None, title="", color=None):
    canvas = img.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = load_font(max(14, img.size[0] // 40))
    title_font = load_font(max(16, img.size[0] // 32))
    for i, (box, lab) in enumerate(zip(boxes, labels)):
        x0, y0, x1, y1 = [float(v) for v in box]
        c = color if color is not None else color_for(int(lab))
        width = max(2, img.size[0] // 220)
        draw.rectangle([x0, y0, x1, y1], outline=c, width=width)
        name = class_name(int(lab))
        text = name if scores is None else f"{name} {float(scores[i]):.2f}"
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, y0 - th - 4)
        draw.rectangle([x0, ty, x0 + tw + 6, ty + th + 4], fill=c)
        draw.text((x0 + 3, ty + 1), text, fill=(255, 255, 255), font=font)
    if title:
        draw.rectangle([0, 0, canvas.size[0], 28], fill=(20, 20, 20))
        draw.text((8, 4), title, fill=(255, 255, 255), font=title_font)
    return canvas


def hstack(images, pad=8, bg=(245, 245, 245)):
    h = max(im.size[1] for im in images)
    resized = []
    for im in images:
        if im.size[1] != h:
            w = int(round(im.size[0] * h / im.size[1]))
            im = im.resize((w, h), Image.BILINEAR)
        resized.append(im)
    w = sum(im.size[0] for im in resized) + pad * (len(resized) - 1)
    canvas = Image.new("RGB", (w, h), bg)
    x = 0
    for im in resized:
        canvas.paste(im, (x, 0))
        x += im.size[0] + pad
    return canvas


def vstack(images, pad=8, bg=(245, 245, 245)):
    w = max(im.size[0] for im in images)
    resized = []
    for im in images:
        if im.size[0] != w:
            h = int(round(im.size[1] * w / im.size[0]))
            im = im.resize((w, h), Image.BILINEAR)
        resized.append(im)
    h = sum(im.size[1] for im in resized) + pad * (len(resized) - 1)
    canvas = Image.new("RGB", (w, h), bg)
    y = 0
    for im in resized:
        canvas.paste(im, (0, y))
        y += im.size[1] + pad
    return canvas


def load_gt(coco: COCO, file_name: str):
    img_ids = coco.getImgIds()
    info = None
    for iid in img_ids:
        rec = coco.loadImgs(iid)[0]
        if rec["file_name"] == file_name:
            info = rec
            break
    if info is None:
        raise FileNotFoundError(file_name)
    anns = coco.loadAnns(coco.getAnnIds(imgIds=info["id"], iscrowd=False))
    boxes, labels = [], []
    for a in anns:
        x, y, w, h = a["bbox"]
        boxes.append([x, y, x + w, y + h])
        labels.append(a["category_id"])
    return info, np.array(boxes, dtype=np.float32).reshape(-1, 4), np.array(labels, dtype=np.int64)


def save_compare(img, gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores, out_path: Path, stem: str):
    left = draw_boxes(img, gt_boxes, gt_labels, title=f"{stem}  GT  ({len(gt_boxes)})", color=GT_COLOR)
    right = draw_boxes(
        img, pred_boxes, pred_labels, pred_scores,
        title=f"{stem}  DETR  ({len(pred_boxes)})", color=PRED_COLOR,
    )
    pair = hstack([left, right])
    pair.save(out_path, quality=92)
    return pair


def make_gallery(pairs, out_path: Path, cols=2):
    thumbs = []
    target_w = 900
    for im in pairs:
        scale = target_w / im.size[0]
        thumbs.append(im.resize((target_w, int(im.size[1] * scale)), Image.BILINEAR))
    rows = []
    for i in range(0, len(thumbs), cols):
        chunk = thumbs[i:i + cols]
        if len(chunk) < cols:
            blank = Image.new("RGB", chunk[0].size, (245, 245, 245))
            chunk = chunk + [blank] * (cols - len(chunk))
        rows.append(hstack(chunk, pad=10))
    gallery = vstack(rows, pad=10)
    gallery.save(out_path, quality=90)


def enable_attn_capture(model):
    cache = {}
    layer = model.transformer.decoder.layers[-1].multihead_attn
    orig = layer.forward

    def wrapped(*args, **kwargs):
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = True
        out = orig(*args, **kwargs)
        cache["weights"] = out[1].detach()
        return out

    layer.forward = wrapped
    feat = {}

    def backbone_hook(_module, _inp, out):
        features, _pos = out
        feat["hw"] = features[-1].tensors.shape[-2:]

    handle = model.backbone.register_forward_hook(backbone_hook)
    return cache, feat, handle


def overlay_attention(img: Image.Image, attn_hw: np.ndarray, box, label, score):
    heat = attn_hw.astype(np.float32)
    heat = heat - heat.min()
    if heat.max() > 0:
        heat = heat / heat.max()
    heat = np.power(heat, 0.55)
    heat_img = Image.fromarray(np.uint8(heat * 255), mode="L").resize(img.size, Image.BICUBIC)
    heat_np = np.asarray(heat_img).astype(np.float32) / 255.0
    base = np.asarray(img.convert("RGB")).astype(np.float32)
    cmap = plt.get_cmap("inferno")(heat_np)[..., :3] * 255.0
    alpha = np.clip(heat_np * 0.82, 0.0, 0.82)[..., None]
    mix = (base * (1.0 - alpha) + cmap * alpha).clip(0, 255).astype(np.uint8)
    vis = Image.fromarray(mix)
    vis = draw_boxes(vis, [box], [label], [score], title=f"注意力  {class_name(int(label))} {float(score):.2f}")
    return vis


@torch.no_grad()
def save_attention(model, img, device, cache, feat, score_thr, out_path: Path):
    samples, _ = preprocess(img, device)
    outputs = model(samples)
    orig_size = torch.tensor([[img.size[1], img.size[0]]], device=device)
    result = PostProcess()(outputs, orig_size)[0]
    keep = result["scores"] >= score_thr
    if keep.sum() == 0:
        keep = result["scores"] >= 0.3
    scores = result["scores"][keep]
    if scores.numel() == 0:
        return None
    order = torch.argsort(scores, descending=True)[:3]
    boxes = result["boxes"][keep][order].cpu().numpy()
    labels = result["labels"][keep][order].cpu().numpy()
    scores_np = scores[order].cpu().numpy()
    query_idx = torch.where(keep)[0][order]

    weights = cache["weights"][0].cpu().numpy()  # [100, HW]
    h, w = feat["hw"]
    panels = [draw_boxes(img, boxes, labels, scores_np, title="检测结果", color=PRED_COLOR)]
    for qi, box, lab, sc in zip(query_idx.tolist(), boxes, labels, scores_np):
        attn = weights[qi].reshape(h, w)
        panels.append(overlay_attention(img, attn, box, lab, sc))
    fig = hstack(panels)
    fig.save(out_path, quality=92)
    return fig


def coco_mean_precision(precision, iou_idx=None):
    # precision: [T, R, K, A, M]
    if iou_idx is None:
        sl = precision[:, :, :, 0, -1]
        sl = np.where(sl < 0, np.nan, sl)
        return np.nanmean(sl, axis=(0, 2))
    sl = precision[iou_idx, :, :, 0, -1]
    sl = np.where(sl < 0, np.nan, sl)
    return np.nanmean(sl, axis=1)


def plot_metrics(eval_pth: Path, smoke_log: Path, out_dir: Path):
    data = torch.load(eval_pth, map_location="cpu", weights_only=False)
    precision = data["precision"]
    recall = data["recall"]
    rec_thrs = np.array(data["params"].recThrs)

    # Official summarize stats are not stored; recompute the common slices.
    def ap(iou=None, area=0, maxdet=2):
        sl = precision[:, :, :, area, maxdet] if iou is None else precision[iou, :, :, area, maxdet]
        sl = sl[sl > -1]
        return float(np.mean(sl)) if sl.size else float("nan")

    def ar(area=0, maxdet=2):
        sl = recall[:, :, area, maxdet]
        sl = sl[sl > -1]
        return float(np.mean(sl)) if sl.size else float("nan")

    stats = {
        "AP": ap(),
        "AP50": ap(iou=0),
        "AP75": ap(iou=5),
        "APS": ap(area=1),
        "APM": ap(area=2),
        "APL": ap(area=3),
        "AR1": ar(maxdet=0),
        "AR10": ar(maxdet=1),
        "AR100": ar(maxdet=2),
        "ARS": ar(area=1),
        "ARM": ar(area=2),
        "ARL": ar(area=3),
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    ap_keys = ["AP", "AP50", "AP75", "APS", "APM", "APL"]
    ar_keys = ["AR1", "AR10", "AR100", "ARS", "ARM", "ARL"]
    axes[0].bar(ap_keys, [stats[k] for k in ap_keys], color="#3b6ea5")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("分数")
    axes[0].set_title("mini val 检测精度 AP")
    for i, k in enumerate(ap_keys):
        axes[0].text(i, stats[k] + 0.02, f"{stats[k]:.3f}", ha="center", va="bottom", fontsize=9)
    axes[1].bar(ar_keys, [stats[k] for k in ar_keys], color="#c47b2b")
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("分数")
    axes[1].set_title("mini val 召回率 AR")
    for i, k in enumerate(ar_keys):
        axes[1].text(i, stats[k] + 0.02, f"{stats[k]:.3f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("官方 DETR-R50 在 mini COCO val（200 张）上的结果", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "metrics_ap_ar.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    pr50 = coco_mean_precision(precision, iou_idx=0)
    pr = coco_mean_precision(precision, iou_idx=None)
    ax.plot(rec_thrs, pr50, label=f"IoU=0.50   meanP={np.nanmean(pr50):.3f}", color="#3b6ea5", lw=2)
    ax.plot(rec_thrs, pr, label=f"IoU=0.50:0.95   meanP={np.nanmean(pr):.3f}", color="#c47b2b", lw=2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("mini val Precision-Recall 曲线")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "pr_curve.png")
    plt.close(fig)

    if smoke_log.exists():
        rec = json.loads(smoke_log.read_text().strip().splitlines()[-1])
        smoke = rec["test_coco_eval_bbox"]
        labels = ["AP", "AP50", "AP75", "APS", "APM", "APL"]
        official_vals = [stats[k] for k in labels]
        smoke_vals = smoke[:6]
        x = np.arange(len(labels))
        width = 0.36
        fig, ax = plt.subplots(figsize=(8.2, 4.6))
        bars1 = ax.bar(x - width / 2, official_vals, width, label="官方权重", color="#3b6ea5")
        bars2 = ax.bar(x + width / 2, smoke_vals, width, label="1 epoch 冒烟训练后", color="#c47b2b")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("分数")
        ax.set_title("官方权重 vs 大学习率冒烟训练（mini val）")
        ax.legend()
        for bars in (bars1, bars2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}",
                        ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "official_vs_smoke.png")
        plt.close(fig)

    (out_dir / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def write_gallery_html(out_dir: Path, files):
    cards = []
    for name, caption in files:
        cards.append(
            f'<figure><img src="{name}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'
        )
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>DETR mini 可视化</title>
  <style>
    body {{ font-family: "Noto Sans CJK SC", sans-serif; margin: 24px; background: #f6f6f6; color: #222; }}
    h1 {{ font-size: 22px; }}
    p {{ max-width: 900px; line-height: 1.5; }}
    .grid {{ display: grid; grid-template-columns: 1fr; gap: 20px; }}
    figure {{ margin: 0; background: white; padding: 12px; }}
    img {{ width: 100%; height: auto; display: block; }}
    figcaption {{ margin-top: 8px; color: #444; }}
  </style>
</head>
<body>
  <h1>DETR mini 复现可视化</h1>
  <p>左侧绿框是标注，右侧红框是官方 DETR-R50 预测（score ≥ 0.7）。指标来自 200 张 mini val，不能直接和论文 COCO val5k 的 42.0 AP 对比。</p>
  <div class="grid">
    {''.join(cards)}
  </div>
</body>
</html>
"""
    (out_dir / "index.html").write_text(html, encoding="utf-8")


def main():
    args = parse_args()
    setup_matplotlib()
    out_dir = Path(args.output_dir)
    det_dir = out_dir / "detections"
    attn_dir = out_dir / "attention"
    det_dir.mkdir(parents=True, exist_ok=True)
    attn_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    coco = COCO(str(Path(args.coco_path) / "annotations" / "instances_val2017.json"))
    img_root = Path(args.coco_path) / "val2017"
    model = load_model(args.weights, device)
    cache, feat, handle = enable_attn_capture(model)

    pairs = []
    html_items = []
    for fname in SAMPLE_FILES:
        path = img_root / fname
        if not path.exists():
            print("skip missing", fname)
            continue
        img = Image.open(path).convert("RGB")
        _, gt_boxes, gt_labels = load_gt(coco, fname)
        pred_boxes, pred_labels, pred_scores, _ = predict(model, img, device, args.score_thr)
        stem = Path(fname).stem
        out_path = det_dir / f"{stem}_gt_pred.jpg"
        pair = save_compare(img, gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores, out_path, stem)
        pairs.append(pair)
        html_items.append((f"detections/{stem}_gt_pred.jpg", f"{fname}：左 GT，右 DETR 预测"))
        print(f"{fname}: gt={len(gt_boxes)} pred={len(pred_boxes)}")

    if pairs:
        make_gallery(pairs, out_dir / "gallery_gt_pred.jpg")
        html_items.insert(0, ("gallery_gt_pred.jpg", "检测对比总览：每张图左侧为标注，右侧为预测"))

    for fname in ATTN_FILES:
        path = img_root / fname
        if not path.exists():
            continue
        img = Image.open(path).convert("RGB")
        stem = Path(fname).stem
        out_path = attn_dir / f"{stem}_attn.jpg"
        fig = save_attention(model, img, device, cache, feat, args.score_thr, out_path)
        if fig is not None:
            html_items.append((f"attention/{stem}_attn.jpg", f"{fname}：decoder 最后一层交叉注意力"))
            print("attention", fname)

    handle.remove()
    stats = plot_metrics(Path(args.eval_pth), Path(args.smoke_log), out_dir)
    html_items.extend([
        ("metrics_ap_ar.png", "mini val 上的 AP / AR"),
        ("pr_curve.png", "Precision-Recall 曲线"),
        ("official_vs_smoke.png", "官方权重与 1 epoch 冒烟训练对比"),
    ])
    write_gallery_html(out_dir, html_items)
    print("saved figures to", out_dir)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
