# DETR 复现（小数据集）

本仓库：[Ericsciencer/DETR](https://github.com/Ericsciencer/DETR)  
官方仓库：[facebookresearch/detr](https://github.com/facebookresearch/detr)  
论文：[End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872)  
代码讲解：[DETR代码讲解.md](DETR代码讲解.md)

完整论文设定是在 COCO 2017 train（约 118k 张）上训练 500 epoch，DETR-R50 在 val5k 上达到 **42.0 AP**。本机是 RTX 5070 Laptop（约 8GB），因此这里用 **COCO val2017 抽出的小数据集** 把官方代码、环境和训练流程跑通：先加载官方 DETR-R50 权重，再在 mini split 上微调。

## 目录

```text
DETR/
  detr/                 官方代码（已为新版 torchvision / torch.load 做了兼容）
  scripts/              环境、数据、训练、评估脚本
  weights/              官方 DETR-R50 权重（需下载，不进 Git）
  outputs/              训练与评估输出；仓库中保留可视化图和日志
  README.md
  DETR代码讲解.md
```

GitHub 仓库不包含 `*.pth` 权重和 checkpoint。克隆后运行 `bash scripts/prepare_mini_coco.sh` 下载官方权重和 mini COCO。

数据和下载缓存放在数据盘：

```text
/media/ygz/4A6C05796C056155/datasets/
  downloads/            val2017.zip、annotations_trainval2017.zip
  coco/                 解压后的 COCO val2017
  coco_mini/            小数据集，目录结构与官方 COCO 加载器一致
    train2017/
    val2017/
    annotations/instances_train2017.json
    annotations/instances_val2017.json
```

默认 mini 划分为 **800 张训练 + 200 张验证**，类别 id 保持 COCO 原始 id，因此可以直接加载官方 91 类检测头。

## 环境

```bash
conda activate detr
```

当前环境：Python 3.10，PyTorch 2.11.0+cu128，可使用本机 RTX 5070。其余包装自清华 PyPI 源。

若需重建：

```bash
bash scripts/setup_env.sh
```

## 数据与权重

```bash
bash scripts/prepare_mini_coco.sh
```

该脚本会下载：

- COCO `val2017.zip`（5000 张图，约 778MB）
- `annotations_trainval2017.zip`
- 官方 `detr-r50-e632da11.pth`

然后生成 `coco_mini`。下载慢时脚本支持断点续传。

## 评估官方权重

在 mini val 上先跑一遍，确认数据加载、后处理和 COCO API 正常：

```bash
bash scripts/eval_mini.sh
```

注意：这里的 AP 是在 200 张 mini val 上计算的，**不能**直接和论文的 COCO val5k 42.0 AP 对比。它只用来确认流程正确。

本机已跑通的结果：官方 DETR-R50 权重在 mini val 上 **AP = 0.410**，AP50 = 0.599。随后用论文学习率做了 1 个 epoch 冒烟训练，训练峰值显存约 1.8GB，流程正常；由于子集很小且学习率偏大，这一轮后 AP 降到 0.247。正式微调请用 `scripts/train_mini.sh` 里更小的学习率。

## 可视化

```bash
bash scripts/visualize_mini.sh
```

会在 `outputs/viz/` 生成：

- `gallery_gt_pred.jpg`：多张图的标注 / 预测对比总览
- `detections/*_gt_pred.jpg`：单张图左侧绿框为 GT，右侧红框为 DETR 预测（score ≥ 0.7）
- `attention/*_attn.jpg`：decoder 最后一层交叉注意力
- `metrics_ap_ar.png`、`pr_curve.png`、`official_vs_smoke.png`：mini val 指标图

用浏览器打开 `outputs/viz/index.html` 可以一次看完全部图。

## 在小数据集上微调

```bash
bash scripts/train_mini.sh
```

默认：`batch_size=1`、20 epoch、第 15 epoch 降学习率。因为是从官方 COCO 权重微调，学习率改成 `1e-5` / backbone `1e-6`，避免一上来把预训练检测头冲掉。输出写到 `outputs/mini_r50/`。

8GB 显存下不要把 `--batch_size` 调到 2 以上；官方 DETR-R50 在默认 800–1333 尺度上，batch 2 大约需要 10GB。当前脚本把 `--num_workers` 设为 0，避免这台机器上 DataLoader 多进程的兼容问题。

## 和论文数字的关系

| 目标 | 本仓库当前做法 |
| --- | --- |
| 读懂并跑通官方 DETR | 使用官方代码 + 兼容补丁 |
| 验证检测流程 | 官方权重在 mini val 上评估 |
| 观察训练是否工作 | 在 800 张图上微调，看 loss / AP 是否变化 |
| 复现 42.0 AP | 需要完整 COCO train2017、接近 batch 64、300/500 epoch，多卡更合适 |

论文主结果对应 500 epoch；官方仓库默认 300 epoch 对应约 40.6 AP。
