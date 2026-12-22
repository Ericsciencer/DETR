# DETR
### 选择语言 | Language
[中文简介](#简介) | [English](#introduction)

本仓库：[Ericsciencer/DETR](https://github.com/Ericsciencer/DETR)  
官方代码：[facebookresearch/detr](https://github.com/facebookresearch/detr)  
论文：[End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872)  
代码讲解：[DETR代码讲解.md](DETR代码讲解.md)

### 结果 | Result

官方 DETR-R50 权重在 mini val（200 张）上：**AP = 0.410**，**AP50 = 0.599**。  
随后在 800 张 mini train 上微调 20 epoch：训练损失从 6.993 降到 5.354，验证 AP 最高 **0.405**，结束时 **0.391** / AP50 **0.574**。  
这组数字用于确认本机流程。论文主结果是完整 COCO val5k 上的 **42.0 AP**。

<img alt="loss_curve" src="outputs/viz/loss_curve.png" />
<img alt="map_curve" src="outputs/viz/map_curve.png" />
<img alt="metrics_ap_ar" src="outputs/viz/metrics_ap_ar.png" />
<img alt="pr_curve" src="outputs/viz/pr_curve.png" />
<img alt="gallery_gt_pred" src="outputs/viz/gallery_gt_pred.jpg" />
<img alt="detection_sample" src="outputs/viz/detections/000000006894_gt_pred.jpg" />
<img alt="attention" src="outputs/viz/attention/000000006894_attn.jpg" />

---

## 简介
DETR（DEtection TRansformer）由 **Nicolas Carion, Francisco Massa, Gabriel Synnaeve, Nicolas Usunier, Alexander Kirillov, Sergey Zagoruyko** 于 2020 年提出（ECCV 2020），把目标检测改写成**集合预测**问题。它用 Transformer 直接输出一组固定数量的检测结果，把锚框、候选区域和非极大值抑制（NMS）这些手工组件从检测流程中拿掉，实现从图像到检测集合的端到端训练。

传统检测器通常先铺大量 anchor 或 proposal，再对每个候选做分类和回归，最后用 NMS 去掉重复框。DETR 把这一流程收成一条网络：图像先经过 CNN backbone 提取特征，再送入 Transformer encoder-decoder。Decoder 使用 **100 个可学习的 object query**，每个 query 并行预测一个类别和一个边界框。训练时用 **匈牙利匹配** 把预测和真实框做成一对一分配：配上的 query 学习对应物体，没配上的 query 学习“无物体”。

论文中，DETR-R50 在 COCO 2017 上训练 500 epoch 后，于 val5k 取得 **42.0 AP**。官方仓库默认 300 epoch 对应约 **40.6 AP**。本复现保留官方 DETR-R50 结构、100 个 query、匈牙利匹配和 L1 + GIoU 损失。本机是 RTX 5070 Laptop（约 8GB），因此用 COCO val2017 抽出的小样本完成环境配置、评估、微调和可视化：先加载官方权重，再在 mini split 上微调。

## 架构
本次复现严格遵循官方 DETR 检测架构，整体分为「CNN 骨干与位置编码」「Transformer 编码器」「Transformer 解码器与 object query」「分类/回归头与集合损失」四大模块。默认模型是 **DETR-R50**：ResNet-50 backbone，hidden dim 256，8 头注意力，6 层 encoder + 6 层 decoder，100 个 query。

网络总览：
<img alt="DETR architecture" src="detr/.github/DETR.png" />

- **CNN 骨干与位置编码**：输入整张图像后，由 **ResNet-50** 提取 `layer4` 特征，空间尺寸约为原图的 1/32。随后用 1×1 卷积把 2048 维压到 256 维。由于 Transformer 本身不感知空间位置，每个特征点都会加上正弦位置编码。BatchNorm 使用冻结统计量，以适配检测任务里较小的 batch。
- **Transformer 编码器**：把特征图展平成序列后，6 层 encoder 做自注意力，让每个位置看到整图上下文。padding 区域由 `key_padding_mask` 屏蔽，注意力只落在有效特征上。
- **Transformer 解码器与 object query**：Decoder 以 100 个 object query 为检测槽位。每一层先做 query 自注意力，让槽位互相看见、减少重复占用；再做交叉注意力，从 encoder 特征中读取目标信息。最终每个 query 得到一个 256 维向量。
- **分类/回归头与集合损失**：
  - **分类头**：输出 91 类 + “无物体”的 logits。
  - **回归头**：3 层 MLP 预测归一化框 `(cx, cy, w, h)`。
  - **匈牙利匹配**：按分类代价、L1 和 GIoU 构造代价矩阵，权重为 `1 : 5 : 2`，再用 `linear_sum_assignment` 做一对一最优分配。匹配过程在 `torch.no_grad()` 下完成，只用于训练。
  - **损失函数**：匹配后联合优化分类交叉熵、框的 L1 损失和 GIoU 损失；decoder 中间层还计算辅助损失。
- **推理后处理**：对 100 个 query 做 softmax，去掉“无物体”维，把框还原到原图像素坐标。官方流程把结果直接交给 COCO API 计算 AP。

Decoder 交叉注意力会把每个 query 的关注区域叠回原图，便于观察槽位在看哪里：
<img alt="attention overlay" src="outputs/viz/attention/000000006894_attn.jpg" />

检测结果左侧为 GT 绿框，右侧为 DETR 预测红框（score ≥ 0.7）：
<img alt="gt vs pred" src="outputs/viz/detections/000000006894_gt_pred.jpg" />

微调过程中的损失与 AP 曲线：
<img alt="loss" src="outputs/viz/loss_curve.png" />
<img alt="map" src="outputs/viz/map_curve.png" />

官方权重与 1 epoch 冒烟训练对比（冒烟学习率沿用论文默认 `1e-4`，子集很小，AP 从 0.410 降到 0.247；正式微调改用更小学习率）：
<img alt="official vs smoke" src="outputs/viz/official_vs_smoke.png" />

**注意**：为降低显存和训练成本、便于在笔记本上快速验证，本实现使用 **COCO val2017 抽出的 mini 子集**（800 张训练 / 200 张验证），并加载官方 DETR-R50 权重后微调。骨干、query 数量、匈牙利匹配和集合损失等核心设计均保持与原文一致。

## 数据集
沿用 COCO 2017，并从官方 **val2017** 中随机抽出小样本，目录结构与官方 DETR 加载器一致。
- **数据来源**：COCO `val2017` 共 5000 张图。本仓库默认抽取 **800 张训练 + 200 张验证**。
- **标注格式**：COCO instances JSON，记录类别 id 和边界框。保留原始 `category_id`，因此可以直接加载官方 91 类检测头。
- **数据划分**：mini train 用于微调，mini val 用于 AP 评估与可视化。类别 id 保持 COCO 原始编号。
- **权重**：官方 `detr-r50-e632da11.pth`。GitHub 仓库保存代码、脚本和可视化图；`*.pth` 权重需运行准备脚本下载。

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

数据集官方地址：https://cocodataset.org/  
官方权重：https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth

## 目录与复现

```text
DETR/
  detr/                 官方代码（已为新版 torchvision / torch.load 做了兼容）
  scripts/              环境、数据、训练、评估脚本
  weights/              官方 DETR-R50 权重（需下载）
  outputs/              训练与评估输出；仓库中保留可视化图和日志
  README.md
  DETR代码讲解.md
```

```bash
conda activate detr
bash scripts/setup_env.sh
bash scripts/prepare_mini_coco.sh
bash scripts/eval_mini.sh
bash scripts/train_mini.sh
bash scripts/visualize_mini.sh
```

当前环境：Python 3.10，PyTorch 2.11.0+cu128。其余包装自清华 PyPI 源。  
`prepare_mini_coco.sh` 会下载 COCO `val2017.zip`、标注包和官方权重，再生成 `coco_mini`。  
默认微调：`batch_size=1`，20 epoch，第 15 epoch 降学习率，学习率 `1e-5` / backbone `1e-6`。8GB 显存下保持 batch size 为 1。当前脚本使用 `--num_workers 0`。  
可视化结果写到 `outputs/viz/`，用浏览器打开 `outputs/viz/index.html` 可以一次看完全部图。

| 目标 | 本仓库当前做法 |
| --- | --- |
| 读懂并跑通官方 DETR | 使用官方代码 + 兼容补丁 |
| 验证检测流程 | 官方权重在 mini val 上评估，AP = 0.410 |
| 观察训练是否工作 | 在 800 张图上微调 20 epoch，看 loss / AP 变化 |
| 复现 42.0 AP | 需要完整 COCO train2017、接近 batch 64、300/500 epoch，多卡更合适 |

---

## Introduction
DETR (DEtection TRansformer), proposed by **Nicolas Carion, Francisco Massa, Gabriel Synnaeve, Nicolas Usunier, Alexander Kirillov, and Sergey Zagoruyko** in 2020 (ECCV 2020), reformulates object detection as a **direct set prediction** problem. A Transformer outputs a fixed-size set of detections, and the pipeline is trained end-to-end from the image to that set. Hand-crafted components such as anchors, region proposals, and non-maximum suppression (NMS) are removed from the detector.

Conventional detectors typically place many anchors or proposals, classify and refine each candidate, and then apply NMS to suppress duplicates. DETR folds this pipeline into one network. A CNN backbone extracts image features, which are fed to a Transformer encoder-decoder. The decoder uses **100 learned object queries**, and each query predicts one class label and one bounding box in parallel. During training, **Hungarian matching** assigns predictions to ground-truth objects in a one-to-one manner: matched queries learn the corresponding objects, while unmatched queries learn the “no object” class.

In the paper, DETR-R50 trained for 500 epochs reaches **42.0 AP** on COCO val5k. The official repository default of 300 epochs corresponds to about **40.6 AP**. This reproduction keeps the official DETR-R50 architecture, 100 queries, Hungarian matching, and the L1 + GIoU set loss. The local machine is an RTX 5070 Laptop with about 8GB of memory, so environment setup, evaluation, fine-tuning, and visualization are run on a small subset sampled from COCO val2017: official weights are loaded first, then fine-tuned on the mini split.

## Architecture
This implementation follows the official DETR detection pipeline, consisting of four main modules: CNN backbone with positional encoding, Transformer encoder, Transformer decoder with object queries, and classification/regression heads with a set-based loss. The default model is **DETR-R50**: ResNet-50 backbone, hidden dimension 256, 8 attention heads, 6 encoder layers, 6 decoder layers, and 100 queries.

- **CNN Backbone & Positional Encoding**: The full image is processed by **ResNet-50**, and the `layer4` feature map is retained. Its spatial size is about 1/32 of the input. A 1×1 convolution then reduces 2048 channels to 256. Because the Transformer has no innate spatial order, sine positional encodings are added to every feature location. BatchNorm statistics are frozen to stabilize training with small batches.
- **Transformer Encoder**: The feature map is flattened into a sequence. Six encoder layers apply self-attention so that each location can gather global context. Padded regions are ignored through `key_padding_mask`.
- **Transformer Decoder & Object Queries**: The decoder treats 100 object queries as detection slots. Each layer first applies query self-attention so the slots can communicate, then cross-attends to the encoder memory. Every query ends as a 256-d embedding.
- **Heads and Set Loss**:
  - **Classification head**: predicts 91 classes plus a “no object” logit.
  - **Box head**: a 3-layer MLP regresses normalized boxes `(cx, cy, w, h)`.
  - **Hungarian matching**: builds a cost matrix from classification, L1, and GIoU terms with weights `1 : 5 : 2`, then solves a one-to-one assignment with `linear_sum_assignment`. Matching runs under `torch.no_grad()` and is used only during training.
  - **Loss**: after matching, the model jointly optimizes classification cross-entropy, L1 box loss, and GIoU loss. Auxiliary losses are also computed at intermediate decoder layers.
- **Inference**: Softmax is applied to the 100 queries, the “no object” dimension is dropped, and boxes are scaled back to original image coordinates. Predictions are passed directly to the COCO API.

**Note**: To fit an 8GB laptop GPU and enable rapid verification, we use a **mini subset sampled from COCO val2017** (800 train / 200 val) and fine-tune from the official DETR-R50 checkpoint. The backbone, number of queries, Hungarian matching, and set prediction loss remain consistent with the original design.

## Dataset
We use COCO 2017 and sample a mini split from the official **val2017** set. The directory layout matches the official DETR loader.
- **Source**: COCO `val2017` contains 5000 images. This repository samples **800 training images and 200 validation images** by default.
- **Annotation format**: COCO instances JSON, storing class ids and bounding boxes. Original `category_id` values are preserved so the official 91-class head can be loaded directly.
- **Split**: mini train is used for fine-tuning; mini val is used for AP evaluation and visualization.
- **Weights**: official `detr-r50-e632da11.pth`. The GitHub repository stores code, scripts, and figures; checkpoint files are downloaded by the preparation script.

Official dataset page: https://cocodataset.org/  
Official weights: https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth

## Quick Start

```bash
conda activate detr
bash scripts/setup_env.sh
bash scripts/prepare_mini_coco.sh
bash scripts/eval_mini.sh
bash scripts/train_mini.sh
bash scripts/visualize_mini.sh
```

Default fine-tuning uses `batch_size=1`, 20 epochs, a learning-rate drop at epoch 15, and learning rates `1e-5` / backbone `1e-6`. Keep the batch size at 1 on an 8GB GPU. The current scripts set `--num_workers 0`. Official DETR-R50 weights reach **AP = 0.410** and **AP50 = 0.599** on the 200-image mini val split. After 20 fine-tuning epochs, the best mini-val AP is **0.405** and the last epoch is **0.391**. These numbers confirm the local pipeline. The paper result is **42.0 AP** on full COCO val5k.

---
## 原文章 | Original article
Carion N, Massa F, Synnaeve G, Usunier N, Kirillov A, Zagoruyko S. End-to-End Object Detection with Transformers[C]. *European Conference on Computer Vision (ECCV)*, 2020: 213-229.  
arXiv: https://arxiv.org/abs/2005.12872
