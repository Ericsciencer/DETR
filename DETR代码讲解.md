# DETR 代码讲解总结

本文整理此前对这个仓库和 DETR 核心代码的讲解，方便对照源码阅读。

官方论文：[End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872)  
官方代码：[facebookresearch/detr](https://github.com/facebookresearch/detr)

DETR 把目标检测做成集合预测：一张图固定输出 100 个 query，每个 query 给出“类别 + 框”。训练时用匈牙利匹配把预测和标注一对一对上。推理时不需要 NMS。

---

## 1. 这个仓库是什么

当前工作区是 **官方 DETR 代码 + 本机小数据复现包装**。

```text
DETR/
  detr/                 官方代码
  scripts/              环境、mini COCO、评估、微调、可视化
  weights/              官方 DETR-R50 权重
  outputs/              评估、训练、可视化结果
  README.md             复现步骤
  DETR代码讲解.md       本文
```

官方核心文件：

| 文件 | 作用 |
| --- | --- |
| `detr/main.py` | 入口：建模型、训练或评估 |
| `detr/engine.py` | 一个 epoch 的训练循环和验证循环 |
| `detr/models/detr.py` | DETR 前向、损失、后处理 |
| `detr/models/backbone.py` | ResNet-50 + 位置编码 |
| `detr/models/transformer.py` | 6 层 encoder + 6 层 decoder |
| `detr/models/matcher.py` | 匈牙利匹配 |
| `detr/models/position_encoding.py` | 正弦 / 可学习位置编码 |
| `detr/datasets/coco.py` | 读 COCO 图和框 |
| `detr/datasets/transforms.py` | 缩放、翻转、裁剪、框格式转换 |
| `detr/util/box_ops.py` | 框格式转换、IoU、GIoU |
| `detr/util/misc.py` | `NestedTensor`、`collate_fn` |

`d2/` 是 Detectron2 包装，当前复现没有用到。

为兼容新版 PyTorch，本地只改了三处：backbone 预训练权重加载、`torch.load(..., weights_only=False)`，以及画图脚本里同样的加载方式。模型结构和损失没有改。

---

## 2. 一次训练 / 推理怎么走

```text
COCO 图像和标注
  -> 缩放 / 翻转 / 归一化，框变成 cxcywh
  -> NestedTensor：图像 + padding mask
  -> ResNet-50 + 正弦位置编码
  -> Transformer Encoder-Decoder
  -> 分类头 + 框回归头，固定输出 100 组预测
  -> 训练：匈牙利匹配后算 CE + L1 + GIoU
  -> 评估：PostProcess 还原到原图像素框，再算 COCO AP
```

默认形状按 DETR-R50：

- batch：`B`
- query 数：`N = 100`
- 隐层：`C = 256`
- 分类头：`91 + 1`，最后一类是“无物体”

---

## 3. 数据：`datasets/coco.py` 与 `transforms.py`

`CocoDetection.__getitem__` 先读图和原始标注，再转成 DETR 用的 target。

`ConvertCocoPolysToMask` 会：

- 丢掉 `iscrowd=1` 的框
- 把 COCO 的 `[x, y, w, h]` 转成 `[x0, y0, x1, y1]`
- 保留 COCO 原始 `category_id`，所以官方 91 类头能直接加载
- 记下 `orig_size=[h, w]`，评估时把框还原回原图

训练增强：随机水平翻转，再在“多尺度缩放”和“先缩小再裁剪再放大”之间二选一。  
验证：短边缩到 800，长边不超过 1333。

最后一步 `Normalize` 不只做 ImageNet 均值方差，还会把框变成归一化中心格式：

```text
[x0, y0, x1, y1]  ->  [cx, cy, w, h]  ->  再除以当前图像宽高
```

进入模型时，每个 GT 框四个值大约都在 `[0, 1]`。

同一 batch 里图像尺寸可能不同。`collate_fn` 会 pad 到最大高宽，并生成 mask：

- `mask=True`：padding
- `mask=False`：真实像素

`NestedTensor` 就是 `(tensors, mask)`。后面 backbone、位置编码、Transformer 都靠这个 mask 忽略补边。

---

## 4. Backbone：`models/backbone.py`

### FrozenBatchNorm2d

检测训练常用很小的 batch。普通 BN 的统计会抖，所以 DETR 把 BN 冻住：均值、方差、affine 都当 buffer，前向只做固定缩放平移。

### 哪些层训练

`train_backbone = lr_backbone > 0`。即使训练 backbone，也只更新 `layer2/3/4`；`conv1` 和 `layer1` 保持冻结。

检测默认只取 `layer4`，通道 2048，空间大约是输入的 1/32。短边 800 的图，特征图大约是 `25 x 34`。分割才会取出多层特征。

`Backbone.forward` 还会把图像 mask 插值到特征图大小，保证 padding 在特征图上也是 padding。

### Joiner

`Joiner` 把 backbone 特征和位置编码绑在一起返回。Transformer 本身不知道像素位置，所以每个特征点都要配一份位置编码。

---

## 5. 位置编码与 `not_mask = ~mask`

默认使用正弦位置编码。关键代码：

```python
not_mask = ~mask
y_embed = not_mask.cumsum(1, dtype=torch.float32)
x_embed = not_mask.cumsum(2, dtype=torch.float32)
```

`mask` 的约定是：

- `True`：padding
- `False`：有效像素

`~` 是按位取反，所以 `not_mask` 正好反过来：

- `True`：有效像素
- `False`：padding

对一行宽为 6 的例子，前 4 列是真图，后 2 列是 padding：

```text
mask      = [False, False, False, False, True,  True]
not_mask  = [True,  True,  True,  True,  False, False]
x_embed   = [1,     2,     3,     4,     4,     4]
```

`cumsum` 遇到有效像素就加 1，遇到 padding 就保持不变。真实像素得到连续坐标，padding 不再继续编号。后面再归一化到 `[0, 2π]`，对 x、y 分别做 sin/cos，拼成 256 维。

`num_pos_feats = hidden_dim // 2 = 128`，x 和 y 各 128 维。位置编码加在 attention 的 Q/K 上，不加进 V。

---

## 6. DETR 主体：`models/detr.py`

### 模块组成

- `query_embed`：100 个可学习向量，相当于 100 个检测槽位
- `input_proj`：`2048 -> 256` 的 1x1 卷积
- `class_embed`：每个 query 输出 92 类 logits
- `bbox_embed`：3 层 MLP，输出 4 个数
- `aux_loss`：是否把 decoder 中间层也拿来算损失

### forward

```text
图像
  -> backbone 得到 layer4 特征和位置编码
  -> input_proj 压到 256 维
  -> transformer
  -> class_embed / bbox_embed
```

形状变化：

| 阶段 | 形状 |
| --- | --- |
| 输入图像 | `[B, 3, H, W]` |
| `layer4` 特征 | `[B, 2048, H/32, W/32]` |
| `input_proj` 后 | `[B, 256, H/32, W/32]` |
| Transformer 输出 `hs` | `[6, B, 100, 256]` |
| `pred_logits` | `[B, 100, 92]` |
| `pred_boxes` | `[B, 100, 4]`，sigmoid 后落在 `[0, 1]` |

`hs` 带了所有 decoder 层。最终检测只用最后一层；前面 5 层留给 auxiliary loss。

模型永远吐出 100 组预测。图里物体少时，多数 query 应被判成“无物体”。

---

## 7. Transformer：`models/transformer.py`

### 进入 Transformer 前先改形状

图像特征从 `[B, 256, h, w]` 展成序列 `[h*w, B, 256]`。  
Decoder 初始内容 `tgt` 是全 0，真正区分 100 个槽位的是 `query_pos`。一开始每个 query 还没有图像内容，只带着自己的身份向量去图上找东西。

### Encoder 一层

默认走 post-norm，一层做两件事：

1. 自注意力：每个空间位置看整张图其他位置
2. FFN：`256 -> 2048 -> 256`

6 层叠完得到 `memory`，也就是带全局上下文的图像特征。

### Decoder 一层

一层有三步：

1. Query 自注意力：100 个槽位互相看
2. 交叉注意力：每个 query 去图像 `memory` 上取特征
3. FFN：整理每个 query 的向量

Decoder 默认返回 6 层输出，供辅助损失使用。

### `key_padding_mask` 怎样屏蔽 padding

Transformer 入口先把二维 mask 拉成序列，再传给 Encoder 自注意力和 Decoder 交叉注意力。

假设特征图是 `2 x 3`，最后一列是 padding：

```text
mask =
[[False, False, True],
 [False, False, True]]

flatten 后 key_padding_mask =
[False, False, True, False, False, True]
```

PyTorch 的规则是：`key_padding_mask` 里为 `True` 的 key 位置要被忽略。实现上会把 `True` 变成 `-inf`，加到注意力分数上。softmax 之后这些位置权重变成 0，后面的加权求和也就用不到 padding 特征。

这里屏蔽的是 **key**，也就是被看的图像位置。100 个 query 自己没有 padding，所以 decoder 自注意力不传 `tgt_key_padding_mask`。

### Query 自注意力是怎么设的

代码里没有一条硬规则写着“同一个物体只能被一个 query 占用”。自注意力只负责让 100 个槽位互相看见；真正强制一对一的是匈牙利匹配。

Decoder 自注意力的设置是：

1. `tgt` 是 100 个 query 的当前内容，形状 `[100, B, 256]`
2. `query_pos` 是 100 个可学习身份向量
3. `Q` 和 `K` 都等于 `tgt + query_pos`，`V` 只用 `tgt`
4. 序列长度是 100，每个 query 都能看到另外 99 个 query
5. `tgt_mask` 和 `tgt_key_padding_mask` 默认都是 `None`

训练时如果两个 query 都盯上同一只猫，匈牙利匹配只会把这只猫分给其中一个；另一个会收到“无物体”监督。反复训练后，自注意力学会让槽位分工。推理阶段也没有 NMS，去重靠训练出来的这种分工。

---

## 8. 匈牙利匹配：`models/matcher.py`

匈牙利匹配是训练里的分配器。模型先吐出 100 个预测，匹配器再决定每个真实物体由哪个 query 负责。它只发生在算损失时，推理不用。整个过程 `@torch.no_grad()`，只产出分配，不反传。

### 它要解决什么问题

一张图物体个数不固定，但 DETR 每次固定输出 100 个槽位。训练时必须决定：

- 每个 GT 由哪个 query 学
- 剩下的 query 学背景

约束是一对一：一个 GT 只能分给一个 query，一个 query 最多分到一个 GT。在所有合法分配里，选总代价最小的那一组。

如果让每个 GT 各自挑当前最像自己的预测，两个 GT 可能抢到同一个 query。匈牙利匹配看的是整张图的全局最优分配。

### 输入和输出

```text
outputs["pred_logits"] : [B, 100, 92]
outputs["pred_boxes"]  : [B, 100, 4]
targets[i]["labels"]   : [该图物体数]
targets[i]["boxes"]    : [该图物体数, 4]
```

返回长度为 `B` 的列表。每张图是一对下标 `(query下标, GT下标)`。  
例如 `(tensor([7, 23]), tensor([0, 1]))` 表示 query 7 负责第 0 个 GT，query 23 负责第 1 个 GT。

配对数量等于 `min(100, 该图物体数)`。

### 计算步骤

1. 把 batch 展平，对 logits 做 softmax，得到每个 query 的类别概率。
2. 计算三项代价：
   - 分类代价：`-p(真实类别)`。概率越高，代价越小。注释写的是 `1-p`，代码写成 `-p`，匹配排序不变。
   - L1 代价：预测框和 GT 框的 `cx, cy, w, h` 绝对差之和。
   - GIoU 代价：`-GIoU`。重叠越好，代价越小。
3. 加权合成：

```text
C = 1 * 分类代价 + 5 * L1 + 2 * GIoU代价
```

4. 按每张图的物体数切开代价矩阵，对每张图调用 `scipy.optimize.linear_sum_assignment`。

默认权重来自 `main.py`：`set_cost_class=1`，`set_cost_bbox=5`，`set_cost_giou=2`。

### 一个具体例子

把 matcher 缩成 4 个 query、2 个 GT：GT0 是猫，GT1 是狗。合成后的总代价可以是：

```text
        GT0       GT1
q0    -2.145     5.499
q1     5.640    -1.830
q2    -1.607     5.511
q3     4.178     4.320
```

匈牙利算法给出：

```text
query [0, 1]  <->  GT [0, 1]
```

也就是 q0 负责猫，q1 负责狗。q2 虽然也靠近猫，但猫已经分给更合适的 q0，q2 落选。

匈牙利算法和贪心的差别在冲突时更明显。例如：

```text
        GT0     GT1
q0     0.10    0.20
q1     0.15    1.50
```

贪心会先把 GT0 给 q0，再把 GT1 给 q1，总和 `1.60`。  
全局最优是 q0 配 GT1、q1 配 GT0，总和 `0.35`。匈牙利匹配选后者。

### 匈牙利算法本身在干什么

它解的是线性分配问题：工人对任务各有代价，要求一对一，并且总代价最小。

在 DETR 里：

- 工人 = 100 个 query
- 任务 = 这张图的 GT
- 代价 = 矩阵 `C`

物体数通常小于 100，所以是矩形分配。算法选出物体数那么多对，其余 query 自动落选。`C` 要先 `.cpu()`，因为 scipy 在 CPU 上算。

### 匹配之后怎样接到损失

`SetCriterion.forward` 先调用 matcher，再算损失。分类损失会：

1. 先把 100 个 query 的标签全部填成“无物体”
2. 再把匹配上的 query 改成对应 GT 类别
3. 对全部 100 个 query 做交叉熵

框损失只拿匹配上的 query。没配上的 query 这轮只需要学会“我不是物体”。

无物体类权重是 `eos_coef=0.1`，因为一张图里绝大多数 query 都是背景。

### 辅助层会重新匹配

如果开了 auxiliary loss，最后一层匹配一次，前面每一层也各自匹配一次。中间层预测更不准，最优分配可能和最后一层不同。

### 边界情况

- 空图：匹配结果为空，100 个 query 全部学无物体，框损失为 0。
- 物体数超过 100：最多只能配 100 对。COCO 上几乎不会发生。
- batch 里每张图物体数不同：先拼接算代价，再按 `sizes` 切开。匹配始终是单张图内部的事。
- 匹配代价和训练损失不是同一个公式。匹配时分类用 `-p`，训练时分类用交叉熵。匹配只决定谁跟谁学。

### 一次训练迭代里的位置

```text
1. 模型输出 100 组 logits 和 boxes
2. matcher 按当前预测质量，给每个 GT 找一个 query
3. 配上的 query：类别对 GT，框对 GT
4. 没配上的 query：类别对无物体
5. 反向传播，更新模型
6. 下一轮预测变了，再重新匹配
```

query 没有固定工种。训练早期分配会来回变；后期预测稳定后，某些槽位会更常负责某类空间位置或物体。

---

## 9. 损失：`SetCriterion`

真正反传的损失是：

- `loss_ce`：分类交叉熵
- `loss_bbox`：框的 L1
- `loss_giou`：`1 - GIoU`

`cardinality_error` 只比较“预测成有物体的 query 数”和 GT 数，只记日志，不反传。

`num_boxes` 是整个 batch 的 GT 总数，用来归一化框损失。分布式时会 all-reduce，再除以卡数。

总损失在 `engine.py` 里按权重相加。默认：

```text
loss_ce = 1
loss_bbox = 5
loss_giou = 2
```

辅助层用同一套权重，名字变成 `loss_ce_0`、`loss_bbox_1` 这种。中间层不算 mask 损失。

---

## 10. 框运算：`util/box_ops.py`

训练内部用 `cxcywh`，算 IoU / GIoU 前转成 `xyxy`。

GIoU 在普通 IoU 上再减去“最小包围框里没被两框覆盖的比例”。两个框完全重合时 GIoU=1；离得很远时会到负数。损失里用的是 `1 - GIoU`。

---

## 11. 后处理：`PostProcess`

推理和评估不走匈牙利匹配，直接把 100 个预测变成检测结果：

1. softmax 后丢掉“无物体”那一维，剩下 91 类里取最高分
2. `cxcywh` 转 `xyxy`
3. 乘原图宽高，得到像素框

这里没有分数阈值，也没有 NMS。评估时 100 个框都会送给 COCO API。可视化脚本才会按 `score >= 0.7` 过滤。

评估必须用 `orig_size`，因为预测框要回到原始图片坐标，才能和 COCO 标注比 IoU。

---

## 12. 训练和评估循环

### `main.py`

优化器把参数分成两组：backbone 用更小学习率，其余部分用主学习率。

论文默认大约是：主 lr `1e-4`，backbone `1e-5`，300 epoch，第 200 epoch 降学习率。

`--resume` 会加载 `checkpoint['model']`。如果文件里还有 optimizer、scheduler、epoch，就接着上次训练。官方发布的 `detr-r50-e632da11.pth` 通常只有模型权重。

### `engine.py`

`train_one_epoch` 每个 iteration：

1. 图像和 target 放到 GPU
2. 前向
3. 算损失并加权求和
4. 反向传播，梯度裁剪到 `0.1`
5. `AdamW` 更新

`evaluate` 时仍会算一遍 loss 方便看日志，真正指标来自后处理 + COCO。

---

## 13. 本机复现是怎么接上的

这台机器是 RTX 5070 Laptop，大约 8GB 显存，没有按论文完整训练 500 epoch。当前做法是：

- 从 COCO `val2017` 抽出 mini 集：800 张训练 + 200 张验证
- 类别 id 保持 COCO 原样，所以能直接加载官方 91 类头
- 先加载官方 DETR-R50 权重做评估
- 再在官方权重上微调，不是从随机初始化开始

论文原设定里，ResNet-50 backbone 用 ImageNet 预训练，Transformer 和检测头在完整 COCO train2017 上训练。本机已经跑过的冒烟训练和 `scripts/train_mini.sh`，都是 `--resume` 官方 COCO 权重后的微调。

官方权重在 mini val 上大约是 AP `0.410`、AP50 `0.599`。这组数字不能直接和论文 COCO val5k 的 `42.0 AP` 对比。

常用命令：

```bash
conda activate detr
bash scripts/eval_mini.sh
bash scripts/train_mini.sh
bash scripts/visualize_mini.sh
```

---

## 14. 建议阅读顺序

1. `detr/models/detr.py`：先看 `DETR.forward`，建立“100 个 query 出 100 个框”的图像
2. `detr/models/transformer.py`：看 encoder / decoder 怎么交换信息
3. `detr/models/position_encoding.py`：看 `not_mask` 和正弦编码
4. `detr/models/matcher.py` + `SetCriterion`：看训练时如何一对一监督
5. `detr/main.py` + `engine.py`：看数据和训练循环怎么把上面几块串起来

对照阅读时，可以先抓住三条主线：

- 前向：图像如何变成 100 组预测
- 训练：匈牙利匹配如何把预测分配给 GT
- 评估：100 个框如何还原并计算 AP
