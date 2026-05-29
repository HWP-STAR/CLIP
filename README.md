# CLIP from Scratch

从零实现的 [CLIP (Contrastive Language-Image Pre-training)](https://arxiv.org/abs/2103.00020)，使用 Flickr8k 数据集训练。

## 项目结构

```
src/
├── main.py                  # 训练入口（参数配置、训练/验证循环）
├── models.py                # CLIP 模型（TextEncoder + ImageEncoder）
├── models_Transformer.py    # Transformer 组件（MultiHeadAttention, EncoderLayer 等）
├── models_ViT.py            # ViT 组件（PatchEmbedding, VisionTransformer）
├── data.py                  # 数据处理（Tokenizer, Dataset, transforms）
└── utils.py                 # 工具函数（Scheduler, Checkpoint, AverageMeter）
```

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- torchvision
- datasets（HuggingFace）
- tqdm（可选）

```bash
pip install torch torchvision datasets
```

## 快速开始

### 1. 数据准备

首次运行会自动从 HuggingFace 下载 Flickr8k 数据集（~1.1GB），缓存在 `../../data`：

```bash
python src/data.py
```

### 2. 训练

```bash
# 默认参数训练（模型 4.8M 参数，单 epoch ~40s）
python src/main.py

# 自定义训练
python src/main.py \
  --epochs 50 \
  --batch-size 128 \
  --lr 1e-3 \
  --embed-dim 512 \
  --num-layers 12 \
  --n-head 8 \
  --accum-steps 2 \
  --output-dir ./output/my_run

# 从断点继续训练
python src/main.py --resume ./output/checkpoint_epoch10.pth
```

### 3. 验证模型

```bash
# 测试前向传播
python src/models.py
```

## 关键参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--embed-dim` | 256 | 模型宽度，越大容量越高 |
| `--num-layers` | 4 | Transformer 层数 |
| `--n-head` | 4 | 注意力头数（必须整除 embed-dim） |
| `--d-ff` | 512 | FFN 隐藏层维度 |
| `--batch-size` | 64 | 单次前向样本数 |
| `--accum-steps` | 1 | 梯度累积步数（等效 batch = batch-size × accum-steps） |
| `--lr` | 5e-4 | 最大学习率 |
| `--warmup-steps` | 500 | LR warmup 步数 |
| `--epochs` | 30 | 总训练轮数 |

## 模型规模对比

| 配置 | embed_dim | layers | vocab_size | 参数量 |
|---|---|---|---|---|
| 默认 (本仓库) | 256 | 4 | 1,000 | **4.8M** |
| 中等 | 512 | 12 | 50,000 | **102M** |
| CLIP-Base (原始) | 512 | 12 | ~50k BPE | **~150M** |

## 训练完成后可以做什么

### 零样本分类

```python
from models import CLIP
from data import build_tokenizer, get_transform
from utils import load_checkpoint
from PIL import Image

model = CLIP(vocab_size=..., embed_dim=...).to(device)
load_checkpoint(model, filename='checkpoint.pth')
tokenizer = build_tokenizer()

transform = get_transform()
image = transform(Image.open('cat.jpg').convert('RGB')).unsqueeze(0).to(device)

candidates = ["a photo of a dog", "a photo of a cat", "a photo of a bird"]
texts = torch.stack([tokenizer.encode(t) for t in candidates]).to(device)

img_feat = model.encode_image(image)       # [1, d]
txt_feat = model.encode_text(texts)        # [N, d]
scores = (img_feat @ txt_feat.t()).softmax(dim=-1)
pred = candidates[scores.argmax().item()]
```

### 其他应用

| 应用 | 原理 |
|---|---|
| **图文检索** | 计算候选集所有图文对余弦相似度，取 top-K |
| **图像聚类** | 用 `model.encode_image()` 提取特征后聚类 |
| **多模态特征** | 冻住 CLIP 权重，接下游任务头微调 |

## 训练监控

训练时每 `--log-interval` 步打印一次指标：

```
Epoch  0 [  50/375]  loss: 2.8446  lr: 5.10e-05  scale: 14.27
>>> Epoch 0 done — train_loss: 2.7767  val_loss: 2.7065
```

- `loss`：对称对比损失（越小越好）
- `lr`：当前学习率
- `scale`：可学习的温度系数
- `val_loss`：验证集 loss

## 参考

- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) (Radford et al., 2021)
- [Flickr8k Dataset](https://huggingface.co/datasets/jxie/flickr8k)
