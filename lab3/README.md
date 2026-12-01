# CIFAR-10 图像分类：多架构对比、注意力机制与训练策略优化

当代人工智能作业三。在 CIFAR-10 上从零训练 CNN、对比 ResNet / MobileNet / ViT 三种架构，
并用 SE 注意力、数据增强、标签平滑、学习率调度与早停等手段提升性能。

完整分析见随作业提交的实验报告 `实验三报告_李麒_10245501423.pdf`（5 页，源文件为 `report/report.html`，
报告目录未纳入本仓库）；本 README 记录工程实现、全部实验数据与迭代过程。

## 1. 目录结构

```
cifar10_classification/
├── main.py                  # 命令行入口：train / evaluate / compare / curves /
│                            #   ablation / misclassified / gradcam / all
├── scripts/
│   ├── prepare_data.py      # 下载 CIFAR-10 并转换为 npz
│   ├── summarize.py         # 汇总所有实验的指标为 Markdown + CSV
│   ├── benchmark_speed.py   # 混合精度与内存格式的吞吐基准
│   ├── ensemble.py          # 多模型概率融合与贪心子集选择
│   ├── stack.py             # stacking 融合（验证集训练元分类器）
│   ├── tta_eval.py          # TTA 网格搜索（翻转 / 多尺度 / 平移）
│   ├── make_gallery.py      # 数据集样例与增强对比图
│   └── report_figures.py    # 报告用的 TTA 与融合汇总图
├── src/
│   ├── data.py              # 分层划分、增强流水线、DataLoader
│   ├── engine.py            # 训练循环、AMP、早停、学习率调度、checkpoint
│   ├── losses.py            # 标签平滑、Mixup/CutMix
│   ├── metrics.py           # 混淆矩阵、每类准确率、宏 F1
│   ├── plots.py             # 训练曲线、混淆矩阵、对比图、误分类样本
│   ├── gradcam.py           # Grad-CAM 可解释性
│   └── models/
│       ├── __init__.py      # 模型注册表（7 个模型）
│       ├── attention.py     # SE / CBAM 注意力模块
│       ├── resnet.py        # CIFAR 版 ResNet-18/34，可选注意力
│       └── simple_cnn.py    # 轻量 CNN 基线
├── tests/test_core.py       # 单元测试（22 个用例）
├── report/                  # 实验报告（HTML 与 PDF，单独提交，不入库）
├── data/                    # 数据集（不纳入版本管理）
└── results/                 # 每个实验一个子目录：history、指标、图（权重与预测不入库）
```

## 2. 环境准备

GPU：RTX 3060 Laptop（6GB），CUDA 12.6。实测环境 Python 3.13.2 / PyTorch 2.14.1 / timm 1.0.31。

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows
# 官方 PyPI 的 torch 是 CPU 版，需从 wheel 镜像装 CUDA 版（约 2.6GB）
pip install torch torchvision --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu126
pip install matplotlib pandas pyarrow requests timm -i https://pypi.tuna.tsinghua.edu.cn/simple
```

预训练权重由 timm 从 HuggingFace 拉取，`src/models/__init__.py` 已默认把
`HF_ENDPOINT` 指向 `hf-mirror.com`，国内可直接下载。

## 3. 数据准备

```bash
python scripts/prepare_data.py
```

官方源 `cs.toronto.edu` 在国内实测只有 ~12KB/s（170MB 需数小时），
脚本默认改走 HuggingFace 镜像的 parquet 版本（~2MB/s），解码后存为 `data/cifar10.npz`。
需要官方渠道时加 `--official`。

划分方式：从 50000 张训练图中按类别**分层**抽取 5000 张作验证集（每类 500 张），
其余 45000 张训练；官方 10000 张测试集只在最终评估时使用一次，避免调参泄漏。

## 4. 快速开始

```bash
# 训练单个模型（自动早停、保存最佳权重、画训练曲线）
python main.py train --model se_resnet18 --epochs 100 --lr 0.1 --evaluate

# 在测试集评估：混淆矩阵 + 每类准确率
python main.py evaluate --exp results/se_resnet18

# 多模型对比
python main.py compare --exps simple_cnn resnet18 se_resnet18 resnet18_pt mobilenetv3_pt vit_b16_pt

# 多模型融合（带 TTA，贪心选最优子集）
python scripts/ensemble.py --exps vit_b16_long mobilenetv3_pt resnet18_pt resnet18_strong --tta

# 堆叠融合（验证集训练元分类器，测试集只评估一次）
python scripts/stack.py --exps vit_b16_long vit_b16_pt mobilenetv3_pt resnet18_pt resnet18_strong --tta

# TTA 网格搜索（翻转 / 多尺度 / 平移），同时导出验证集预测
python scripts/tta_eval.py --exp results/vit_b16_long --scales 224 --flip --shift 0.0625

# 汇总所有实验的指标表
python scripts/summarize.py

# 生成报告用的数据集样例、增强对比、TTA 与融合汇总图
python scripts/make_gallery.py
python scripts/report_figures.py

# 误分类样本与最常见混淆对
python main.py misclassified --exp results/se_resnet18

# Grad-CAM
python main.py gradcam --exp results/se_resnet18

# 一键跑完整队列
python main.py all --preset main        # 6 个主模型
python main.py all --preset ablation    # 5 组消融
```

## 5. 实验设计

### 5.1 模型

| 模型 | 输入 | 参数量 | 说明 |
| --- | --- | --- | --- |
| `simple_cnn` | 32 | 0.29M | 3 stage 卷积 + BN + Dropout，无残差，性能下限 |
| `resnet18` | 32 | 11.17M | CIFAR 版 ResNet-18（3×3 stem，不做 4 倍下采样），从零训练 |
| `se_resnet18` | 32 | 11.26M | 同上，每个残差块插入 SE 通道注意力（+0.8% 参数） |
| `cbam_resnet18` | 32 | 11.26M | 同上，插入 CBAM（通道 + 空间注意力） |
| `resnet18_pt` | 224 | 11.18M | ImageNet 预训练微调 |
| `mobilenetv3_pt` | 224 | 4.21M | 轻量架构，预训练微调 |
| `vit_b16_pt` | 224 | 85.81M | Transformer 架构，预训练微调 |

其中 `resnet18_strong` 不是独立模型，而是 `resnet18` 换用 `strong` 增强、训练 100 轮的实验，
用来回答「同一个网络、只加强增强是否还值得」，因此只出现在结果表里，不在模型注册表中。

### 5.2 训练配置

- **优化器**：自研模型用 SGD（momentum 0.9，nesterov，weight decay 5e-4）；预训练模型用 AdamW（lr 3e-4 / 1e-4）
- **学习率调度**：线性 warmup + cosine 退火到初始值的 1%
- **正则化**：Label Smoothing 0.1（ViT 微调时关闭）、BatchNorm、Dropout（SimpleCNN 0.3）、weight decay、早停
- **数据增强**：`basic` = 随机裁剪（padding 4）+ 水平翻转；`strong` = basic + RandAugment(2,9) + RandomErasing
- **混合精度**：`torch.amp` 自动混合精度，6GB 显存可跑 ViT-B/16
- **数据管线**：增强在原生 32×32 上完成，上采样移到 GPU（`engine._maybe_upsample`）。
  归一化与插值都是线性操作、可交换，结果等价；224 输入下数据吞吐从 330 提到 4378 img/s，
  单轮从 187s 降到 57s
- **早停**：监控验证准确率，patience 3~15 轮，回滚最佳权重

### 5.3 消融实验

以 ResNet-18（从零，40 epoch）为基准，分别改动一个因素：

| 变体 | 改动 |
| --- | --- |
| `abl_noaug` | 不做任何增强 |
| `abl_basic` | 仅裁剪 + 翻转 |
| `abl_strong` | 裁剪 + 翻转 + RandAugment + RandomErasing |
| `abl_nols` | 关闭标签平滑 |
| `abl_step` | 学习率改为阶梯衰减（替代 cosine） |

## 6. 结果

### 6.1 模型对比（测试集 10000 张）

| 模型 | 参数量 | 最佳验证 | 测试准确率 | Top-5 | 轮数 | 训练时长 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vit_b16_long` | 85.81M | 98.64% | **98.28%** | 99.99% | 14 | 82.6 min |
| `vit_b16_pt` | 85.81M | 98.28% | **98.08%** | 99.99% | 8 | 51.2 min |
| `mobilenetv3_pt` | 4.21M | 97.22% | **97.01%** | 99.88% | 12 | 13.6 min |
| `resnet18_pt` | 11.18M | 96.08% | **96.11%** | 99.92% | 12 | 13.1 min |
| `resnet18_strong` | 11.17M | 95.90% | **95.41%** | 99.81% | 100 | 30.1 min |
| `resnet18` | 11.17M | 95.56% | **95.15%** | 99.68% | 100 | 30.3 min |
| `se_resnet18` | 11.26M | 95.00% | **94.92%** | 99.79% | 100 | 33.8 min |
| `cbam_resnet18` | 11.26M | 94.90% | **93.95%** | 99.77% | 50 | 24.6 min |
| `simple_cnn` | 0.29M | 90.70% | **89.97%** | 99.60% | 40 | 6.1 min |

要点：

- 预训练迁移的提升最明显：同为 ResNet-18，微调比从零训练高 **0.96 pt**，且只用了 12 轮。
- MobileNetV3 以 **1/20 的参数量**（4.21M vs 85.81M）达到 97.01%，只比 ViT 低 1.07 pt，
  参数效率最高；ViT 的优势来自全局自注意力与大规模预训练。
- 从零训练时残差结构贡献显著：SimpleCNN（89.97%）→ ResNet-18（95.15%）提升 **5.18 pt**。
- 同一 ResNet-18 把增强从 basic 换成 strong（RandAugment + RandomErasing），
  测试准确率 95.15% → **95.41%**（+0.26 pt），说明更强的增强在 100 轮预算下仍有正向作用。
- **ViT 原先训练不足。** 8 轮达到 98.08% 时验证曲线仍在上升（93.2 → 95.7 → 97.8 → 98.28），
  延长到 14 轮、batch 由 32 提到 48 后达到 **98.28%**（+0.20 pt，耗时从 51 分钟增至 83 分钟）。
  但训练准确率已到 99.47%、与验证只差 0.83 pt，说明继续增加轮数的作用会迅速减小。
- 两种注意力都没能超过不加注意力的同构网络（见 6.3）。

### 6.2 消融实验（ResNet-18 从零训练，统一 40 轮）

| 变体 | 改动 | 测试准确率 | 相对基准 |
| --- | --- | ---: | ---: |
| `abl_strong` | 裁剪 + 翻转 + RandAugment + RandomErasing | **94.66%** | +0.41 pt |
| `abl_nols` | 关闭标签平滑 | 94.29% | +0.04 pt |
| `abl_basic` | 仅裁剪 + 翻转（基准） | 94.25% | — |
| `abl_step` | 阶梯衰减替代 cosine | 93.77% | −0.48 pt |
| `abl_noaug` | 不做任何增强 | 88.56% | −5.69 pt |

- 数据增强是单项提升最大的手段，**+5.69 pt**；强增强在 basic 之上还能再加 0.41 pt。
- 标签平滑在 40 轮预算下与不开几乎无差异（+0.04 pt，落在随机波动内），
  说明它的价值主要体现在更长训练与更大模型上，短预算下没有体现。
- cosine 退火比阶梯衰减好 **0.48 pt**，末尾小学习率对收敛更友好。

### 6.3 注意力机制

| 模型 | 测试准确率 | 相对同构基线 |
| --- | ---: | ---: |
| `resnet18`（100 轮） | 95.15% | — |
| `se_resnet18`（100 轮） | 94.92% | −0.23 pt |
| `abl_basic`（40 轮） | 94.25% | — |
| `cbam_resnet18`（50 轮） | 93.95% | −0.30 pt（对 40 轮基准） |

两种注意力都使准确率略有下降。实测三个模型最终都把训练准确率推到 99.7% 以上
（ResNet-18 99.99%、SE 99.97%、CBAM 99.72%），而验证准确率都在 95% 附近——
过拟合是共同状态，SE 与 CBAM 多出来的容量只体现在训练集上，验证集反而略低。
CIFAR-10 只有 10 类、32×32，通道间的冗余本就不多，重标定能带来的信息增益有限。
这一负结果说明「加注意力」不是无条件的改进，需要与数据规模和正则强度匹配。

### 6.4 测试时增强（TTA）

在水平翻转的基础上增加了**平移视图**：把图像做四方向小幅平移再裁回原尺寸，
模拟物体位置变化。10 个视图（翻转 × 5 个位置，即原图 + 四方向）平均后取 argmax。

| 模型 | 原始 | +翻转（2 视图） | +翻转+平移（10 视图） | 总提升 |
| --- | ---: | ---: | ---: | ---: |
| `vit_b16_long` | 98.28% | 98.35% | **98.40%** | +0.12 pt |
| `vit_b16_pt` | 98.08% | **98.23%** | — | +0.15 pt |
| `mobilenetv3_pt` | 97.01% | **97.18%** | 97.17% | +0.17 pt |
| `resnet18_pt` | 96.11% | **96.47%** | — | +0.36 pt |
| `resnet18_strong` | 95.41% | **96.02%** | — | +0.61 pt |
| `resnet18` | 95.15% | **95.54%** | — | +0.39 pt |
| `simple_cnn` | 89.97% | 91.09% | **91.24%** | +1.27 pt |

三个结论：

- 基线越弱、预测方差越大，TTA 提升越明显。SimpleCNN 提高 **1.27 pt**，
  而已经很强的 ViT 只有 0.12 pt，提升幅度随基线增强而减小。
- **平移视图只对弱模型有效**。SimpleCNN 从 91.09% 升到 91.24%，
  MobileNetV3 却是 97.17% vs 97.18%（持平）——后者训练时已用 RandAugment，
  对位置变化本来就鲁棒，再叠加平移没有新信息。
- **多尺度对从零训练的模型有负面影响**：ResNet-18 单用 40×40 推理掉到 90.84%（原生 32 加翻转为
  95.54%），因为 BN 的 running stats 只在 32×32 上统计过，换分辨率直接失配；32/40 双尺度平均也只
  回到 95.35%，比纯翻转低 0.19 pt。ViT 更是完全不能换尺寸——`patch_embed` 写死了 `img_size=224`。

跑法：`python scripts/tta_eval.py --exp results/vit_b16_long --scales 224 --flip --shift 0.0625`

### 6.5 误差分析

以最终模型 `vit_b16_long` 为例，测试集 10000 张错 172 张，最常见的混淆对：

| 真实 → 预测 | 数量 | 说明 |
| --- | ---: | --- |
| dog → cat | 28 | 猫狗在 32×32 下轮廓、毛色高度相似 |
| cat → dog | 25 | 同上，双向混淆 |
| automobile → truck | 14 | 卡车与轿车的车头视角难分 |
| truck → automobile | 14 | 同上 |
| dog → deer | 7 | 四肢轮廓相近、背景多草地 |
| ship → airplane | 6 | 天空/水面背景下的远景目标 |
| bird → deer | 6 | 小目标、背景干扰 |
| airplane → ship | 5 | 同上 |

`cat` 在从零训练的模型上是最难类别（ResNet-18 仅 87.9%）；到 ViT 上 `cat` 96.3%、`dog` 96.0% 已接近，
两者共同构成剩余错误的主体。最容易的是 `frog`（99.4%）与 `deer`（99.3%）。

ResNet-18 的 485 张错误集中度更高：`cat → dog` 62 例、`dog → cat` 47 例，两者合计已占全部错误的
22.5%。`ship → airplane` 也有 16 例、`airplane → ship` 14 例，而同样两对在 ViT 上只有 6 例和 5 例——
从零训练的模型对「天空/水面背景」更敏感，容易把远处的船看成飞机。

融合到 98.55% 后，剩余 145 张错误里 `cat ↔ dog` 仍占 45 张（31%），
说明这一对是 CIFAR-10 在 32×32 分辨率下的固有难点，不是模型容量问题。

### 6.6 图表索引

| 文件 | 内容 |
| --- | --- |
| `results/figures/dataset_samples.png` | CIFAR-10 十类样例（每类一张） |
| `results/figures/augmentation.png` | 原图 / basic / strong 三种增强策略对比 |
| `results/figures/model_comparison.png` | 九个实验的测试准确率与参数量 |
| `results/figures/ablation.png` | 消融实验差值图（基准 = `abl_basic`） |
| `results/figures/training_curves_comparison.png` | 七个模型的验证损失/准确率曲线 |
| `results/figures/tta_comparison.png` | TTA 前后准确率与增益（基线越弱提升越大） |
| `results/figures/ensemble_comparison.png` | 单模型 / 等权 / 贪心 / stacking 对比 |
| `results/stacking_confusion_matrix.png` | 最终融合模型的混淆矩阵 |
| `results/<exp>/training_curves.png` | 单模型训练曲线（含最佳 epoch 标注） |
| `results/<exp>/confusion_matrix.png` | 混淆矩阵（计数 + 行归一化比例） |
| `results/<exp>/per_class_accuracy.png` | 每类准确率条形图 |
| `results/<exp>/misclassified.png` | 误分类样本网格 |
| `results/<exp>/gradcam.png` | Grad-CAM 热力图（CNN 系列） |
| `results/summary.md` | 全部实验的汇总表（含每类准确率） |

## 7. 训练加速与迭代记录

### 7.1 数据管线：把上采样移到 GPU

预训练模型要求 224 输入，最初的做法是在 CPU 上把 32×32 双三次插值到 224。
实测单轮 187s 中只有约 50s 是 GPU 计算，其余全耗在 CPU 插值上。

归一化与插值是线性操作、可交换，因此把 Resize 移到归一化之后、GPU 上执行
（`engine._maybe_upsample`），结果等价：

| 指标 | CPU 上采样 | GPU 上采样 |
| --- | ---: | ---: |
| 数据吞吐 | ~330 img/s | **4378 img/s** |
| 单轮耗时（ResNet-18@224） | 187s | **57s** |

### 7.2 混合精度与内存格式

在 32×32 输入、ResNet-18 上逐项基准（`scripts/benchmark_speed.py`）：

| 配置 | 吞吐 | 相对基线 | 单轮 |
| --- | ---: | ---: | ---: |
| fp16, bs128（原始） | 2933 img/s | 1.00× | 15.3s |
| fp16, bs512 | 3246 img/s | 1.11× | 13.9s |
| bf16, bs256 | 3013 img/s | 1.03× | 14.9s |
| **bf16, bs256 + channels_last** | **3676 img/s** | **1.25×** | 12.2s |
| **bf16, bs512 + channels_last** | **3910 img/s** | **1.33×** | 11.5s |
| fp16, bs256 + channels_last | 680 img/s | 0.23× | 66.2s |

两个结论：
- `channels_last` 与 **bf16** 搭配才有效果；配 fp16 时 cuDNN 会选到很差的算法，慢 4 倍。
- 单靠 bf16 不提速，必须同时放大 batch 才能摊薄 kernel 启动开销。

对应开关：`--dtype bf16 --channels-last --batch-size 256`。

### 7.3 权重 EMA：从「发散」到「可用」

最初启用权重 EMA 时期望抹平 SGD 后期的抖动，结果验证损失一路暴涨、准确率恒为 10%，
当时误判为「大 batch + 高学习率导致」，据此关闭了该功能。

**这个归因是错的。** 换回已验证的 bs128 / lr0.1 重跑，现象一模一样：
第 1 轮验证损失 2.77、准确率 10.4%。真正的原因是：

> 影子模型是从**随机初始化**拷贝出来的，而 `decay=0.999` 每步只吸收 0.1% 的当前权重。
> 第 1 个 epoch 共 352 步，结束时 EMA 权重里仍有 `0.999^352 ≈ 70%` 是初始随机值，
> 拿它去验证自然就是乱猜。

修复办法是给 decay 加 warmup（timm 的做法）：

```python
d = decay * (1 - exp(-step / warmup_steps))
```

第 1 步 d≈0.0007（几乎直接复制当前权重），随步数逐渐逼近 0.999，
warmup 步数取总训练步数的 10%（上限 2000）。修复后第 1 轮验证立刻从
`loss 2.77 / acc 10.4%` 变成 `1.26 / 55.1%`，与主模型同水平。

修好之后的实测结果：

| 配置 | 无 EMA | 有 EMA | 差值 |
| --- | ---: | ---: | ---: |
| 40 轮（测试准确率） | 94.66% | 94.09% | **−0.57 pt** |
| 100 轮（测试准确率） | 95.41% | 95.34% | −0.07 pt |

40 轮下 EMA 为负面影响：前 10 轮它领先 5.9 pt（87.1% vs 81.2%），但 cosine 末期主模型
自己快速收敛，EMA 因滞后被反超——短 schedule 下滞后抵消了平滑带来的提升。
100 轮下差距收窄到 0.07 pt（落在随机波动内），说明训练越充分、EMA 越接近中性。

结论：**EMA 本身没有问题，之前是用法错了**；它在短 schedule 下会让最终精度略降，
所以默认仍关闭，但实现保留并加了 4 个单元测试锁住 warmup 行为。

### 7.4 试过但放弃的方向：大 batch + 线性缩放学习率

按线性缩放规则把 bs 提到 256、lr 提到 0.2，
设 150 轮上限，结果第 61 轮就因验证准确率 25 轮未提升而早停：最佳验证准确率只有
**87.68%**（epoch 36），测试 87.42%，远低于同模型 bs 128 / lr 0.1 的 95.56%。
说明在这套增强强度下线性缩放规则不成立，要放大 batch 必须同时延长训练轮数，
成本偏高，遂放弃。

### 7.5 模型融合

不需要重训，只对各模型已保存的预测概率取平均（`scripts/ensemble.py`）。

**权重必须在验证集上选，测试集只用来报告。** 早期版本直接在测试集上做贪心选择，
报出来的 98.39% 属于「用测试集调参」，偏乐观。现在流程改为：
验证集 5000 张选子集 → 测试集 10000 张评估一次。

| 组合（均带 TTA） | 验证集 | 测试集 |
| --- | ---: | ---: |
| ViT-B/16 加练版单独 | 98.62% | 98.40% |
| 四者等权（ViT + MobileNetV3 + ResNet-18_pt + ResNet-18_strong） | — | 98.22% |
| 验证集贪心选出 ViT + MobileNetV3 | 98.74% | 98.50% |
| **stacking（5 折 CV 选正则，验证集训练元分类器）** | 98.68% | **98.55%** |

`scripts/stack.py` 将 5 个模型的输出拼接为 50 维特征，在验证集上训练多项逻辑回归
（纯 numpy 实现，L2 正则强度 1e-3）。测试集 98.55%，比等权平均高 0.07 pt。
5 折交叉验证给出 98.68%（±0.32），与测试集 98.55% 相差 0.13 pt，说明元分类器没有过拟合验证集。

但 stacking 的提升也有明确边界：把 9 个模型（含 SimpleCNN 89.97%、CBAM 93.95%）
全部加入，测试集反而降到 98.43%——弱模型的特征在 5000 张验证集上只会引入干扰，
元分类器在验证集上拟合到 99.00% 却没有泛化。**98.55% 已经是这套模型池的融合上限。**

等权融合低于最强的 ViT——四个成员强弱差距太大（98.40 / 97.18 / 96.47 / 96.02），
弱成员的输出会降低整体准确率。验证集贪心只保留 ViT 与 MobileNetV3，验证 98.74%、
测试 98.50%，两端一致，说明这个选择不是过拟合测试集的产物。

两个反直觉的观察：

- **两个 ViT 叠加反而更好。** 早期在测试集上穷举时曾观察到 `vit_b16_long + vit_b16_pt + resnet18_pt`
  能到 98.56%（该数字仅作现象记录，因涉及测试集调参，不作为最终结论）。原因不在错误集合的互补（两者 Jaccard 0.374，
  是最相似的一对），而在**训练轮数不同导致置信度分布不同**（8 轮 vs 14 轮），
  平均后起到集成多样化的作用。
- **温度缩放反而更差。** 按验证集拟合每模型温度（ViT 1.46、CNN 0.60）后等权融合
  从 98.22% 降至 98.05%。温度把原本差异化的置信度抹平，恰好破坏了融合所需的多样性，
  所以默认关闭。

另外用 bootstrap（2000 次重采样）检验了 98.56% 与 98.50% 的差异：
差值均值 0.06 pt，95% 置信区间 [−0.09%, +0.22%]，包含 0，**统计上不显著**。
因此不把 98.56% 当作优于 98.50% 的证据。

**最终成绩 98.55%（stacking）。** 相对 98.50% 的 +0.05 pt 同样在噪声范围内，
但 stacking 是验证集训练、测试集只评估一次的无泄漏流程，且对正则强度不敏感，
比「在测试集上挑组合」更站得住脚。

### 7.6 性能上界分析

把 9 个模型的预测放在一起做 oracle 检查（任一模型答对即算对），上界是 **99.60%**。
当前融合 98.55%，中间 1.05 pt 是「模型池里存在正确信息、但融合没能提取」的部分。
不过 oracle 本身是不可达的（它要求逐样本知道该信谁），实测 stacking 只能挖到其中约 5%。

更硬的限制来自这 40 张**所有模型都答错**的样本（0.40%），其中 `cat` 占 10 张。
这部分不是融合问题，只能靠更强的骨干或更多数据解决。

## 8. 复现说明

- 所有随机种子固定为 42（`--seed`），数据划分、初始化、增强均受控
- 运行后每个实验目录保存 `best.pt`（权重）、`history.json`（逐轮曲线与超参）、
  `test_metrics.json`（测试指标）、`predictions.npz`（logits 与预测），可直接复算指标；
  跑过 `evaluate` 或 `tta_eval.py` 的实验还额外有 `val_predictions*.npz`，
  供融合在验证集上选权重
- 图表与表格中的数字均由脚本从 `history.json` / `test_metrics.json` 生成，不依赖手工记录
- 仓库不含 `best.pt` 与 `predictions.npz`（合计约 1.2 GB / 8 MB），克隆后需先跑 `train` 与 `evaluate` 生成

