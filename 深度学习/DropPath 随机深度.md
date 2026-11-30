---
created: 2026-11-30
updated: 2026-11-30
type: 概念
tags: [概念, 正则化, 残差网络, Transformer, Dropout]
---

# DropPath 随机深度

## 一句话总结

**DropPath 是「以样本为单位、整条残差分支地丢弃」**。它和 Dropout 看着像，但丢弃的粒度完全不同：**Dropout 丢元素，DropPath 丢整条路径**。

$$y = x + b_\ell\cdot f_\ell(x),\qquad b_\ell\sim\mathrm{Bernoulli}(p_\ell)$$

$b_\ell$ 取 0 时这个残差块**整个变成恒等映射**，什么都不算——所以它既做正则，又**顺带省训练时间**。[1]

## 名字的由来

论文叫 **Stochastic Depth**（Huang et al., ECCV 2016）。[1]

`DropPath` 建立在 ResNet 的残差连接上（$y=x+f(x)$），没有残差就没有「路」可丢。[4]

而 `DropPath` 这个**层名**是 timm 作者 Ross Wightman 起的，他自述：原 TensorFlow EfficientNet 代码里叫 `drop_connect`，但他觉得 `drop_connect` 与另一个已有概念冲突，而 `stochastic depth` 太长又偏「概念名」，就用了 `drop_path` 表示「在残差里丢路径」。[3]

**所以你在代码里看到 `DropPath`、`drop_path`、`drop_connect`、`stochastic_depth`，指的都是同一件事。**[1][3] 官方 Torch 实现在 `gaohuang/Stochastic_Depth`。[2]

## 与 Dropout 的核心区别

这是最容易搞混的地方，也是最该记住的一条。

| | Dropout | DropPath |
|---|---|---|
| **丢弃粒度** | 单个**元素**（逐元素独立采样） | 整个**样本**的整条分支 |
| **随机张量形状** | 与输入同形状 | `(N, 1, 1, ...)` —— 每样本一个标量 |
| **丢弃后剩下什么** | 剩下的元素重新缩放 | 残差**恒等通路**原样通过 |
| **是否依赖残差结构** | 不依赖 | **强依赖**（没有残差就没意义） |
| **能否省算力** | 不能（仍要算，只是置零） | **能**（整个 block 跳过不算） |

### 代码上的直观差别

timm 的实现里，随机张量的形状是关键：[3]

```python
shape = (batch_size,) + (1,) * (x.ndim - 1)   # (N, 1, 1, ...)
random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
if keep_prob > 0.0 and scale_by_keep:
    random_tensor.div_(keep_prob)             # 缩放，抵消期望偏移
return x * random_tensor
```

第一个维度是 batch 维，后面全是 1——**所以整个样本要么全留、要么全丢**。而 Dropout 的 mask 和输入同形状，每个元素独立。

实际输出的样子（`drop_prob=0.33`，batch=3）：

```
DropPath:  样本 0 全保留、样本 1 全零、样本 2 全保留
Dropout :  三个样本各有零散元素被置零
```

## 关键机制：缩放（scale_by_keep）

这是个容易被忽略但很重要的细节。

训练时保留的样本会**除以 `keep_prob`**。原因和 Dropout 一样：**保持期望不变**。

设 $b\sim\mathrm{Bernoulli}(p)$，则

$$\mathbb{E}\left[\frac{b}{p}x\right] = \frac{1}{p}\cdot p\cdot x = x$$

如果不缩放，训练时的期望输出是 $p\cdot x$，测试时却是 $x$——**训练/推理不一致**（这正是 [[曝光偏差 Exposure Bias]] 那类问题的另一个版本）。

**注意论文原式是不缩放的**（式 2 就是 $b_\ell f_\ell$）。[1] timm 默认 `scale_by_keep=True`，部分实现对它做了开关。[3] 两种约定都能训，但**训练里用哪种，推理就该怎么配套**。

## 存活概率 $p_\ell$ 怎么定

论文提出**线性衰减**（这是它比"均匀丢弃"更好的关键）：[1]

$$p_\ell = 1 - \frac{\ell}{L}(1-p_L)$$

即第一个块 $p_0=1$（永不被丢），最后一个 $p_L=0.5$。

**为什么越深越容易被丢**？论文的原话是：**前面几层提取的是底层特征，后面所有层都要用，所以应该更可靠地存在**。[1]

### 期望深度

$$\mathbb{E}[\tilde L] = \sum_{\ell=1}^{L} p_\ell$$

在线性衰减 + $p_L=0.5$ 下，$\mathbb{E}[\tilde L] = (3L-1)/4 \approx 3L/4$。[1]

论文举的例子很直观：**110 层网络（$L=54$）训练时的有效深度约 40 个 block，但测试时用回 54 个**。[1]

### 消融结论

- **线性衰减优于均匀**（一致性地）。[1]
- $p_L$ 在 **0.4–0.8 之间结果都很有竞争力**，说明不敏感，论文全程用 0.5。[1]
- 即使 $p_L=0.2$ 这种很激进的设置，CIFAR-10 上与固定深度同精度，却省 **40%** 训练时间。[1]

## 它到底解决了什么

论文的出发点是：**很深的网络训练困难**——梯度消失、前向信息流衰减、训练慢。[1]

注意作者的表述很精妙：「train short networks and use deep networks at test time」——**训练短网络、测试用深网络**。

### 最有说服力的实验

ResNet-1202 在 CIFAR-10 上：[1]

| 设置 | 测试误差 |
|---|---|
| 1202 层，固定深度 | 6.67%（**比 110 层还差**，过拟合） |
| 1202 层，**stochastic depth** | **4.91%**（相对提升 27%） |

而且这是**第一次证明超过 1000 层的网络还能继续降低误差**。[1]

## 为什么现在 Transformer 里到处都是它

这是个值得注意的演化：**DropPath 从 CNN 正则化技巧，变成了 Transformer 训练的标配**。

ViT 之后的视觉 Transformer（Swin、BEiT、MAE、CLIP 的 ViT 分支）几乎都带 `drop_path_rate`，而且沿用了**线性递增**（从 0 到设定值）的策略。[5][6]

原因我理解有三条：

**① Transformer 的残差分支是同构的**，每个 block 结构一样，天然适合「按深度丢弃」。

**② 大模型的过拟合压力在 block 层面**，而不是单个神经元层面——Dropout 对 Transformer 效果有限（注意力机制本身有正则性），DropPath 更对症。

**③ 省算力**：被丢的 block 完全不算，对深模型是实打实的加速。

## 你库里见到它的地方

`代码细节笔记/SVTR 的 PaddleOCR 实现.md` 里的 forward：

```python
x = self.norm1(x + self.drop_path(self.mixer(x)))
x = self.norm2(x + self.drop_path(self.mlp(x)))
```

**注意 `drop_path` 的位置**：它包住的是 `mixer(x)` / `mlp(x)`，也就是**残差分支**，而不是整个 `x + ...`。[5]

这正好呼应前面的原理：**被丢的是分支，主干（残差）必须保留**，否则就变成整个 block 消失了。

## 三个常见误区

**① 把 DropPath 和 Dropout 当同类随便换。**[3] 两者正则的对象不同（路径 vs 元素），在残差网络里 DropPath 通常更有效；但在没有残差的网络里 DropPath **根本无法定义**。

**② 忘了它是「按样本」的。**[3] 同一个 batch 里不同样本走不同深度的子网络——这本身是一种**隐式集成**（类似 Dropout 的 $2^n$ 子网络解释）。如果你在推理时也想享受，就得像 MC Dropout 那样多次采样，但实际没人这么做。

**③ 在推理时还开着。**[3] 和 Dropout 一样，`model.eval()` 时必须关闭。timm 的实现里有 `if drop_prob == 0. or not training: return x` 的短路。[3] 常见 bug 是自定义实现忘了这个分支。

## 一个容易忽略的实践细节

同期还有一些「加深网络但不加随机深度」的路线（如 ResNeXt 用 grouped conv 换宽度）。[7]

**DropPath 对大 batch 更友好，对小 batch 方差很大。**[3]

因为它按样本丢，batch 里 32 个样本、$p=0.5$ 时，实际保留的样本数在 16 附近波动（二项分布），**梯度噪声比 Dropout 大得多**。所以：

- 大模型 + 大 batch：放心用
- 小 batch（< 32）：考虑降低 `drop_path_rate`，或改用 LayerDrop（按层统一丢，不看样本）

## 相关笔记

- [[曝光偏差 Exposure Bias]] — 「训练/推理不一致」的另一个经典案例；DropPath 的缩放正是为了消除这种不一致
- [[各种Norm层的摆放]] — 同为「训练技巧」，Norm 决定数值稳定性，DropPath 决定正则强度
- [[SVTR 场景文本识别]] — 代码里 drop_path 的实际位置
- [[CLIP 大规模图文对比预训练]] — ViT 分支的训练配置

### 待建笔记

以下概念本文涉及但库中尚无独立笔记：LayerDrop（按层丢弃，用于 Transformer 剪枝）、DropBlock（按连续区域丢弃，用于 CNN）、MC Dropout（推理时多次采样估不确定性）。

## Sources

[1] https://arxiv.org/abs/1603.09382 — Huang et al. 2016, Deep Networks with Stochastic Depth（ECCV）— 线性衰减式、期望深度、1202 层实验
[2] https://github.com/gaohuang/Stochastic_Depth — 官方 Torch 实现
[3] https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/drop.py — timm `drop_path` 实现（`scale_by_keep`、随机张量形状）
[4] https://arxiv.org/abs/1512.03385 — He et al. 2015, ResNet（残差连接基础）
[5] https://arxiv.org/abs/2010.11929 — Dosovitskiy et al. 2020, ViT（drop path 进入 Transformer）
[6] https://arxiv.org/abs/2103.17239 — Bao et al. 2021, BEiT（MIM 中的 drop path / layer scale）
[7] https://arxiv.org/abs/1707.07012 — Xie et al. 2017, ResNeXt（同期更深网络对照）