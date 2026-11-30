---
created: 2026-11-30
updated: 2026-11-30
type: 概念
tags: [概念, Attention, 位置编码, Transformer]
---

# attention+PE（注意力上+位置编码）

## 一句话回答

**两种都有，而且是三大类做法：**

| 你在哪加 | 叫什么 | 代表 |
|---|---|---|
| **attention 之前的输入上** | APE（绝对位置编码） | 原始 Transformer、ViT、BERT |
| **attention logits 上（softmax 之前）** | **相对位置偏置** | **Swin、T5、ALiBi** |
| **算完之后加到输出上** | 少见，且通常**不推荐** | — |

**你说的「在算出的 attn map 上添加位置编码」正是第二类，而且是最主流的一类。**

## 关键区别：加在 softmax 之前还是之后

这一点极容易搞错，而且决定了方法是否有效。

$$\text{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt d}+\color{red}{B}\right)V$$

**$B$ 必须加在 softmax 里面（logits 上）**，不是加到 softmax 之后的 attn map 上。

- **加在 logits 上** → 位置偏置会**改变注意力的分配**（哪些位置被选中）
- **加在 softmax 后** → 只是给输出加权，**不改变"看哪里"**，语义完全不同

论文里说的 "attn map" 若指**softmax 之前的分数矩阵**，那加在上面就是对的（Swin/T5/ALiBi 全是这样）。

## 三类做法的完整对照

### ① 加在输入上（APE）

$$\tilde A=\sqrt{\tfrac1d}(U+P)W^{(q)}{W^{(k)}}^\top(U+P)^\top$$

展开后有三项：**unit-unit、unit-position、position-position**。[5]

**副作用**：位置和内容在**进第一层之前就混在一起**了，后面无法分离。[5]

代表：原始 Transformer 的正弦编码、ViT/BERT 的可学习位置嵌入。[6]

### ② 加在 logits 上（相对位置偏置）—— 主流

#### Swin：可学习的相对位置偏置

$$\text{Attention}(Q,K,V)=\mathrm{softmax}\left(QK^\top/\sqrt d + B\right)V$$

其中 $B\in\mathbb{R}^{M^2\times M^2}$ 是每个 head 的相对位置偏置。因为每个轴的相对位置在 $[-M+1,M-1]$ 范围内，实际只参数化一个**更小的** $\hat B\in\mathbb{R}^{(2M-1)\times(2M-1)}$，$B$ 的值从 $\hat B$ 里取。[1]

#### T5：每个距离桶一个标量

$$s_{ij}=\frac{q_i\cdot k_j}{\sqrt d}+b_h\big(\text{bucket}(j-i)\big)$$

32 个桶、桶宽对数增长到距离 128，超过 128 全归最后一桶；**每个 head 一张表，所有层共享**。[3]

#### ALiBi：固定的线性惩罚

$$s_{ij}=\frac{q_i\cdot k_j}{\sqrt d}-m_h\cdot(i-j)$$

$m_h$ 是**每个 head 固定的斜率**（不学习）。8 个 head 时是几何序列 $1/2,1/4,\dots,1/256$。[4]

一般 $n$ 个 head：从 $2^{-8/n}$ 开始、以它为公比的几何序列。[4]

**ALiBi 有趣的一点**：不同 head 的惩罚强度不同，形成一个**感受野谱**——$m=1/2$ 的 head 在几十个 token 外就几乎看不见，$m=1/256$ 的 head 能看整个上下文。作者把它类比成正弦编码的多频率时钟。[4]

### ③ 加在算完之后（不推荐）

我查到的主流方法里**没有**把位置编码加到 softmax 之后 attn map 或最终输出上的做法。原因：

- softmax 后的 attn map 是**归一化的权重**，加偏置会破坏 $\sum=1$
- 加到最终输出上，等于在残差流里注入位置信号——**理论上可行**（类似加在输入上），但会与后续 LayerNorm/残差叠加，控制起来更麻烦

**唯一接近的是「加在 Value 上」**：Shaw 等人的相对位置方法既加到 Key 上也加到 Value 上。[2]

## 深入：相对位置偏置（Relative Position Bias）到底是什么

### 一句话

**一张按「相对位移」查表的、可学习的加性偏置**，加在 attention 的 logits 上：

$$\text{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt d}+\color{red}{B}\right)V$$

**关键：$B_{ij}$ 只取决于 $i$ 和 $j$ 的「位移差」，不取决于它们的绝对下标。**

### 用 $M=4$ 的窗口把它算出来

窗口 $4\times4=16$ 个 patch，坐标 $(r,c)$：

```
(0,0)  (0,1)  (0,2)  (0,3)
(1,0)  (1,1)  (1,2)  (1,3)
(2,0)  (2,1)  (2,2)  (2,3)
(3,0)  (3,1)  (3,2)  (3,3)
```

**每个轴的相对位移范围**：$[-(M-1),\,M-1]=[-3,3]$ [1]

**所以可能的位移对 $(\Delta r,\Delta c)$ 只有 $(2M-1)^2=49$ 个**——这就是 Swin 参数化 $\hat B\in\mathbb{R}^{(2M-1)\times(2M-1)}$ 的依据。[1]

### 从 $\hat B$ 查表得到 $B$

$$B_{ij}=\hat B\big[\Delta r + M - 1\big]\big[\Delta c + M - 1\big]$$

其中 $\Delta r=r_i-r_j$、$\Delta c=c_i-c_j$。

**具体算几个**（$M=4$）：

| query | key | $(\Delta r,\Delta c)$ | $\hat B$ 索引 |
|---|---|---|---|
| (0,0) | (0,0) | (0,0) | (3,3) |
| (0,0) | (0,1) | (0,1) | (3,4) |
| (0,0) | (1,0) | (1,0) | (4,3) |
| (0,0) | (3,3) | (3,3) | (6,6) |
| (1,1) | (2,3) | (1,2) | (4,5) |

> **同一组 $(\Delta r,\Delta c)$，无论出现在窗口的哪个角落，查到的偏置完全相同。** 这就是「相对」的全部含义。

### 参数省多少

| 窗口大小 | 完整 $B$ 需要 | 参数化 $\hat B$ 只要 | 省 |
|---|---|---|---|
| $M=4$ | $16^2=256$ | $7^2=49$ | **80.9%** |
| $M=7$（Swin 默认） | $49^2=2401$ | $13^2=169$ | **93.0%** |

### 为什么「相对」很重要：平移等变性

| | 依赖什么 | 把窗口整体平移后 |
|---|---|---|
| **绝对位置编码** | patch 的**绝对下标** $i,j$ | 编码**全部改变** → 输出变了 |
| **相对位置偏置** | 下标**差值** $\Delta r,\Delta c$ | 差值**完全不变** → 输出不变 |

**这就是为什么 Swin 的消融里绝对编码在检测/分割上掉点**：那两类任务很依赖平移等变性（同一个物体出现在图像不同位置，应当被同样处理）。[1]

### 它是「内容相似度 + 距离偏好」的显式分解

$$\underbrace{\frac{q_i\cdot k_j}{\sqrt d}}_{\text{内容像不像}}\;+\;\underbrace{B_{ij}}_{\text{离得近不近}}$$

加法形式让这两部分**在结构上可分离**——模型可以独立地学「这个头关注内容相似」和「这个头关注就近」。

### 三种「相对」变体

同样加在 logits 上，但 $B$ 的来源不同：

| 方法 | $B$ 是什么 | 参数量 |
|---|---|---|
| **Swin** | 每个位移对一个**可学习的标量**（每 head 独立） | $(2M-1)^2$ / head |
| **T5** | 每个**距离桶**一个可学习标量（32 桶、对数分桶） | 32 / head |
| **ALiBi** | $-m_h\cdot(i-j)$，**固定不学习** | **0** |

**ALiBi 是相对偏置的极限简化**：连表都不要，直接一个线性惩罚。

### 一个实用的附加好处：可插值迁移

Swin 论文指出：**预训练学到的相对位置偏置，可以通过双三次插值迁移到不同窗口大小**。[1]

因为 $\hat B$ 是按位移索引的二维表，窗口变大时位移范围变大，插值就能填上——这是绝对位置编码做不到的（绝对编码表绑死长度）。

### 实现要点（代码容易写错的地方）

```python
# 1. 建索引表（只在 __init__ 里算一次，注册为 buffer）
coords = torch.stack(torch.meshgrid(
    torch.arange(M), torch.arange(M), indexing='ij')).flatten(1)
rel = coords[:, None] - coords[None, :]              # (2, M², M²)
rel += M - 1
index = rel[0] * (2*M-1) + rel[1]                    # 展平索引

# 2. B̂ 是可学习参数
self.relative_position_bias_table = nn.Parameter(
    torch.zeros((2*M-1)*(2*M-1), num_heads))

# 3. forward 里查表并 reshape
bias = self.relative_position_bias_table[index].view(M*M, M*M, -1)
bias = bias.permute(2, 0, 1).contiguous()            # (heads, M², M²)
```

**三个易错点**：
- 索引表要**注册成 buffer**（跟着 `.to(device)` 走，但不参与梯度）
- `permute` 后要 `contiguous()`，否则后面广播可能出错
- 偏置表形状是 `((2M-1)², num_heads)`——**通道维在最后**，别搞反

## 最有说服力的实证：Swin 的消融

Swin 论文直接对比了三种方案，结论很硬：[1]

| 方案 | ImageNet top-1 | COCO box AP | ADE20K mIoU |
|---|---|---|---|
| **无位置编码** | 基准 | 基准 | 基准 |
| **绝对位置编码**（ViT 式） | **+0.4%** | **−0.2** | **−0.6** |
| **相对位置偏置**（加在 logits） | **+1.2%** | **+1.3** | **+2.3** |

**三个关键读数**：

**① 相对偏置全面胜出**：相对无编码 +1.2%/+0.8%（对应两个基线），相对绝对编码也是 +0.8%。[1]

**② 绝对位置编码在分类上小赢（+0.4%），但在检测/分割上反而变差**（COCO −0.2 AP、ADE20K −0.6 mIoU）。[1]

> 作者的解释：绝对位置编码**破坏了平移不变性**。分类任务不在意这个，但**密集预测任务很在意**。[1]

**③ Swin 里两者叠加反而更差**：论文明确说「再额外加绝对位置编码会略微掉点，所以没采用」。[1]

## 为什么相对偏置更受青睐

| 维度 | 绝对位置编码（输入上） | 相对位置偏置（logits 上） |
|---|---|---|
| **平移等变性** | ❌ 破坏 | ✅ 保持 |
| **长度外推** | ❌ 参数表绑死最大长度 | ✅ 相对距离可外推（ALiBi 尤强） |
| **与内容解耦** | ❌ 第一层前就混在一起 | ✅ logits 里是**内容相似度 + 距离偏好**的清晰分解 |
| **密集预测任务** | 掉点 | 更好 |
| **实现开销** | 低 | T5 式要物化 $n\times n$ 偏置，**较慢** |

关于「解耦」那条：logits 上加法相当于给模型一个**「内容相似度 $+$ 距离偏好」的显式分解**，这是相对偏置的一个结构性优势。

## 代价：与 FlashAttention 的兼容性

这是个很实际的工程问题。

**ALiBi 和 Swin 的相对偏置能兼容 FlashAttention**（它们是简单的加性偏置）。但 **T5 式的可学习偏置**要物化完整的 $n\times n$ 偏置矩阵，而 FlashAttention **不存储完整分数矩阵**，所以这种设计**不太适配**。[3]

> 如果你想用 FlashAttention，**ALiBi 或固定形式的偏置**比 T5 式学习偏置更友好。

## 怎么选

| 你的情况 | 推荐 |
|---|---|
| 语言模型、要长上下文外推 | **ALiBi**（零参数、外推强） |
| 视觉骨干、密集预测 | **相对位置偏置（Swin 式）** |
| 简单任务、序列长度固定 | 绝对位置编码（ViT 式）也行 |
| 要用 FlashAttention | **ALiBi / 加性偏置**，避免 T5 式 |
| 图像（2D） | **2D 相对偏置**（Swin 按 $x,y$ 两轴分别参数化） |

## 回到你的问题

**「有在 attn map 上加位置编码的做法吗？」**

有，而且是**目前最主流**的做法——但准确说是**加在 softmax 之前的 logits 上**（Swin / T5 / ALiBi 全是）。

**「注意力机制整个算完了再加位置编码？」**

主流方法里**没有**这种。原因：
- 加在 softmax 之后会破坏归一化
- 加在最终输出上虽然可行，但不如加在输入上干净，且没什么论文这么做

**如果你只是想要"位置信息进到 attention 里"，正确位置是 logits 上。**

## 相关笔记

- [[Swin Transformer 层次化窗口注意力]] — 相对位置偏置的具体实现与消融
- [[通道注意力]] — 注意力的另一条稀疏化路线
- [[跨特征通道注意力调制]] — 注意力权重的另一种用法
- [[多头注意力+proj_out]] — attention 输出的投影
- [[低分辨率文本图像的编码器选型]] — TATSR 用的是更轻的十字交叉注意力

### 待建笔记

以下概念本文涉及但库中尚无独立笔记：RoPE（旋转位置编码）、Shaw 等人的相对位置表示（Key/Value 双加）、2D 相对偏置的参数化细节。

## Sources

[1] https://arxiv.org/abs/2103.14030 — Swin Transformer（式 4 的 $B$、Table 4 位置编码消融、绝对编码损害密集预测）
[2] https://arxiv.org/abs/1803.02155 — Shaw et al. 2018, Self-Attention with Relative Position Representations（加到 Key 与 Value）
[3] https://arxiv.org/abs/1910.10683 — Raffel et al. 2019, T5（标量距离桶偏置、每 head 一张表、物化 $n\times n$ 的开销）
[4] https://arxiv.org/abs/2108.12409 — Press et al. 2021, ALiBi（线性距离惩罚、几何序列斜率、感受野谱）
[5] https://arxiv.org/abs/2102.11090 — Position Information in Transformers: An Overview（APE 展开为三项、MAM 分类）
[6] https://arxiv.org/abs/2010.11929 — Dosovitskiy et al. 2020, ViT（可学习绝对位置嵌入）
