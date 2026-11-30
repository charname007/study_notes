---
created: 2026-11-30
updated: 2026-11-30
type: 概念
tags: [概念, Attention, Transformer, 图像复原, 窗口注意力]
---

# 窗口注意力做 cross-attention

## 一句话回答

**能，而且有成熟的现成做法——最典型的是 HAT 的 OCAB（Overlapping Cross-Attention Block）。**

核心思路很简单：**窗口自注意力是「同一窗口内 Q/K/V 自比」，窗口 CA 就是「Q 取小窗口、K/V 取更大的邻域窗口」。** 位置编码照旧加在 logits 上。

## 为什么要把窗口注意力做成 CA

### Swin 的窗口自注意力的根本限制

$$B_{ij}\ \text{只在窗口内定义} \Rightarrow \text{窗口之间永远看不到彼此}$$

Swin 用**移位窗口**（W-MSA / SW-MSA 交替）来间接打通[3]，但这有两个代价：

1. **需要偶数深度**（见 [[Swin Transformer 层次化窗口注意力]]）
2. **只是间接**：信息要传几层才能跨过一个窗口边界

**HAT 的出发点**正是这个：它指出窗口自注意力**限制了有效像素范围**，很多输入像素根本没被激活。[1][2]

## HAT 的做法：OCAB

### 结构

一个 OCAB = **重叠交叉注意力（OCA）层 + MLP**，整体结构类似标准 Swin block。[1]

**关键创新：Q 和 K/V 用不同大小的窗口切分。**

| 角色 | 窗口划分 | 大小 |
|---|---|---|
| **$X_Q$** | **不重叠**，标准窗口 | $M\times M$ |
| **$X_K, X_V$** | **重叠窗口**（用 `nn.Unfold`） | $M_o\times M_o$ |

$$M_o=(1+\gamma)\times M$$

$\gamma$ 控制重叠量。[1]

### 理解这个操作（原文的类比很好）

> **标准窗口划分** = 卷积核大小和步长**都等于 $M$** 的滑窗。
> **重叠窗口划分** = 卷积核大小 $M_o$、**步长仍等于 $M$** 的滑窗。[1]

所以**查询窗口的数目不变**（步长没变），但每个查询窗口现在能"看到"**周围一圈**。

用 `nn.Unfold` 时对边界做 $\frac{\gamma M}{2}$ 的零填充。[1]

### 一句话对比

> **WSA 的 Q/K/V 来自同一窗口特征；OCA 的 K/V 来自更大的邻域，让 query 能利用更多信息。**[1]

### 位置编码怎么办

**相对位置偏置的形状要改**：$B\in\mathbb{R}^{M\times M_o}$（不再是 $M\times M$）。[1]

因为 Q 和 K 的坐标范围不同了，偏置表要按"Q 的 $M$ 个位置 × K 的 $M_o$ 个位置"来建。

代码里 HAT 用单独的 `calculate_rpi_oca` 算这个索引表。

## 代价：算一下

注意力计算量 $\propto$ (Q token 数) × (KV token 数)，即 $M^2\times M_o^2$：

| $M$（Q 窗口） | $M_o$（KV 窗口） | $\gamma$ | attn 计算量 | 相对基准 |
|---|---|---|---|---|
| 16 | 16 | 0.00 | 65,536 | 1.00× |
| 16 | 20 | 0.25 | 102,400 | 1.56× |
| **16** | **24** | **0.50** | 147,456 | **2.25×** |
| 16 | 32 | 1.00 | 262,144 | 4.00× |
| 16 | 48 | 2.00 | 589,824 | 9.00× |

**$\gamma=0.5$ 时注意力计算量是纯窗口自注意力的 2.25 倍。**

但**绝对量仍然远小于全局注意力**（$64\times64$ 特征图）：

| 方案 | 总计算量 | 相对全局注意力 |
|---|---|---|
| $M{=}8, M_o{=}12$ | 589,824 | **3.5%** |
| $M{=}16, M_o{=}16$ | 1,048,576 | 6.3% |
| $M{=}16, M_o{=}24$ | 2,359,296 | **14.1%** |

> 换句话说：**花全局注意力 14% 的代价，换来跨窗口的连接能力。**

## HAT 的实测数字（很值得记）

### 窗口大小本身的收益

**不加任何新模块**，只把 SwinIR 的窗口从 8 改成 16：[1][2]

| 窗口 | 参数 | Multi-Adds | Urban100 |
|---|---|---|---|
| $8\times8$ | 11.9M | 53.6G | 27.45 dB |
| $16\times16$ | 12.1M | 63.8G | **27.81 dB** |

**参数量只涨 1.7%，计算量涨 19%，PSNR 涨 0.36 dB** —— 论文称这是"**cost-effective**"的设计。[1]

### OCAB 的收益与代价

| 配置 | 参数 | Multi-Adds | Urban100 |
|---|---|---|---|
| Baseline（窗口16） | 12.1M | 63.8G | 27.81 dB |
| **+ OCAB** | 13.7M | 74.7G | **27.91 dB** |
| + CAB（通道注意力） | 19.2M | 92.8G | 27.91 dB |
| **两者都有** | 20.8M | 103.7G | **27.97 dB** |

**OCAB 用 +13% 参数、+17% 计算量换来 +0.10 dB。**[1]

### ⚠️ 重叠比例不能乱设（这是最有价值的一条）

| $\gamma$ | 0（=纯自注意力） | 0.25 | **0.5** | 0.75 |
|---|---|---|---|---|
| PSNR | 27.85 | **27.81** | **27.91** | 27.86 |

**注意 $\gamma=0.25$ 反而比 $\gamma=0$ 更差！**

论文的原话：**不合适的重叠大小不能带来邻窗交互的收益**。[1]

> **这是实践中最容易踩的坑**：以为"加一点重叠总比不加好"，实际上 $\gamma$ 太小会让偏置表错位、重叠区域的信息冗余但不互补。

## 三种"窗口 + CA"的路线

| 路线 | Q | K/V | 代表 |
|---|---|---|---|
| **窗口自注意力** | 窗口 $M$ | 同窗口 $M$ | Swin |
| **重叠窗口 CA** | 窗口 $M$ | 邻域重叠 $M_o>M$ | **HAT OCAB** |
| **跨分辨率 CA** | 窗口 $M$ | 另一尺度/模态的特征 | 多模态/STISR 常见 |

**第三种对你的方向可能更有用**：如果你要把「语义线索」注入「图像特征」，可以让 Q 是图像窗口、K/V 是另一个模态的对应区域——**窗口化只是控制计算量的手段，Q 和 K/V 本来就可以来自不同来源**。

## 实现要点

```python
# 1. Q 用标准不重叠划分
q_windows = window_partition(x_q, M)          # (nW, M, M, C)

# 2. K/V 用 unfold 取重叠窗口（kernel=M_o, stride=M）
kv = F.unfold(x_kv.permute(0,3,1,2), kernel_size=M_o, stride=M,
              padding=gamma*M//2)
kv = kv.transpose(1, 2)                        # (B, nW, M_o², C)

# 3. 位置偏置表形状是 M × M_o，不是 M × M
rpi_oca = calculate_rpi_oca(M, M_o)            # 单独的索引表
bias = rpi_bias_table[rpi_oca].view(M*M, M_o*M_o, -1)

# 4. 注意力：Q 的每个 token 对 K/V 的全部 token
attn = softmax(q @ k.transpose(-2,-1) / sqrt(d) + bias_permuted)
```

**四个易错点**：

| 坑 | 说明 |
|---|---|
| **偏置表形状** | 必须是 $M\times M_o$，用 $M\times M$ 的表会广播出错 |
| **padding 对齐** | 零填充 $\frac{\gamma M}{2}$，保证窗口数不变 |
| **$\gamma$ 别取太小** | 0.25 反而掉点，0.5 才是最优 |
| **FlashAttention 兼容性** | 重叠窗口 + 自定义偏置，FA 不一定支持，需实测[5] |

## 一个替代思路

如果你的目标只是"跨窗口连接"，**通道注意力（CAB）比 OCAB 更便宜地拿到全局信息**——HAT 自己就两个都用了。

但它俩解决的问题不同：
- **OCAB**：跨窗口的**空间**连接（局部但更宽）
- **CAB**：全局**统计**（无空间选择）

HAT 的消融显示**两者收益都是 +0.10 dB**，但 CAB 参数代价更大（19.2M vs 13.7M）。[1]

## 相关笔记

- [[Swin Transformer 层次化窗口注意力]] — 窗口注意力的基础与移位机制
- [[attention+PE（注意力上+位置编码）]] — 相对位置偏置的完整推导（CA 版要改形状）
- [[Transformer Decoder 中 self-attention 与 cross-attention 的顺序]] — CA 的通用结构
- [[特征融合方法谱系]] — CA 在融合方法中的位置
- [[跨特征通道注意力调制]] — 比 CA 更轻的替代方案
- [[Transformer 为什么占显存]] — 窗口化如何控制 $O(N^2)$

### 待建笔记

以下概念本文涉及但库中尚无独立笔记：HAT 的 CAB（通道注意力块）、LAM（局部归因图）分析方法、nn.Unfold 的窗口化用法。

## Sources

[1] https://arxiv.org/abs/2309.05239 — Chen et al. HAT: Hybrid Attention Transformer for Image Restoration（OCAB 定义、$M_o=(1+\gamma)M$、窗口 8→16 与 $\gamma$ 消融、参数量/计算量）
[2] https://openaccess.thecvf.com/content/CVPR2023/papers/Chen_Activating_More_Pixels_in_Image_Super-Resolution_Transformer_CVPR_2023_paper.pdf — HAT CVPR 2023 原文（Table 1/2、$\gamma$ 消融 Table V）
[3] https://arxiv.org/abs/2103.14030 — Swin Transformer（窗口自注意力与相对位置偏置的基础）
[4] https://arxiv.org/abs/2108.12409 — ALiBi（另一种加性位置偏置形式，可与窗口 CA 结合）
[5] https://arxiv.org/abs/2205.14135 — FlashAttention（自定义窗口划分与偏置的兼容性需实测）