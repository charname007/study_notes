---
created: 2026-11-30
updated: 2026-11-30
type: 概念
tags: [概念, 场景文本识别, 超分辨率, 架构设计, 低分辨率]
---

# SVTR 能不能当 encoder

## 一句话

**能用，但必须截在正确的位置——而且它有三个「反 encoder」的设计取向，用在 STISR 里要改。**

关键分界线：

$$\text{Stage 3 的 Combining 之前} = \text{可用的 encoder}$$
$$\text{Combining 之后} = \text{只能做识别器，不能做 encoder}$$

## 先看 SVTR 的形状变化

| 阶段 | 输出形状 | 说明 |
|---|---|---|
| 输入 | $H\times W\times 3$ | 例如 $32\times100$ |
| Patch Embedding | $H/4 \times W/4 \times D_0$ | 两个 $3\times3$ stride-2 卷积（渐进重叠） |
| Stage 1 + Merging | $H/8 \times W/4 \times D_1$ | 高度减半 |
| Stage 2 + Merging | $H/16 \times W/4 \times D_2$ | 高度再减半 |
| Stage 3 + **Combining** | $\mathbf{1}\times W/4\times D_3$ | **高度塌成 1** |

**宽度始终 $W/4$ 不变**，只有高度在降。[1]

### 分界线在 Combining

`Combining` 做的事：**高度池化到 1** → FC → 激活 → dropout。

> 原话：「最后一个 stage 的 merging 换成 combining，因为**高度已经很小（比如 2）时再做卷积没有意义**。」[1]

**这一步之后，空间维只剩一维序列，没法再做像素级重建。**[1]

### 四个规模的规格（Table 1）[1]

| 模型 | $[D_0,D_1,D_2]$ | $[L_1,L_2,L_3]$ | Heads | $D_3$ | 参数 (M) | FLOPs (G) |
|---|---|---|---|---|---|---|
| SVTR-T | [64,128,256] | [3,6,3] | [2,4,8] | 192 | **4.15** | **0.29** |
| SVTR-S | [96,192,256] | [3,6,6] | [3,6,8] | 192 | 8.45 | 0.63 |
| SVTR-B | [128,256,384] | [3,6,9] | [4,8,12] | 256 | 22.66 | 3.55 |
| SVTR-L | [192,256,512] | [3,9,9] | [6,8,16] | 384 | 38.81 | 6.07 |

**总深度 12~21 层 mixing block**，是真正的深层骨干。[1]

## 能当 encoder 的三种做法

### ① 截在 Stage 3 的 mixing blocks 之后、Combining 之前 ⭐ 最推荐

输出 $H/16 \times W/4 \times D_2$ 的**二维特征图**，可以直接：

- 喂给 SR 解码器做像素重建
- 喂给 OCR 解码器做识别

```python
# 概念示意：跳过 combining
feat_2d = svtr.stages[:3](x)        # [B, D2, H/16, W/4]
# 而不是
feat_seq = svtr.combining(feat_2d)  # [B, D3, 1, W/4]  ← 塌了
```

**代价**：你失去了 SVTR 的识别头，需要自己接解码器。

### ② 只用前两个 stage（保留更高分辨率）

输出 $H/8\times W/4\times D_1$。**高度只压到 1/8**，更适合低分辨率重建。

### ③ 用 SVTR-T，当轻量特征提取器

**4.15M 参数 / 0.29G FLOPs**。[1] 比 SVTR-L 小近 10 倍。

对 STISR 这种「编码器 + 多个 mini 解码器」的结构，**SVTR-T 的规模很合适**——不会让编码器吃掉全部参数预算。

## 但有三个「反 encoder」的设计取向 ⚠️

### 问题一：它按「字符组件」切 patch，不按像素

> Patch 叫 **character components**，「每块关联到文本字符的一部分」。[1]

**对识别是优点**（多粒度字符感知），**对重建是缺点**：[1]

- 识别只需知道「这块像 'a' 的左半」
- 重建需要知道**每个像素的精确灰度**

$H/4 \times W/4$ 的 patch 化一开始就丢了 4× 的空间细节。

### 问题二：高度压到 1/16，对 LR 重建太狠

STIRER 的做法正好相反：[2]

> 典型 STR（CRNN、SVTR）靠下采样压高度，但 **LR 图像素本就稀缺，再下采样等于把仅有的信息扔掉**。[2]

所以 STIRER **坚决不用下采样层**。[2]

**这个矛盾是根本性的**：
- **SVTR 的设计目标是「识别得快」** → 下采样省算力
- **STISR 的设计目标是「重建得准」** → 不能丢分辨率

### 问题三：SVTRv2 自己承认高度不够

> SVTRv2 把特征高度**从 $H/16$ 翻倍到 $H/8$**，因为 SVTR 的做法「对规则文本有效，但**难以保留不规则文本的独特特征**」。[3]

**SVTR 作者后续工作都在往回加分辨率**——这本身就是对「高度压太狠」的承认。[3]

## 库里的实际证据：它在 LR 上本来就不行

| 场景 | SVTR 表现 |
|---|---|
| **LR 输入（TextZoom）** | **50.8%**（CRNN 只有 27.3%）[4] |
| 微调后 | 61.7% |
| 正常分辨率 IC15-352 | 83.0%（STIRER）[2] |

> **LR 下 50.8% 意味着：LR 输入下 SVTR 的识别基线本就低。**[4]

不过要注意：**50.8% 是「SVTR 直接识别 LR 图」的成绩，不是「SVTR 当 encoder」的成绩。**[4] 当前者当 encoder 喂给强解码器，表现会不同。

## 对 STISR 的具体建议

### 如果你的目标是「编码器 + 解码器」结构

| 方案 | 评价 |
|---|---|
| **SVTR-T 截在 Stage 2**（$H/8\times W/4$） | ⭐ **最平衡**：保留分辨率 + 轻量（4.15M） |
| SVTR-T 截在 Stage 3（$H/16\times W/4$） | 可以，但 LR 下 $H/16$ 可能太低 |
| SVTR-L 全用 | ❌ 38.81M 参数，编码器吃掉太多预算 |
| SVTR 完整模型（含 Combining） | ❌ **不能做 encoder**，输出已塌成序列 |

### 关键权衡

$$\text{保留分辨率} \longleftrightarrow \text{感受野与语义}$$

- **截得早**（Stage 1/2）：分辨率高，但 mixing block 层数少、语义弱
- **截得晚**（Stage 3）：语义强，但 $H/16$ 对 LR 重建已经很勉强

**对 2× 超分，$H/8$ 通常够；对 4× 及以上，建议 $H/4$（截在 Stage 1 后）。**

### 一个替代思路

如果只是想要「卷积 + 注意力混合」的文本感知骨干，**不一定非用 SVTR**：

| 替代 | 理由 |
|---|---|
| **HRNet** | 多分辨率并行，全程保留高分辨率分支 |
| **STIRER 的 PSTST** | 专为 LR 设计，**完全不下采样** |
| **TATT 的浅 Conv 分支** | 9×9 单层，1× 压缩，适合已对齐文本行 |
| **纯 CNN + BLSTM** | TSRN 的 SRB 路线，简单可靠 |

## 三个常见误区

**① 以为「SVTR 是个 backbone，拿来就能用」。**
它**是一个完整识别器**，末端 Combining + 线性分类器是识别专用的（英文 37 类、中文 6625 类）。**必须截断**。[1]

**② 忽略 patch embedding 已经丢了 4× 分辨率。**
$H/4\times W/4$ 的 patch 化在第一步就压缩了空间。**这对识别无害，对重建有害。**

**③ 以为 SVTRv2 更好所以直接用 v2。**
SVTRv2 高度是 $H/8$（比 v1 的 $H/16$ 好），但它**是为 CTC/EDTR 识别优化的**，不是为重建。当 encoder 用时**同样需要截断**。[3]

## 相关笔记

- [[SVTR 场景文本识别]] — 原论文完整解读（形状、mixing block、Table 1）
- [[SVTR 的 PaddleOCR 实现]] — 代码里的 `AdaptiveAvgPool2D([1, out_char_num])` 就是 Combining
- [[低分辨率文本图像的编码器选型]] — 六种编码器的横向对比
- [[STIRER 统一框架的低分辨率场景文本恢复与识别]] — 「坚决不下采样」的反例
- [[TATT 文本注意力网络与空间形变鲁棒超分]] — 浅 Conv 分支的做法
- [[梯度检查点]] — SVTR-B/L 深度 15~21 层，激活显存可观

### 待建笔记

以下概念本文涉及但库中尚无独立笔记：character component 级别的 tokenization 与像素级重建的矛盾、SVTRv2 的 MSR（多尺寸缩放）细节。

## Sources

[1] https://arxiv.org/abs/2205.00159 — Du et al. 2022, SVTR（三阶段高度递减、character components、Combining 把高度池到 1、Table 1 四个变体规格）
[2] https://doi.org/10.1145/3581783.3612488 — Zhao et al. 2023, STIRER（ACM MM'23；「坚决不用下采样层」：LR 像素稀缺，再下采样等于扔掉信息）
[3] https://arxiv.org/abs/2411.15858 — SVTRv2（特征高度 $H/16\to H/8$，理由是原分辨率难以保留不规则文本特征）
[4] https://arxiv.org/html/2409.14483 — IMAGE 2024, Iterative Mutual Guidance（转引 TextZoom 上 SVTR 直接识别 50.8%、CRNN 27.3%）