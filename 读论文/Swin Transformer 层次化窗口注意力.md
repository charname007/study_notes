---
created: 2026-11-30
updated: 2026-11-30
source: E:\Zotero\storage\28F526XV\Liu 等 - 2021 - Swin Transformer Hierarchical Vision Transformer using Shifted Windows.pdf（arXiv:2103.14030）
type: 论文
tags: [论文, Transformer, Attention, 窗口注意力, 层次化]
---

# Swin Transformer 层次化窗口注意力

> Liu et al., ICCV 2021（最佳论文）。微软亚洲研究院。

## 一句话总结

用**不重叠的局部窗口**把注意力的 $O(N^2)$ 降到线性（对照 ViT 的全局注意力[5]），再用**窗口移位**在相邻层之间打通窗口边界。核心设计是 **W-MSA 与 SW-MSA 必须严格交替**，**所以每个 stage 的 block 数必须是偶数**。

## 先直接回答：层数必须是 2 的倍数吗

**是的，官方配置与实现都要求每个 stage 的 block 数为偶数。** 原因在代码里看得很清楚。

### 证据一：官方配置全是偶数

论文 3.3 节给出的四个变体：[1]

| 变体 | 通道 $C$ | **每个 stage 的 block 数** |
|---|---|---|
| Swin-T | 96 | **{2, 2, 6, 2}** |
| Swin-S | 96 | **{2, 2, 18, 2}** |
| Swin-B | 128 | **{2, 2, 18, 2}** |
| Swin-L | 192 | **{2, 2, 18, 2}** |

四个 stage 的 block 数**全部是偶数**，总共 12 / 24 / 24 / 24 个 block。[1]

### 证据二：代码用 `i % 2` 决定是否移位

官方 `BasicLayer` 里：[2][3]

```python
self.blocks = nn.ModuleList([
    SwinTransformerBlock(
        ...,
        shift_size = 0 if (i % 2 == 0) else window_size // 2,
        ...
    ) for i in range(depth)
])
```

**关键就在这一行**：第 $i$ 个 block 的 `shift_size` 由 `i % 2` 决定——

- **偶数索引** → `shift_size = 0`，是 **W-MSA**（常规窗口）
- **奇数索引** → `shift_size = window_size // 2`，是 **SW-MSA**（移位窗口）

### 所以「2 的倍数」是怎么来的

它**不是硬性 assert**，而是**交替模式的必然结果**：

$$\text{block}_0(\text{W}),\ \text{block}_1(\text{SW}),\ \text{block}_2(\text{W}),\ \text{block}_3(\text{SW}),\ \dots$$

- **如果 stage 的 block 数是奇数**，这个 stage 就会**以 SW-MSA 结尾**
- 下一个 stage 又从 W-MSA 开始 → **连续两个 SW-MSA**（stage 交界处的移位配置重复）
- 结果：那一处**没有新增跨窗口连接**，白白多算一次带 mask 的移位注意力（**更贵**）

**论文的表述**是「在**连续**的 Swin block 之间**交替**两种切分配置」。[1] 「连续」这个词就是配对的来源。

## 为什么必须交替：不交替会丢什么

### W-MSA 单独用的致命问题

如果所有层都用常规窗口划分，**窗口之间永远看不到彼此**。[1]

论文写得很直接：常规窗口划分让每个 window 内的自注意力**无法建模跨窗口关系，限制了建模能力**。[1]

举例（论文 Fig. 2 的设置，$M=4$，$8\times8$ 特征图切成 $2\times2$ 个 $4\times4$ 窗口）：[1]

- **W-MSA**：左上角窗口只看左上角，右下角窗口只看右下角
- **SW-MSA**：把窗口划分整体平移 $M/2$，左上角的元素会和原来的右下角元素**落进同一个窗口**

**交替一次，每个 token 的感受野就跨越了原本的窗口边界。**

### 论文原话

> 我们提出移位窗口划分方法，它在**连续的 Swin Transformer block 之间交替两种划分配置**。[1]

## 一个容易忽略的实现细节：效率

移位之后窗口数量会变多——从 $\frac{h}{M}\times\frac{w}{M}$ 变成 $(\frac{h}{M}+1)\times(\frac{w}{M}+1)$，而且**有些窗口会小于 $M\times M$**。[1]

论文讨论了两种解法：[1]

| 方案 | 做法 | 代价 |
|---|---|---|
| 朴素 padding | 把小窗口补到 $M\times M$ 再 mask | 窗口少时**计算量暴涨**（$2\times2 \to 3\times3$，**2.25 倍**） |
| **循环移位（采用）** | 向**左上**方向 cyclic shift，把小窗口拼成完整窗口 | 需要额外算 **attention mask** |

官方实现就是循环移位：[2]

```python
if self.shift_size > 0:
    shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
```

而 mask 的构造（`img_mask` + `h_slices`/`w_slices` 的 3×3 切片）**只在 `shift_size > 0` 时才做**，且注册为 buffer 只算一次。

**这也解释了为什么奇数深度"更贵"**：多出来那个 SW-MSA 要额外构造并使用 mask。

## 一个更隐蔽的坑：窗口比特征图还大

官方代码里有个短路：[2][3]

```python
if min(self.input_resolution) <= self.window_size:
    self.shift_size = 0
    self.window_size = min(self.input_resolution)
```

**当特征图尺寸 ≤ window_size 时，移位被强制关掉。**

后果很直接：**这一 stage 里所有 block 都退化成 W-MSA**，交替失效。这在最后几个 stage（分辨率降到 7×7 以下）很常见——比如 Swin-T 最后一个 stage 输入是 7×7，正好等于 $M=7$，所以**整个 stage 4 的 2 个 block 都是 W-MSA**。

所以「偶数深度」是**必要条件**，但**不保证**交替真的发生——还得看分辨率是否大于 window size。

## v2 的改进：不再是 8 了

Swin V2 专门处理了"窗口大小与分辨率不匹配"的问题，引入了 **log-spaced continuous relative position bias**（对数间隔连续相对位置偏置）来支持**训练/推理窗口大小不同**、以及**更大窗口**。[4]

代码结构上 `shift_size = 0 if (i % 2 == 0) else window_size // 2` **完全没变**，所以偶数约束依然成立。[3]

## 结构要点速记

### Stage 划分

四个 stage 逐级下采样 2 倍，通道翻倍，类似 CNN 的金字塔——这是它相对 ViT 的最大结构优势，能让它直接做检测/分割。[1]

### Block 内部

一个 Swin block = **LayerNorm → (S)W-MSA → 残差 → LayerNorm → 2 层 MLP（GELU）→ 残差**。[1]

注意和图 3(b) 的对应：论文画的是**两个连续的 block**（W-MSA 一个、SW-MSA 一个），因为它俩**必须成对才能表达完整的设计意图**。[1]

### 窗口注意力的复杂度

常规全局 MSA 对 $h\times w$ patch：

$$\Omega(\mathrm{MSA}) = 4hwC^2 + 2(hw)^2C$$

而窗口版（窗口大小 $M$）：

$$\Omega(\mathrm{W\text{-}MSA}) = 4hwC^2 + 2M^2hwC$$

**第二项从 patch 数的平方变成线性**（$M^2$ 是常数）。这就是 Swin 能上高分辨率的根本原因。[1]

### 相对位置偏置

窗口内注意力额外加一个可学习的相对位置偏置 $B\in\mathbb{R}^{(2M-1)\times(2M-1)}$。[1] 注意是**相对**而非绝对——所以它能通过双三次插值迁移到不同窗口大小。[1]

### drop path

`dpr = torch.linspace(0, drop_path_rate, sum(depths))`——**按 block 线性递增**，这正是 [[DropPath 随机深度]] 的线性衰减规则在 Swin 里的落地。[2]

## 结论与局限

**贡献**：把 Transformer 做成**层次化 + 线性复杂度**的通用视觉骨干，首次让纯 Transformer 在检测/分割上全面超越 CNN。

**局限 / 待注意**：

- **窗口内交互，窗口间靠移位间接传递**——理论上需要多层才能把信息传远，比全局注意力慢
- **移位带来额外 mask 计算**，实现比 ViT 复杂不少
- **分辨率低于窗口大小时交替失效**（见上），小目标/高 stage 上局部性过强
- **偶数深度约束**是工程上的硬限制，做结构搜索时得记住（比如 NAS 搜出奇数深度就会破坏设计）

## 相关笔记

- [[DropPath 随机深度]] — Swin 里 `drop_path_rate` 的线性递增策略来源
- [[各种Norm层的摆放]] — Swin 是 Pre-LN 结构
- [[Restormer 高效高分辨率图像修复 Transformer]] — 同为高效注意力，但用 depthwise conv 替代窗口
- [[Wave-ViT 小波可逆下采样的多尺度ViT]] — 另一条层次化 ViT 路线
- [[通道注意力]] — 与窗口注意力不同的「稀疏化」思路
- [[低分辨率文本图像的编码器选型]] — 编码器压缩比与注意力粒度的权衡

### 待建笔记

以下概念本文涉及但库中尚无独立笔记：相对位置偏置（relative position bias）的插值迁移、循环移位 + mask 的具体实现、Patch Merging 层。

## Sources

[1] file:///E:/Zotero/storage/28F526XV/Liu%20%E7%AD%89%20-%202021%20-%20Swin%20Transformer%20Hierarchical%20Vision%20Transformer%20using%20Shifted%20Windows.pdf — Liu et al. 2021, Swin Transformer（ICCV 2021）— 3.2/3.3 节、Fig. 2/3、复杂度公式
[2] https://github.com/microsoft/Swin-Transformer/blob/main/models/swin_transformer.py — 官方实现（`shift_size = 0 if (i % 2 == 0) else window_size // 2`）
[3] https://github.com/microsoft/Swin-Transformer/blob/main/models/swin_transformer_v2.py — Swin v2 实现（同样的交替逻辑）
[4] https://arxiv.org/abs/2111.09883 — Liu et al. 2021, Swin Transformer V2（log-spaced continuous relative position bias）
[5] https://arxiv.org/abs/2010.11929 — Dosovitskiy et al. 2020, ViT（全局注意力的 $O(N^2)$ 对照）