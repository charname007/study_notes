---
created: 2026-10-30
source: Restormer 论文第 3 页；Shi et al. ESPCN (CVPR 2016)，即论文引文 [1]
updated: 2026-11-30
type: 概念
tags:
  - 概念
  - 像素重排
  - 卷积
  - 图像修复
---

# 像素重排：PixelUnshuffle 与 PixelShuffle

## 是什么
两个**无可学习参数的纯张量重排**算子（reshape + transpose），互为逆运算：

| 操作 | 别名 | 形状变化 | 方向 |
|---|---|---|---|
| pixel-unshuffle | space-to-depth | `C×H×W → (C·r²)×(H/r)×(W/r)` | 分辨率↓，通道↑ |
| pixel-shuffle | depth-to-space | `(C·r²)×(H/r)×(W/r) → C×H×W` | 分辨率↑，通道↓ |

关键：没有插值、没有加权求和、没有信息损失，`pixel_shuffle(pixel_unshuffle(x)) == x` 严格成立。

## 为什么需要
Restormer 用它做编码器的降采样与解码器的上采样（论文第 3 页原话："For feature downsampling and upsampling, we apply pixel-unshuffle and pixel-shuffle operations [1], respectively."）。

相比 stride-2 卷积 / 池化 / 双线性插值的优势：
1. **零参数零信息损失** —— 池化丢一半像素，stride-2 卷积把 4 个像素压成固定加权和；unshuffle 一个都不丢，"怎么融合"交给紧随其后的卷积。
2. **严格可逆、几何对齐** —— 编解码重采样天然对称，不需要额外尺寸对齐逻辑。
3. **避开棋盘伪影** —— pixel-shuffle 源自 ESPCN 的亚像素卷积：先在小分辨率卷积出 r² 个通道再一次性铺开，比 ConvTranspose2d 的重叠相加干净。
4. **算力平移而非爆炸** —— 分辨率减半 token 数降到 1/4，通道翻倍 C² 涨 4 倍，两者抵消，每层算力近似恒定（配合 Restormer 的通道维 MDTA）。

## 怎么做 / 关键细节

r=2、单通道 4×4 的直观图：

```
输入 4×4：                 unshuffle 后：2×2 × 4 通道
a b c d                    ch0 (偶行偶列) = [a c ; i k]
e f g h                    ch1 (偶行奇列) = [b d ; j l]
i j k l                    ch2 (奇行偶列) = [e g ; m o]
m n o p                    ch3 (奇行奇列) = [f h ; n p]
```

### 纯原理版（手写，看清每一步）

```python
import torch

def pixel_unshuffle(x, r=2):
    """space-to-depth: (B,C,H,W) -> (B, C*r*r, H/r, W/r)"""
    B, C, H, W = x.shape
    assert H % r == 0 and W % r == 0, 'H、W 必须能被 r 整除'
    x = x.view(B, C, H // r, r, W // r, r)   # B,C,hr,r,wr,r
    x = x.permute(0, 1, 3, 5, 2, 4)          # B,C,r,r,hr,wr  把 r,r 提到前面
    return x.reshape(B, C * r * r, H // r, W // r)

def pixel_shuffle(x, r=2):
    """depth-to-space: (B, C*r*r, H, W) -> (B, C, H*r, W*r)"""
    B, Crr, H, W = x.shape
    C = Crr // (r * r)
    x = x.view(B, C, r, r, H, W)             # 逆向拆通道
    x = x.permute(0, 1, 4, 2, 5, 3)          # B,C,H,r,W,r
    return x.reshape(B, C, H * r, W * r)

x = torch.arange(4 * 4).float().view(1, 1, 4, 4)
y = pixel_unshuffle(x, 2)   # [1, 4, 2, 2]
z = pixel_shuffle(y, 2)     # [1, 1, 4, 4]
print(torch.equal(z, x))    # True
```

### Restormer 官方写法（卷积投影 + 重排绑定成模块）

```python
import torch.nn as nn

class Downsample(nn.Module):
    """H×W×C -> (H/2)×(W/2)×(2C)"""
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, padding=1, bias=False),
            nn.PixelUnshuffle(2),          # (n_feat//2)*4 == n_feat*2
        )
    def forward(self, x):
        return self.body(x)

class Upsample(nn.Module):
    """(H/2)×(W/2)×(2C) -> H×W×C"""
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),            # (n_feat*2)/4 == n_feat/2
        )
    def forward(self, x):
        return self.body(x)
```

读法：`n_feat // 2` 的卷积先把通道减半，unshuffle 的 ×4 再顶回 2 倍 —— 净效果就是论文图里的"通道翻倍"；上采样是它的镜像。裸重排本身不可学习，真正学"怎么融合"的是那个 3×3 卷积。

形状演示：
```python
x = torch.randn(1, 48, 128, 128)
Downsample(48)(x).shape    # [1, 96, 64, 64]
Upsample(96)(Downsample(48)(x)).shape   # [1, 48, 128, 128]
```


## 上采样要分几次做？（r 的分解）

这是 PixelShuffle 最容易被忽略的一个设计维度：**同样的 4 倍放大，可以 1 次 $r=4$，也可以 2 次 $r=2$。**

### 先明确一件事：通道数守恒

PixelShuffle 的约束是 $C_{out}=C_{in}\cdot r^2$。实际实现里通常「卷积先出 $r^2$ 个通道再重排」，所以**每次 shuffle 前的卷积必须把通道撑到 $r^2$ 倍**。这个 $r^2$ 是从哪里来的问题。

### 代价分析（实算）

设输入 $C$ 通道、$H	imes W$、3×3 卷积，固定输出 4 倍：

| 方案 | 参数量 | FLOPs | 峰值通道 |
|---|---|---|---|
| 1 次 $r=4$ | 589,824 | **604.0 M** | 1024 |
| 2 次 $r=2$ | **294,912** | 755.0 M | 256 |

（$C=64$、$32	imes32$ 输入）

**结论出人意料**：

- **单次 $r=4$ 参数多一倍，但 FLOPs 反而少 25%**
- 因为 $r=4$ 的卷积只在**低分辨率**上算一次；两次 $r=2$ 的第二次卷积在已经放大的分辨率上算

这个 25% 的倍数关系**与通道数无关**，我在 $C=16/32/64/128/256$ 上都验过，FLOPs 比恒为 1.25。

### 所以怎么选

| 你的约束 | 选法 | 理由 |
|---|---|---|
| **参数预算紧**（显存/模型大小） | 多次小 $r$ | 参数按 $\sum r_i^2$ 而非 $(\prod r_i)^2$ 累加 |
| **FLOPs/延迟紧**（推理速度） | **单次大 $r$** | 全部在低分辨率算 |
| 需要**多尺度输出** | 多次渐进 | 每个中间层天然是一档分辨率 |
| 放大倍数很大（8×/16×） | **必须多次** | 单次 $r=16$ 要 16384 通道，不现实 |

### 极端情况说明问题

16× 放大（$C=64$）：

| 方案 | 参数量 | FLOPs | 峰值通道 |
|---|---|---|---|
| 1 次 $r=16$ | 9,437,184 | **9.66 G** | **16384** |
| 2 次 $r=4$ | 1,179,648 | 10.27 G | 1024 |
| 4 次 $r=2$ | **589,824** | 12.83 G | 256 |

单次 $r=16$ 的峰值通道 **16384**——显存直接爆掉。这就是为什么 **8× 以上的超分几乎没有单次 shuffle 的**：不是精度问题，是**通道数爆炸**问题。[4]

LapSRN 就是标准的渐进路线：4× 放大用 **2 个 level**、8× 用 **3 个 level**，每个 level 只放大 2 倍，并同时输出该尺度的预测。[3]

### 你问的「4 倍」具体怎么答

**4 倍是分界线**：

- **1 次 $r=4$** 完全可行（ESPCN 原始论文就支持任意 $r$，EDSR 也是单次上采样）[1][5]，峰值通道 1024，FLOPs 最优
- **2 次 $r=2$** 参数减半，FLOPs 多 25%，峰值通道降到 256

**如果参数量不是瓶颈 → 选 1 次 $r=4$。** 大多数 SR 网络（EDSR、RCAN、SwinIR）就是这么做的：**整个 backbone 都在 LR 空间跑，最后一次性上采样**。这个设计叫 **post-upsampling**，是当前主流。[4]

### 但为什么还是有人用多次？

不是算力原因，是**这三个原因**：

**① 大 $r$ 的棋盘伪影更严重。** sub-pixel convolution 的棋盘伪影来自「$r^2$ 个子卷积核各自独立初始化，却作用于同一输入生成相邻像素」。[2] 论文给出的解法是把所有子核**初始化为相同权重**（$orall n: W'_n = W$）。[2] $r$ 越大，子核越多，初始化不一致的影响越大。

**② 中间层可以加监督。** 渐进式上采样让每个 level 都能接一个损失（LapSRN 的 deep supervision），训练信号更密。[3]

**③ 多尺度推理。** 一次前向能出多个分辨率的预测，方便按资源选档。[3]


### 更重要的变量：扩维卷积的「核大小」和「位置」

如果按你说的做法——**shuffle 前先 conv 扩维**——那么「次数」其实不是最大的杠杆。

同样 4× 放大、$C=64$、$32	imes32$ 输入：

| 方案 | 参数量 | FLOPs | 相对 A |
|---|---|---|---|
| A：1 次 $r=4$，3×3 | 589,824 | 604.0 M | 100% / 100% |
| B：1 次 $r=4$，**1×1** | 65,536 | 67.1 M | **11.1% / 11.1%** |
| C：2 次 $r=2$，都 3×3 | 294,912 | 755.0 M | 50.0% / 125.0% |
| D：2 次 $r=2$，3×3 → **1×1** | 163,840 | 218.1 M | 27.8% / 36.1% |
| E：2 次 $r=2$，都 **1×1** | 32,768 | 83.9 M | 5.6% / 13.9% |
| F：2 次 $r=2$，1×1 → **3×3** | 163,840 | 620.8 M | 27.8% / 102.8% |

**两个结论**：

**① 「次数」的影响是恒定的**：无论扩维卷积用 3×3 还是 1×1，从 1 次改成 2 次都是**参数 ÷2、FLOPs ×1.25**（A→C 和 B→E 的比值完全一样）。

**② 「核大小」的影响大一个数量级**：3×3 换 1×1，参数降到 **11.1%（省 9 倍）**。因为 $k^2$ 是直接因子。

> 所以先问：**你的扩维卷积必须用 3×3 吗？** 如果 1×1 够用，次数之争就不重要了——省下的比「1 次 vs 2 次」多得多。

**③ 位置也影响很大（对比 D 和 F）**：同样 2 次 $r=2$、同样一个 3×3 一个 1×1，把 3×3 放在低分辨率（D，218 M）还是高分辨率（F，621 M），**FLOPs 差 2.8 倍**。

**规则：3×3 放低分辨率，1×1 放高分辨率。**

### 实用选型

| 优先级 | 做法 |
|---|---|
| 先降 FLOPs | 扩维卷积换 **1×1**（省 9×），若还能接受再考虑位置 |
| 再控参数 | 拆成 2 次 $r=2$（参数 ÷2，FLOPs +25%） |
| 大倍数（≥8×） | **必须拆**，否则 $r^2$ 通道爆炸 |

**实践里最常见的折中**：扩维用 1×1（便宜的通道提升），**真正的特征融合放在 shuffle 之后的低通道空间做**。这样既省参数又省 FLOPs。

### 一句话记忆

> **次数主要由「参数预算 vs FLOPs 预算」+「$r^2$ 通道爆炸」决定，不是精度决定的。**
> 4× 及以下：单次 + post-upsampling 是默认解；8× 及以上：必须拆成多次。

## 常见误区 / 注意事项
1. **整除性**：Restormer 是 4 级编码器（最深 1/8），输入 H/W 必须是 **8 的倍数**；官方实现先 reflection pad、推理后裁回，否则 `view` 直接报错。
2. **"可逆"只是几何层面的**：单次重排无损，但中间一旦接了卷积，信息就被改写，不要误认为整个模块可逆。
3. 别当成"降采样就等于丢信息"：它只是把空间信息搬进通道，通道容量不够时后续卷积会挤掉。
4. **别默认「多次上采样更精细」**：反了。多次小 $r$ 是为了**省参数**（代价是 FLOPs 涨 25%），单次大 $r$ 才是 **FLOPs 最优**。选哪个看你的预算是参数还是算力。[4]
5. **$r$ 不是超参，是被 $r^2$ 通道爆炸卡死的**：$r=16$ 需要 16384 通道，实际不可行。8× 以上必须拆。[4]

## 相关笔记
- [[Restormer 高效高分辨率图像修复 Transformer]] — 第 3 页的用法上下文
- [[Restormer 的 MDTA 与 GDFN 实现]] — 同属架构代码
- [[PointWise和DepthWise]] — 1×1 与 depthwise 的分工
- [[TextZoom 与 TSRN 真实场景文本图像超分]] — STISR 里 pixel shuffle 的实际用法
- [[低分辨率文本图像的编码器选型]] — 编码器侧的压缩比如何决定上采样策略

#概念 #像素重排 #卷积 #图像修复

## Sources

[1] https://arxiv.org/abs/1609.05158 — ESPCN 2016 — sub-pixel convolution 原始论文（支持任意 $r$）
[2] https://arxiv.org/abs/1707.02937 — Checkerboard artifact free sub-pixel convolution 2017（子核统一初始化）
[3] https://arxiv.org/abs/1704.03915 — LapSRN 2017 — 渐进式上采样 + deep supervision
[4] https://arxiv.org/abs/2209.13131 — Hitchhiker's Guide to Super-Resolution 综述（pre/post/progressive upsampling 分类与代价）
[5] https://arxiv.org/abs/1707.02921 — EDSR 2017 — 单次上采样 + residual scaling
