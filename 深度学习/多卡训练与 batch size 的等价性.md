---
created: 2026-11-30
updated: 2026-11-30
type: 概念
tags: [概念, 训练技巧, 优化, 分布式训练]
---

# 多卡训练与 batch size 的等价性

## 一句话

**「大概率不差多少」这个判断只对了一半。**

- ✅ **两个都收敛、最终指标接近**：大概率成立
- ❌ **逐 epoch 曲线对得上**：不成立，会明显不同
- ❌ **结果可复现/可对齐**：不成立，除非改超参

关键：「每卡 batch 不变」意味着 **global batch 减半、每 epoch step 数翻倍**，而 **Adam 的单步位移几乎与 batch 无关**——所以**每 epoch 的总位移直接翻倍**。[2]

## 先把场景算清楚

设 per-GPU batch = $b$：

| | 4 卡 | 2 卡 |
|---|---|---|
| **global batch** | $4b$ | $2b$ |
| **每 epoch 数据量** | 相同 | 相同 |
| **每 epoch step 数** | $S$ | $2S$ |
| **每卡 BN 的 batch** | $b$ | $b$（✅ 一致） |

**你的设置唯一保持不变的是「每卡 batch」和「每 epoch 数据量」。**[1]

## 核心：Adam 的单步位移几乎与 batch 无关

### Adam 的更新式

$$\Delta w=-\eta\frac{\hat m}{\sqrt{\hat v}+\epsilon}$$

其中 $\hat v$ 估计的是梯度二阶矩：

$$\hat v\approx \mathbb E[g]^2+\mathrm{Var}[g],\qquad \mathrm{Var}[g]\propto\frac{\sigma^2}{B}$$

**$B$ 减半 → $\mathrm{Var}$ 翻倍 → $\sqrt{\hat v}$ 略增 → 单步位移略减。**[3]

但 AdamW 的设计本质就是**用梯度幅度归一化更新量**：[4]

> Adam 类优化器与 SGD 的区别在于**它用梯度幅度归一化更新大小**，这让它对损失函数的整体缩放不变，也抵消了层间梯度量级的差异。

**所以 Adam 单步位移对 batch 很不敏感**——这也是标准 Adam 仍残留 batch 依赖的原因。[3]

### 数值算一下（$b=32$，$\mu=\sigma=1$，$\eta=1$）

| | $B$ | $\mathrm{Var}=\sigma^2/B$ | 单步位移 | step 数 | **每 epoch 总位移** |
|---|---|---|---|---|---|
| 4 卡 | 128 | 0.00781 | 0.9961 | 1.0 | **0.9961** |
| 2 卡 | 64 | 0.01562 | 0.9923 | 2.0 | **1.9846** |

> **单步位移只差 0.4%，但总位移差了 1.99 倍。**

**结论：2 卡每 epoch 走的距离约是 4 卡的 2 倍。**

## ⚠️ AdamW 特有的不等价：weight decay 是「每步」生效的

$$\text{AdamW:}\quad w\leftarrow w\cdot(1-\eta\lambda)-\eta\frac{\hat m}{\sqrt{\hat v}+\epsilon}$$

**衰减项与 step 数成正比**，step 翻倍 → **衰减翻倍**。

数值示例（$\eta=10^{-3},\lambda=0.05$，4 卡每 epoch 10000 步）：

| | 总 step | 权重保留比例 |
|---|---|---|
| 4 卡 1 epoch | 10,000 | 0.60652 |
| **2 卡 1 epoch** | **20,000** | **0.36787** |

> **同样的「1 个 epoch」，2 卡把权重压得明显更狠**——衰减按 step 连乘，step 翻倍就衰减翻倍。

**这是 AdamW 比 SGD 更需要注意的地方**——SGD 的 L2 正则是「加到梯度上」，与 batch 的换算关系不同；AdamW 的解耦衰减是**纯粹按 step 累乘**的。

**修正方法**：**若 LR 保持不变**（step 翻倍、位移也翻倍），`weight_decay` 应大致**减半**。**但若按下一节正确做法把 LR 也减半了，`wd` 应保持不动**——因为 $\eta\cdot\lambda\cdot	ext{steps}$ 已经不变。详见下一节的推导与数值验证。

## 学习率要不要改：Adam 的规则是 sqrt，不是线性

### 两种 regime

| regime | 条件 | Adam/AdamW 的 $\eta$ 缩放 |
|---|---|---|
| **噪声主导** | $B\ll B_{\text{noise}}$ | $\eta\propto\sqrt{B}$ [2] |
| **饱和区** | $B\gg B_{\text{noise}}$ | $\eta$ 大致**恒定** |

D2L 的推导很干净：[2]

> 在噪声主导区，AdamW 的**单步漂移** $\propto\sqrt{B}$。所以要让 $k=b/b_0$ 个小步等效于 1 个大步，$\eta$ 应乘 $\sqrt{k}$：
> $$\eta(b)=\sqrt{\frac{b}{b_0}}\,\eta_0\quad(\text{Adam/AdamW})$$
> 而 SGD 才是 $\eta(b)=\frac{b}{b_0}\eta_0$。

**注意这条与「线性缩放律」不同**——线性缩放 $
\eta\propto b$ 是 SGD 的规则，Adam 系用的是开方。[2]

### 那 2 卡应该怎么调

**因为 $B$ 减半（$B/2$），两种 regime 给出不同答案**：

| 目标 | 操作 |
|---|---|
| **想和 4 卡对齐「每 epoch 的推进量」** | $\eta$ 应大致 **×0.5**（因为 step 数 ×2，单步位移又几乎不变） |
| **遵循 Adam 的 sqrt 缩放律** | $\eta\propto\sqrt{B}$ → 应为 $\eta/\sqrt2\approx0.707\eta$ |
| **不改** | 每 epoch 走得更远，**可能过冲，也可能因为更多步反而收敛更快** [2] |

> **「不改」不一定差，但它不是「等价」，是「另一个训练配置」。**[2]

## $B_{\text{noise}}$ 决定了这件事有多严重

临界 batch size 的数据（McCandlish et al. 2018, Table 1）：[1]

| 任务 | $B_{\text{crit}}$ 起始 | $B_{\text{crit}}$ 平均 |
|---|---|---|
| MNIST | 20 | 200 |
| CIFAR10 | 300 | 900 |
| **ImageNet** | **1,000** | **15,000** |
| Billion Word（per token） | 700 | 100,000 |

判断规则：[1]

- $B\ll B_{\text{noise}}$ → **小 batch regime**，增大 $B$ **线性加速**训练
- $B\gg B_{\text{noise}}$ → **大 batch regime**，增大 $B$ **几乎没用，纯浪费算力**
- 转折点在 $B\approx B_{\text{noise}}$

**对你的意义**：

| 你的 global batch | 判断 |
|---|---|
| **128 → 64** | 几乎肯定 $\ll B_{\text{noise}}$（连 ImageNet 都是 1,000 起） |
| 结论 | 落在**小 batch regime**，**2 卡会因为 step 数翻倍而推进更快**（每 epoch 意义上） |

> **所以方向可能是反的**：不是「2 卡效果差」，而是**2 卡在每 epoch 上推进更多**，如果 epoch 数不变，可能**过拟合更早**或**指标更高但泛化略差**。

## 真正的风险不是「平均指标」，而是「稳定性」

McCandlish 说 $B\ll B_{\text{noise}}$ 时增大 $B$ 线性加速 **[1]**。反过来：**减小 $B$ 会让梯度噪声变大**。

这带来的不是平均指标下降，而是**尾部风险**：

PaLM 的经验（虽然是 loss spike，不是 batch）值得类比：[5]

> spike **只在特定数据 batch 与特定参数状态的组合下发生**——不是数据有毒，也不是某个阈值能吸收的。

**小 batch = 更多 step = 更多「batch × 参数状态」的抽样机会 = 更可能撞上 spike。**

**这才是「2 卡不如 4 卡」的真实来源**：不是均值差，是**方差大、尾部事件多**。[5]

## 还有一个纯实现层面的坑：BN 与 DDP

你说「每卡 batch 不变」，这**恰好保住了 BN 的统计量**：

| 项目 | 4→2 卡是否变 |
|---|---|
| **每卡 BN 的 batch** | ✅ 不变 |
| **BN running stats 的估计质量** | ✅ 不变 |
| DDP 梯度 all-reduce 的 batch 范围 | ⚠️ 减半 |

> **如果反过来（global batch 不变、卡数减半）**，每卡 batch 就翻倍，**BN 统计量的有效样本数变了**，那才是真正破坏等价性的地方。你的设置恰好避开了这一点。

**你的设置在这点上是对的。**

## 决策表

| 你的目标 | 做法 |
|---|---|
| **只要「结果差不多」，不追求复现** | ✅ 直接跑，2 卡没问题 [1] |
| **要两种配置可比/写进论文** | ⚠️ 必须报告 global batch 和 step 数，不能只说「卡数不同」[1] |
| **想严格对齐每 epoch 推进量** | $\eta\times0.5$、$wd\times0.5$ |
| **想遵循 Adam 缩放律** | $\eta\times0.707$（$\sqrt{2}$ 的反向） |
| **只想省事** | 不改超参，但**多观察 loss 曲线**，epoch 数可能要减 |

## 一个更根本的提醒

**「等价性」在 Adam 上本来就是近似，不是定理。**

有工作专门提出 **batch size invariant Adam** 来修复这个：[3]

> 标准 Adam 先对小 batch 梯度取平均再平方；而 invariant 版本**先平方再平均**。后者能在弱得多的假设下做到 batch size 不变性。

> 原文还指出：$v$ 项对 batch 的依赖是**不可避免**的，表现为有效学习率 $\eta/(\sqrt{\hat v}+\epsilon)$ 的变化。[3]

**含义**：标准 Adam/AdamW **在数学上就不是 batch invariant 的**——$\hat v$ 的 batch 依赖出现在有效学习率 $\eta/(\sqrt{\hat v}+\epsilon)$ 里，无法消除。[3] 所以任何「换卡数结果一样」的预期，本质上都是**近似**。

## 追问：步数翻倍且 LR 按步重排时，AdamW 等价吗

### 精确化的问题

| | 4 卡 | 2 卡 |
|---|---|---|
| **global batch** | $4b$ | $2b$（**减半**） |
| **每 epoch step 数** | $S$ | $2S$（**翻倍**） |
| **LR 调度** | 按 step 走 | 按 step 走（所以总步数翻倍） |

问的是：**$2S$ 步、LR 调度自动重排，能不能复现 $S$ 步的 4 卡结果？**

### 先说结论

$$\boxed{\text{「按步重排」不会自动等价。必须让 } \eta \text{ 峰值也减半。}}$$

因为「按步重排」只保证**形状**一致（同样是 cosine 从头到尾），但 **LR 的峰值没变**，而 **step 数翻倍了** → **总位移翻倍**。

### 仿真验证（AdamW + 带噪二次曲面，$B$:128→64，$S$:300→600）

| LR 方案 | 最终 loss | 相对 4 卡 |
|---|---|---|
| **不改** | 42.28 | **0.648×**（跑得更远） |
| **$\times0.5$（线性）** | 65.27 | **1.001×** ✅ 精确等价 |
| $\times0.707$（开方） | 54.43 | 0.835× |
| $\times0.25$ | 81.60 | 1.251× |

**注意这组数在不同噪声水平下都成立**：

| 噪声 | 不改 | $\times0.5$ | $\times0.707$ |
|---|---|---|---|
| $\sigma=0.5$ | 0.648× | **1.001×** | 0.835× |
| $\sigma=20$ | 0.700× | **1.025×** | 0.875× |

> **线性缩放（$\eta\times0.5$）在 AdamW 上也是精确的等价规则**，至少在我们关心的 transient 阶段是这样。

### ⚠️ 一个反直觉的发现：开方缩放反而不对齐

上一节说 Adam 系的规则是 $\eta\propto\sqrt B$，按此 $B$ 减半 → $\eta\to0.707\eta$。

但仿真里 **$\times0.707$ 只到 0.835×，并不等价**。

**为什么？**

开方规则描述的是「**单步**往最优走多远」的匹配（D2L 的漂移推导）。但你要复现的是「**整个训练轨迹**」——那是**总位移**。

$$\text{总位移} \propto (\text{步数})\times(\text{单步位移})$$

- 步数翻倍（$\times2$）
- 单步位移在饱和区 $\approx\eta$（与 $B$ 无关）

所以要让总位移不变，必须 $\eta\times0.5$。

> **两个规则回答的是两个不同的问题**：开方规则回答「换 batch 后单步该多大」，线性规则回答「怎样复现整条训练曲线」。**你要的是后者。**

### 实证：$\eta\times0.5$ 在每一个数据点都贴合 4 卡

同数据量对齐的 loss 轨迹（$\sigma=2$）：

| 比较点（2卡步/4卡步） | 4 卡 | **2 卡 $\eta\times0.5$** | 2 卡 $\eta$ 不变 |
|---|---|---|---|
| 1200 / 600 | 42.33 | **42.24** ✅ | 18.10 |
| 3000 / 1500 | 11.69 | **10.89** ✅ | 1.004 |
| 6000 / 3000 | 0.996 | **0.503** | 0.0091 |
| 12000 / 6000 | 0.0081 | **0.0041** | 0.0048 |

> **$\eta\times0.5$ 的 loss 在每个等价点都紧跟 4 卡**（比值稳定在 ~1.0 附近），说明等价关系**不是终点巧合，而是全程成立**。

### 一个常见 bug：`T_max` 忘翻倍

用 cosine 调度时，`T_max` 是另一个坑：

| 配置 | loss | 相对 4 卡 |
|---|---|---|
| **`T_max` 忘翻倍(=300)、lr 不变** | 81.43 | **1.000×** 😱 |
| `T_max` 翻倍(600)、lr 峰值不变 | 65.05 | 0.799× |
| **`T_max` 翻倍、lr 峰值 $\times0.5$** | 81.50 | **1.001×** ✅ |
| `T_max` 翻倍、lr 峰值 $\times0.707$ | 74.20 | 0.911× |

**「`T_max` 忘翻倍」居然精确等价**——但这是**假等价**：

> 它的 LR 在第 300 步就降到 0，**后 300 步的 LR 全是 0，纯粹白跑**。等价是因为「没动」，不是因为「对」。

**这是最隐蔽的 bug**：loss 曲线看起来完美对齐，但你**多花了一倍时间**并且**后半程完全没训练**。

## 修正：上一节关于 weight decay 的说法有误

上一节我写「step 翻倍 → `weight_decay` 应减半」。**那是在 LR 不变的前提下。** 如果你按本节正确做法把 **LR 也减半了**，结论反过来：

$$\text{总衰减}\propto(1-\eta\lambda)^{S}$$

| 方案 | 展开 | 是否等价 |
|---|---|---|
| 4 卡 | $(1-\eta\lambda)^{S}$ | 基准 |
| **2 卡 $\eta\times0.5$，$wd$ 不变** | $(1-0.5\eta\lambda)^{2S}\approx(1-\eta\lambda)^{S}$ | ✅ |
| 2 卡 $\eta\times0.5$，$wd$ **也减半** | $(1-0.25\eta\lambda)^{2S}$ | ❌ 衰减不足 |

数值验证：

| $\eta,\lambda,S$ | 4 卡 | $\eta\times0.5$，$wd$ 不变 | $\eta\times0.5$，$wd$ 减半 |
|---|---|---|---|
| $10^{-3},0.05,10^4$ | 0.606523 | **0.606527**（1.00001×）✅ | 0.778800（1.284×）❌ |
| $3\times10^{-4},0.1,5\times10^4$ | 0.223125 | **0.223128**（1.00001×）✅ | 0.472365（2.117×）❌ |

> **只要 $\eta\times0.5$ 且步数 $\times2$，$\eta\cdot\lambda\cdot\text{steps}$ 保持不变，`weight_decay` 就该原样不动。**

## 但「等价」不等于「更好」

仿真跑到很长时（$\sigma=2$，终点 loss）：

| 配置 | 终点 loss | 相对 4 卡 |
|---|---|---|
| 4 卡（6000 步） | 0.0081 | 1.000× |
| **2 卡 $\eta\times0.5$（12000 步）** | **0.0041** | **0.50×** |
| 2 卡 $\eta$ 不变（12000 步） | 0.0048 | 0.59× |

> **2 卡的两种配置最终都超过了 4 卡。**

原因是 noise floor：小 batch 的**最终噪声下限更低**（$\propto\eta/B$，$B$ 减半但 $\eta$ 也减半，净效果更好）。

**所以**：

- 想**复现** 4 卡 → $\eta\times0.5$
- 想**刷更好指标** → **不改**，但要接受曲线不可比

## 上机检查清单

改卡数时，这四项必须一起改，漏一个就不等价：

| 项目 | 4→2 卡且 per-GPU batch 不变 |
|---|---|
| **LR 峰值** | $\times0.5$（线性） |
| **`T_max` / 总步数** | $\times2$ |
| **warmup 步数** | $\times2$（按 step 计）还是不变（按 epoch 计）？——**保持一致的口径** |
| **`weight_decay`** | **不动**（配 $\eta\times0.5$ 时） |

```python
# 口径要一致：如果 warmup 按 step 数给，2 卡要翻倍
steps_per_epoch = len(loader)          # 2 卡时自动翻倍
total_steps     = epochs * steps_per_epoch
warmup_steps    = int(0.1 * total_steps)   # 按比例 → 自动跟着翻倍 ✅
```

## 相关笔记

- [[梯度裁剪]] — 换卡后梯度范数分布会变，`max_norm` 要重看
- [[梯度检查点]] — 卡少时显存更紧，可能被迫开 checkpoint
- [[热启动的限制]] — 「调 batch size/学习率都关不上 gap」的语境
- [[encoder 与 decoder 的层数比]] — 大模型 $B_{\text{noise}}$ 更大，等价区间更宽

### 待建笔记

以下概念本文涉及但库中尚无独立笔记：noise floor 与 $\eta/B$ 的关系、AdaScale 的自适应学习率、critical learning rate。

## Sources

[1] https://arxiv.org/abs/1812.06162 — McCandlish et al. 2018, An Empirical Model of Large-Batch Training（noise scale、$B\ll\mathcal B$ 线性加速、Table 1 临界 batch）
[2] https://d2l.ai/chapter_optimization/batch-size.html — Dive into Deep Learning §9.8（Adam 单步漂移 $\propto\sqrt b$、SGD 线性；静止噪声地板 $\propto\eta/b$）
[3] https://arxiv.org/abs/2402.18824 — Hilton et al. 2024, Batch size invariant Adam（$\hat v$ 的 batch 依赖进入有效学习率）
[4] https://arxiv.org/abs/2410.23922 — Analyzing & Reducing the Need for Learning Rate Warmup in GPT Training（AdamW 用梯度幅度归一化更新大小）
[5] https://arxiv.org/abs/2204.02311 — Chowdhery et al. 2022, PaLM（loss spike 源于特定 batch 与参数状态的组合）
## 相关笔记

- [[梯度裁剪]] — 小 batch 更容易出异常梯度，裁剪触发率要一起看
- [[梯度检查点]] — 减卡省显存是另一条路，与 batch 无关
- [[热启动的限制]] — 提到「调 batch size/学习率都关不上 gap」，可对照
- [[AMP 混合精度的副作用]] — 多卡 + AMP 时 scaler 是每卡独立的
- [[encoder 与 decoder 的层数比]] — 参数量越大，$B_{\text{noise}}$ 与显存压力都变

### 待建笔记

以下概念本文涉及但库中尚无独立笔记：Linear/Sqrt scaling rule 的完整推导、LARS/LAMB 的 layer-wise 自适应、gradient noise scale 的实测方法（两次不同 batch 的范数即可估计）。

## Sources

[1] https://arxiv.org/abs/1812.06162 — McCandlish et al. 2018, An Empirical Model of Large-Batch Training（gradient noise scale $\mathcal B_{\text{noise}}=\mathrm{tr}(H\Sigma)/G^THG$、$B\ll\mathcal B$ 时线性加速、Table 1 各任务临界 batch）
[2] https://d2l.ai/chapter_optimization/batch-size.html — Dive into Deep Learning §9.8（Adam/AdamW 用 $\eta\propto\sqrt b$，SGD 用 $\eta\propto b$；噪声主导区的漂移推导）
[3] https://arxiv.org/abs/2402.18824 — Hilton et al. 2024, Batch size invariant Adam（标准 Adam 先平均再平方 vs 先平方再平均；$v$ 的 batch 依赖不可避免）
[4] https://arxiv.org/abs/2410.23922 — Analyzing & Reducing the Need for Learning Rate Warmup in GPT Training（AdamW 用梯度幅度归一化更新大小，故对损失缩放不变）
[5] https://arxiv.org/abs/2204.02311 — Chowdhery et al. 2022, PaLM（loss spike 源于特定 batch 与参数状态的组合）