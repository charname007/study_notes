---
created: 2026-12-03
updated: 2026-12-03
type: 概念
tags: [概念, 残差连接, 泛化, 过拟合, 曝光偏差]
---

# 残差连接与过拟合、exposure bias

## 一句话

**这两个问题的答案完全相反：**

| | 残差连接的影响 | 机制 |
|---|---|---|
| **过拟合** | ✅ **有影响，但方向是「改善泛化」** | 改变函数类的容量与核结构 |
| **exposure bias** | ❌ **基本无关** | 它源于「训练/推理前缀分布错位」，是**训练目标**的属性，不是架构属性 |

## 先分清两个问题的性质

| | 过拟合 | exposure bias |
|---|---|---|
| **问题的层次** | **架构 + 容量 + 数据** | **训练范式 vs 推理过程** |
| **决定因素** | 参数量、正则、数据量 | teacher forcing 喂 GT 前缀 |
| **残差能否影响** | ✅ 能 | ❌ 几乎不能 |

> **exposure bias 的因果链是「MLE + teacher forcing → 前缀分布 $d_{\text{data}}\ne d_{\pi_\theta}$」**，这条链上**没有任何一环是「第几层加了残差」**。

## 第一部分：残差连接如何影响泛化

### 结论有理论支撑：残差**改善**泛化

这不是经验观察，有严格结果。

#### ① 残差网络只需「对数级」过参数化

NeurIPS 2019 的算法相关泛化界：[1]

> 深度残差网络用梯度下降训练后，**训练/测试误差之间差距很小**，且所需的过参数化**只需与深度的对数成正比**；而所有已知的**非残差**深度网络泛化界，其过参数化要求**至少是深度的多项式级**。

> 原文称这「provide an explanation for why residual networks are preferable to non-residual ones」。[1]

#### ② NTK 视角：非残差的核会退化，残差的不会

> 深 FFNet 诱导的函数类**在深度趋于无穷时渐近不可学习**；而 ResNet 的核**不出现这种退化**。[3]

**这就是「为什么 ResNet 泛化比深 FFNet 好」的一个理论解释。**

#### ③ 容量控制只需依赖深度（宽度无关）

IJCAI 2019 用 $\ell_{p,q}$-范数做权重归一化分析 Rademacher 复杂度：[4]

> 残差结构（shortcut）**使泛化界更小**，这解释了为什么 ResNet 比 DNN 泛化更好。[4]

还有一条正交的思路用**加权路径范数**做正则：把「跳连」与「非线性」区别对待，**经过更多非线性变换的路径被施以更大权重**。[8] 它的估计只依赖目标函数而非训练所得参数，且在高维下达到与 Monte Carlo 同阶的最优率。[8]

### ⚠️ 但有一个关键的限定：**缩放**才是真正的开关

这是最重要、也最容易被忽略的一点。

2403.04545 给出了一个很强的负结果：[2]

> 若残差分支的缩放因子 $\alpha$ 是**常数**，则当深度 $L\to\infty$ 时，残差网络核（RNTK）退化成**「尖峰核」（spike kernel）**：
> $$r^{(L)}(x,x')\to \tfrac14\quad(x\ne x'),\qquad r^{(L)}(x,x)=1$$
> 这意味着**网络失去判别力**——把所有不同输入都视为同等相关，**泛化性能变得平凡，且不随样本量改善**。[2]

**把核矩阵写出来看更直观**（$n=5$）：

$$K=0.75\,I+0.25\,J \;\Rightarrow\; \text{特征值}=[0.75,0.75,0.75,0.75,\;2.0]$$

> **除最大的一个之外，其余特征值全部相等** → 核完全看不出样本间的差异。

而只要让 $\alpha$ **随深度快速衰减**（$\alpha=L^{-\gamma},\gamma\in(1/2,1]$），配合 early stopping，**过参数化 ResNet 就能达到 minimax 最优泛化率**。[2]

> 作者明确称这个缩放机制是「**implicit architectural regularizer**」——它原本是为优化稳定性设计的，却隐式地主宰了泛化。[2]

### 这解释了你熟悉的一批技巧

| 技巧 | 本质 |
|---|---|
| **ReZero / Fixup** | 把残差分支缩放初始化成小值 |
| **DiT 的 adaLN-Zero** | 残差分支的调制参数零初始化 |
| **LayerScale** | 每层残差分支一个可学习小缩放 |
| **Stochastic Depth / DropPath** | 随机把缩放置 0，等价于**期望意义上的缩放** |

**你的 STISR 如果用了零初始化的残差分支，那已经在做「隐式正则」了。**

### 一个直接的经验证据

Stochastic Depth 论文里最有说服力的一组对比：[5]

| 模型 | 错误率 |
|---|---|
| ResNet-110（固定深度） | ~6.6% |
| **ResNet-1202（固定深度）** | **6.67%（比 110 层还差 → 过拟合/退化）** |
| **ResNet-1202 + 随机深度** | **4.91%** |

> **同样 1202 层，只把残差分支按概率丢弃，错误率从 6.67% 降到 4.91%。**
> 这不是「加残差」的功劳，而是**改变残差分支的有效缩放**带来的泛化收益。

### 所以「加不加残差」会过拟合吗

**问法需要修正。真正的三档是：**

| 配置 | 泛化表现 |
|---|---|
| **无残差**（深 FFNet） | 深了**退化成不可学习**，谈不上过拟合 |
| **有残差、缩放不当**（常数 $\alpha$） | 深了核退化，泛化平凡 |
| **有残差、缩放得当**（小/衰减/随机） | ✅ **最优** |

> **过拟合不是「加残差」引起的。** 残差反而让「深」这件事在泛化上变得可行。

## 第二部分：残差连接与 exposure bias 有关系吗

### 直接答案：**没有直接关系**

exposure bias 的定义：[7]

> 模型只在**训练数据分布**上被暴露过，而没暴露在自己的预测上。训练时用 GT 前缀，推理时用自己生成的前缀，**沿途的错误会快速累积**。[7]

**这条因果链里没有「架构里第几层有残差」这个变量。**

给模型加不加残差，**训练时喂的仍然是 GT 前缀，推理时喂的仍然是自己的输出**——错位依然存在。

### 为什么容易误以为有关系

因为二者都涉及「误差传播」这个词，但**它们在不同的维度上**：

| | 传播方向 | 范围 |
|---|---|---|
| **残差 / 梯度** | **纵向**：跨层反传 | 一次前向/反传内部 |
| **exposure bias** | **横向**：跨时间步 | 整个序列的生成过程 |

**残差解决的是「梯度能不能传回浅层」，exposure bias 是「前缀分布错位」。**

### 有一个间接的、但真实的联系：误差累积的**幅度**会被架构影响

误差累积有理论界（模仿学习视角）：[6]

$$T\epsilon\;\le\;\mathcal{R}(\pi_{BC})\;\le\;T^2\epsilon$$

其中 $\epsilon$ 是每步期望误差，$T$ 是序列长度。

> 下界假设**无累积**（每步 $\epsilon$），上界假设**最坏情况**（误差逐步线性增长 → 整体 $T^2$）。[6]

实测：$\text{AccErr}_{\le l}$ **随长度近似二次增长**，验证了累积确实存在。[6]

**关键在于：架构（含残差）影响的是 $\epsilon$（单步误差），不是 $T^2$ 这个累积结构。**

| 你改什么 | 影响到 |
|---|---|
| 残差 / 深度 / 宽度 | $\epsilon$（每步更准 → 整体按比例下降） |
| teacher forcing vs scheduled sampling | **累积结构本身**（把 $T^2$ 拉向 $T$） |

> **换句话说：改架构能让误差累积的「起点」更低，但改不了「它会累积」这件事。**

### 还有一层：残差可能导致「过平滑」，反而加剧抄袭前文

这个联系是**间接且不确定的**，但值得一提：

深度残差网络有「**过平滑**」倾向——多层恒等映射让相邻 token 的表示趋同。在自回归生成中，若表示过度平滑，模型可能**更依赖复制上文的表层模式**，而不是真正「理解」应该输出什么。

**但**：这是**推断，不是本文引用的任何论文的结论**。⚠️ 我没有找到直接测「残差 vs exposure bias」的实验。所以这条只作为**值得检验的猜想**，不要当结论用。

## 直接回答你的问题

### Q1：残差连接的添加与否会导致过拟合吗？

**不会以「过拟合」的形式。** 实际情况是：

- **不加残差** → 深网络**退化**（训练都训不好），不是过拟合
- **加残差但缩放不当** → 核退化，泛化平凡
- **加残差且缩放得当** → 泛化最好

> 如果你担心过拟合，**该看的是残差分支的缩放、宽度、数据量**，而不是「要不要残差」。加 `LayerScale` / 零初始化比删残差有用得多。

### Q2：会导致 exposure bias 吗？

**不会。** exposure bias 由 **teacher forcing 这个训练范式**决定，与残差无关。

**要治它，得改训练方式**：

| 方法 | 做什么 |
|---|---|
| **Scheduled Sampling** | 训练时按概率喂自己预测的前缀 |
| **DAgger / on-policy 蒸馏** | 用模型自己产生的状态来训练 |
| **Seq2Seq 的序列级 RL** | 直接用序列级指标优化 |
| **扩散 / 非自回归范式** | 从根本上绕开逐步生成 |

## 一个判据：怎么区分你遇到的是哪个问题

| 现象 | 更可能是 |
|---|---|
| **训练 loss 很低，测试 loss 高** | 过拟合 → 看容量/正则 |
| **训练 loss 也降不下去** | 优化问题（可能残差不足导致退化） |
| **teacher forcing 下指标很好，自由生成时崩** | **exposure bias** |
| **生成越长越差，且超线性** | exposure bias 的累积效应 |

> **第三条是最干净的诊断**：同一模型、同一数据，只把输入前缀从 GT 换成自生成，看掉多少。

## 相关笔记

- [[曝光偏差 Exposure Bias]] — 完整机制、缓解方法谱系、争议（Schmidt 2019 vs Arora 2022）
- [[DropPath 随机深度]] — 残差分支的随机缩放，即本文「缩放决定泛化」的实例
- [[transformer的2道残差连接]] — 两道残差各自保护什么
- [[各种初始化方式]] — 零初始化残差分支与方差校正
- [[梯度检查点]] — 另一条与「深度」相关的工程权衡
- [[互导架构中的支路丢弃]] — 同样是「按概率丢弃通路」，但对象是跨支路输入

### 待建笔记

以下概念本文涉及但库中尚无独立笔记：ReZero / Fixup / LayerScale 的具体实现、NTK 与 RNTK 的推导、过平滑（over-smoothing）现象。

## Sources

[1] https://proceedings.neurips.cc/paper_files/paper/2019/file/6e2290dbf1e11f39d246e7ce5ac50a1e-Paper.pdf — Algorithm-Dependent Generalization Bounds for Overparameterized Deep Residual Networks（NeurIPS 2019；残差需仅对数级过参数化，非残差需多项式级）
[2] https://arxiv.org/html/2403.04545v3 — Branch Scaling Manifests as Implicit Architectural Regularization（常数 $\alpha$ 使 RNTK 退化为尖峰核；$\alpha=L^{-\gamma}$ 达 minimax 最优率）
[3] https://arxiv.org/pdf/2002.6262 — Why Do Deep Residual Networks Generalize Better than Deep Feedforward Networks?（NTK 视角，FFNet 核渐近不可学习）
[4] https://ijcai.org/proceedings/2019/288 — Theoretical Investigation of Generalization Bound for Residual Networks（shortcut 使泛化界更小）
[5] https://arxiv.org/abs/1603.09382 — Huang et al. 2016, Deep Networks with Stochastic Depth（ResNet-1202：6.67% → 4.91%）
[6] https://arxiv.org/html/2204.01171v3 — Arora et al. 2022, Why Exposure Bias Matters（$T\epsilon\le\mathcal R\le T^2\epsilon$、AccErr 近二次增长）
[7] https://arxiv.org/abs/1511.06732 — Ranzato et al. 2016, Sequence Level Training with RNNs（exposure bias 的原始定义）
[8] https://arxiv.org/abs/1903.02154 — A Priori Estimates of the Population Risk for Residual Networks（weighted path norm 正则）