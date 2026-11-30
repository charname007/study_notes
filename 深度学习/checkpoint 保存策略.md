---
created: 2026-11-30
updated: 2026-11-30
type: 概念
tags: [概念, 训练技巧, 模型选择, 过拟合]
---

# checkpoint 保存策略

## 一句话结论

**这两个「只保存」根本不是同一件事，不该二选一。**

- **只存 best** → 服务于**推理**：交付/评测用哪个权重
- **只存 last** → 服务于**续训**：断电/抢占后从哪继续

**它们承载的状态不一样，所以标准做法是两个都存。**

## 先看内容差异（最根本的区别）

这是很多人没意识到的第一点：**last 和 best 存的东西不一样。**

| 内容 | last（续训用） | best（推理用） |
|---|---|---|
| 模型权重 | ✅ | ✅ |
| **优化器状态**（Adam 的 $m,v$） | ✅ **必需** | ❌ 不需要 |
| **学习率调度器状态** | ✅ **必需** | ❌ 不需要 |
| **epoch / global_step** | ✅ **必需** | ❌ |
| **dataloader / 数据位置** | ✅ 有状态时必需 | ❌ |
| **RNG 状态**（复现用） | ✅ 必需 | ❌ |

**一个完整的续训 checkpoint 包含六类状态**：模型权重、优化器状态、LR 调度器状态、训练进度、数据集迭代位置、RNG 状态。[7]

**best 只该有第一项。** 拿 best 去续训是错的——优化器动量全丢，相当于重新热启动，学习率曲线也接不上。

代码里能看得很清楚：`save_model()` 存 `model_state_dict + optim_state_dict + epoch`，而 `save_best_model()` 主要留权重和最优指标。[6]

## 只存 best 的三个坑

### ① 选中的 best 本身有乐观偏差（选择偏差）

这是**理论上最重要的一条**。

从 $K$ 个 epoch 里挑验证集最好的那个，**这个最大值天然高于真实性能**。核心近似：

$$\mathbb{E}[\max_{1\le i\le K} X_i] - \mu \;\approx\; \sigma\sqrt{2\ln K}$$

**实测**（模拟 100 epoch、不同验证集噪声 $\sigma$）：

| epoch 数 | 验证噪声 $\sigma$ | 选中 epoch 的验证值 | 它的真实值 | **乐观偏差** |
|---|---|---|---|---|
| 10 | 0.5 | 88.97 | 89.62 | $-0.65$ |
| 50 | 1.0 | 90.76 | 89.46 | **+1.30** |
| 100 | 1.0 | 91.39 | 89.57 | **+1.82** |
| 300 | 2.0 | 94.07 | 89.50 | **+4.56** |

**规律很清楚**：噪声越大、epoch 越多，偏差越大。$\sigma=1$、$K=1000$ 时期望偏差约 **3.7 分**。

这不是实现 bug，是**统计必然**。Cawley & Talbot 那篇经典论文专门论证：**模型选择过程本身会过拟合，其影响量级常常与「算法之间的差异」相当**，不能忽略。[2]

这个领域还有专门的名字叫 **overtuning**：约 **10%** 的情况下，被选为"最优"的配置在测试集上**比默认配置还差**。[3]

### ② best 可能是「噪声尖峰」而非「真正的平台期」

配合①看：如果验证曲线在平台期抖动，best 很容易落在一个**恰好抖动到高的点**，而不是稳定最优区域。

**缓解办法**：
- 用**更平滑的指标**（多个 epoch 的滑动平均，或完整验证集而非子集）
- 用**相对提升阈值**（比如提升 >0.1% 才更新 best），避免被抖动牵着走

### ③ 只存 best 无法续训

最实际的坑：训练到 100 epoch 被抢占，best 出现在 37 epoch。**从 best 恢复**会让优化器重新初始化，学习率调度也接不上，等于浪费了 63 个 epoch 的动量信息。

## 只存 last 的三个坑

### ① 最后 epoch 不一定最好

如果验证指标还在波动，或已经过拟合（验证性能下降但训练损失还在降），last 是**最差的选择之一**。

### ② last 可能刚好在坏点上

如果验证集小或指标噪声大，last 恰好是个低谷的概率不低。

### ③ 丢失了「最优时刻」的证据

事后想知道「训练过程中最好到过多少」，只能看日志里的记录，拿不到对应权重。

## 一项容易被忽略的实证发现

有工作系统对比了两种选择协议（2026，26 个 UCI 数据集 + CIFAR-10/TinyImageNet）：[1]

- **post-hoc 选择**（跑完所有 epoch，事后挑验证最好的）
- **patience 早停**（验证不提升就停）

结论很反直觉：**没有任何验证准则在所有设置下都更优**；而且**同一个准则在两种协议下的相对表现会翻转**——[1]

- post-hoc 下：**直接用目标指标的验证版本**来选，gap 常常不比用验证 loss 差
- 早停下：**指标型准则反而产生更大的 gap**

> 作者的结论：**验证准则不应该和它的「操作角色」分开选**——用来排序的准则，不一定适合用来决定何时停。[1]

**实践含义**：如果你用 `patience` 早停，**别直接把目标指标当早停信号**（容易停太早），用更稳的验证 loss 更保险。

## 那「每个 epoch 都存」呢？这是第三个选项

best 和 last 是**保存策略**，而「每个 epoch 都存」是**保存频率**——它是另一条轴。

### 成本实算

一个 checkpoint 含「权重 + 优化器 $m,v$」= 3 份参数量：

| 模型规模 | 仅权重 | +优化器（fp32） | ×100 epoch |
|---|---|---|---|
| TATT 14.9M | 0.06 GB | 0.17 GB | **16.7 GB** |
| MPGTSRN 29.95M | 0.11 GB | 0.33 GB | **33.5 GB** |
| Swin-B 88M | 0.33 GB | 0.98 GB | **98.3 GB** |
| ViT-L 307M | 1.14 GB | 3.43 GB | **343 GB** |

**你的 STISR 场景（15~30M、100 epoch）**：

| 策略 | 磁盘 |
|---|---|
| 每 epoch 存（仅权重） | 6~11 GB |
| 每 epoch 存（含优化器） | 17~34 GB |
| **每 5 epoch 存（含优化器）** | 3~7 GB |
| 只存 best + last | < 1 GB |

**还有被忽略的一项：I/O 时间。** 每个 epoch 写几 GB 会**直接拖慢训练**——尤其在你共享存储或机械硬盘时。

### 关键发现：post-hoc 选择确实优于在线选 best

有工作专门证明了这个（2024）：[8]

> **post-hoc 变换（SWA、ensembling、温度缩放）会让性能趋势发生反转**——这叫 **post-hoc reversal**，在**高噪声设置下尤其明显**。

具体：**基准模型早期严重过拟合时，ensembling 和 SWA 反而更偏好训练更久的模型**。[8]

**因此他们提出 post-hoc selection：用 post-hoc 指标指导早停和 checkpoint 选择。**

结果：
- 多数数据集上 **post-hoc 选择优于「在线挑 best」**，常常有 **>2× 的改善**
- 在 LLM 指令微调数据集上，MMR 提升 **>1.5×**（对比 naive 选择）[8]

> **这就是「每个 epoch 都存」的核心价值**——它让你能做 post-hoc 选择，而不必在训练时就锁死 best。

### 但你不必存全部：三种省盘替代方案

| 方案 | 做法 | 存多少 |
|---|---|---|
| **post-hoc 选 best** | 全存，跑完再挑 | ❌ 最贵 |
| **SWA / checkpoint averaging** | 只存**后 1/3**的 epoch，取平均 | 中 |
| **EMA / LAWA** | **在线维护滑动平均**，只需 1 份 buffer | ✅ **最省** |

**关键实践结论（来自 NMT 的复评）**：[9]

> 平均值**只在「后期、兼容、同一轨迹」的 checkpoint 上有效**。训练早期的不稳定快照混进来会**拉低**性能。

LLM 预训练的实践是**从训练 10%~15% 之后才开始平均**。[9]

**而且**：加权平均、梯度辅助插值、开发集优化插值权重，**都没有明显优于简单均匀平均**。[9]

> 所以别过度设计——**均匀平均就够**。

### 一个反直觉的点：checkpoint averaging ≠ ensemble

| | 产物 | 推理成本 |
|---|---|---|
| **权重平均**（SWA/EMA） | **一个模型** | ✅ 与单模型相同 |
| **预测集成**（checkpoint ensemble） | 多个模型投票 | ❌ 与模型数成正比 |

有实验显示 checkpoint ensemble 效果更好，但代价是**多次前向**；而权重平均在 CIFAR-10 上**反而有害**。[9]

**如果你只是想让指标好看一点又不想加推理成本 → 选权重平均（EMA）。**

## 那该怎么选：按场景

| 场景 | 存什么 |
|---|---|
| **正式训练 / 可能中断** | **last + best 都存**（默认做法） |
| **一次性小实验 / 不会中断** | 只存 best（省磁盘） |
| **要复现 / 发论文** | last + best + **周期性快照**（每 N epoch） |
| **大模型（几十 GB）** | last（滚动覆盖）+ best，**不要**存所有 epoch |
| **超参搜索** | 只存 best + 记录曲线（中间权重没用） |

### 主流框架怎么做

NeMo/PyTorch Lightning 的 `ModelCheckpoint` 同时支持两个开关：[5]

```python
checkpoint_callback = ModelCheckpoint(
    save_best_model=True,   # 按 monitor 指标存最优
    save_last=True,         # 存最后一个，供续训
    monitor="val_loss",
    save_top_k=2,           # 最多留 2 个
)
```

`save_last` 的定义就是「会话中最后一个 checkpoint，用于找到最近的可续训点」。[5]

## 五个实践要点

**① 用哪个指标当 monitor，要跟目标一致。**
验证 loss 和下游指标（F1/识别率）可能不同步。最好直接 monitor 你真正在乎的那个，但注意上面的发现——**如果同时用它早停，会更不稳**。

**② 别让 best 被单个 batch 的抖动触发。**
加最小提升阈值：`if val_metric > best + min_delta`。

**③ 存 best 时，考虑也存一份 EMA 权重。**
EMA（指数滑动平均）常常比瞬时权重更稳，且天然抵抗①里说的噪声尖峰。

**④ 报告结果时注意①的偏差。**
如果你在验证集上挑了 best 再报验证集分数，**那个分数是乐观的**。正确做法：best 只在验证集上选，**最终分数报独立测试集**。[4]

**⑤ 定期清理。**
`save_top_k` 别设太大。滚动保留 last + 少数几个 best 通常够用。

## 相关笔记

- [[输出层激活的选择]] — 同属「训练细节决定成败」的类别
- [[DropPath 随机深度]] — 训练/推理行为不一致的另一个例子
- [[生成模型的数据归一化约定]] — 训练与推理约定必须配套
- [[PSNR 与 SSIM 图像质量指标]] — 用什么指标衡量「best」的问题
- [[曝光偏差 Exposure Bias]] — 训练分布与推理分布错配的经典案例

### 待建笔记

以下概念本文涉及但库中尚无独立笔记：选择偏差与模型选择过拟合（Cawley & Talbot）、EMA 权重（指数滑动平均）、早停的 patience 机制。

## Sources

[1] https://arxiv.org/abs/2602.22107 — Don't stop me now: How Validation Criteria Affect Checkpoint Selection and Early Stopping（post-hoc vs patience 早停的系统对比，26 UCI + CIFAR-10/TinyImageNet）
[2] https://jmlr.org/papers/volume11/cawley10a/cawley10a.pdf — Cawley & Talbot 2010, On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation
[3] https://arxiv.org/abs/2506.19540 — Overtuning in Hyperparameter Optimization（约 10% 情况下"最优"配置比默认更差）
[4] https://arxiv.org/pdf/1811.12808v3.pdf — Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning（测试集必须独立）
[5] https://docs.nvidia.com/nemo-framework/user-guide/25.02/nemo-2.0/features/logging.html — NeMo `ModelCheckpoint` 的 `save_best_model` / `save_last` / `save_top_k`
[6] https://deepwiki.com/cnstark/easytorch/7.1-checkpoint-management — `save_model` vs `save_best_model` 的字段差异
[7] https://forgather.readthedocs.io/en/latest/checkpointing/user_guide/ — 完整 checkpoint 应含六类状态（权重/优化器/LR/进度/数据位置/RNG）
[8] https://arxiv.org/abs/2404.07815 — Ranjan et al. 2024, Post-Hoc Reversal: Are We Selecting Models Prematurely?（post-hoc 选择优于在线选 best，常 >2×；LLM 指令微调 >1.5× MMLU）
[9] https://arxiv.org/pdf/2502.06761 — When, Where and Why to Average Weights?（SWA/EMA/LAWA；后期兼容 checkpoint 才有效；均匀平均已足够；权重平均 vs 预测集成的成本差异）
