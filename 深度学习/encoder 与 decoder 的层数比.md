---
created: 2026-11-30
updated: 2026-11-30
type: 概念
tags: [概念, Transformer, 架构设计, 训练技巧]
---

# encoder 与 decoder 的层数比

## 一句话

**没有普适的最优比。但有一条很硬的实证规律：在 autoregressive（逐 token 生成）场景下，把容量往 encoder 倾斜几乎不亏——12 层 encoder + 1 层 decoder 就能打平 6-6。**

所以你问的 **3:2 和 2:1，都在"合理"区间里**，但方向上**2:1 比 3:2 更有依据**。

## 先看历史默认值：1:1

| 模型 | 配置 |
|---|---|
| 原始 Transformer | **6 层 encoder + 6 层 decoder** [5] |
| T5-base / large | **12 + 12**、24 + 24（等深）[4] |

**1:1 是历史惯性，不是最优解。** 后来的研究专门质疑了这一点。

## 核心实证：Deep Encoder, Shallow Decoder

Kasai 等人（ICLR 2021）在**总层数固定的约束**下系统比较了各种分配：[1]

### 关键结果：12-1 ≈ 6-6

| 配置 | WMT14 EN→DE BLEU | 相对速度 |
|---|---|---|
| **6-6**（基线） | 28.3 | 1.0× |
| **12-1** | **28.3** | **2.5×** |
| 6-1 | 27.4 | 2.7× |

> **总层数从 12 增加到 13（甚至更少），质量不降，速度快 2.5 倍。**[1]

原话：

> **autoregressive 模型只要 encoder 有 4 层以上就能稳定工作。这证实了「深 encoder + 浅 decoder」在 AR 模型里比在 NAR 模型里更有效。**[1]

### 一个常被忽略的参数事实

> **decoder 层比 encoder 层多约 30% 的参数**，因为它多了 cross-attention。[1]

这解释了为什么砍 decoder 层**特别划算**——它不只是省层数，还省掉了每层最贵的部分之一。

**换算一下**（设 encoder 层 = 1，decoder 层 = 1.3）：

| 配置 | 等效参数量 |
|---|---|
| 6-6 | 13.8 |
| **12-1** | **13.3** |
| 8-4 | 13.2 |
| 9-3 | 12.9 |

**12-1 的总参数甚至比 6-6 更少，却打平了它。** 这是"容量往 encoder 倾斜"最有力的证据。

## 但有前提：任务类型决定方向

同一篇工作发现 **[1]**：

| 任务类型 | 最优分配 |
|---|---|
| **AR**（autoregressive，逐 token 生成） | **深 encoder + 浅 decoder** 更好 |
| **NAR**（non-autoregressive，并行生成） | **均衡**更好，只是略偏深 encoder |

**原因**：AR 的 decoder 是串行的，**层数直接乘在延迟上**；NAR 并行生成，decoder 深度不直接影响延迟。

## 反向的证据：one-to-many 时浅 decoder 会掉点

后续工作（EACL 2021）在多语言翻译上验证了边界：[2]

> 在 **one-to-many**（一个源语言译成多种目标语言）设置下，**decoder 很浅（1~2 层）时质量明显下降**。作者归因于**浅 decoder 容量不足以建模大量目标语言**。[2]

他们的解法是**共享 encoder + 多个浅 decoder**（DEMSD），2 层 decoder 就能**加速 1.8 倍且质量持平**。[2]

> **这给了一个重要限定**：浅 decoder 不是万能的，**当 decoder 要承担"多目标/多任务"的区分工作时，它需要容量**。

## 另一个方向的实验：加深 decoder

有工作对比了"把容量加给谁"（多语言 many-to-one）：[3]

| 配置 | 平均 BLEU |
|---|---|
| 6-6（基线） | 25.95 |
| 12-12 | 27.73 |
| **36-12**（只加深 encoder） | **27.98** |
| 12-24（只加深 decoder） | 27.63 |
| 24-24（均加深） | **28.43** |

**读法**：
- **只加 encoder（36-12，27.98）> 只加 decoder（12-24，27.63）**
- 但**两个都加（24-24，28.43）最好** —— 说明预算充足时**都要加**，只是 encoder 性价比更高

## 那 3:2 和 2:1 怎么选

### 换算成绝对层数（总预算固定）

| 总层数 | 3:2 (E:D) | 2:1 (E:D) | 1:1 |
|---|---|---|---|
| 6 | 4:2 | 4:2 | 3:3 |
| 12 | 7:5 | 8:4 | 6:6 |
| 24 | 14:10 | 16:8 | 12:12 |
| 36 | 22:14 | 24:12 | 18:18 |

### 决策表

| 你的情况 | 推荐 | 依据 |
|---|---|---|
| **AR 生成、延迟敏感** | **更深**（4:1 甚至 12:1） | 12-1 打平 6-6 且快 2.5× [1] |
| **decoder 要处理多目标/多任务** | **别太浅**（3:2 ~ 2:1） | O2M 时 1~2 层 decoder 掉点 [2] |
| **总预算充足** | **两个都加**，encoder 优先 | 24-24 > 36-12 > 12-24 [3] |
| **encoder 输入模态复杂**（图像/长序列） | **深 encoder**（2:1 以上） | 特征提取要够深 |
| **decoder 输出结构化、需要多层推理** | **接近 1:1** | 生成侧需要迭代 |
| **无明确约束** | **2:1 起步** | 有实证支撑，且比 3:2 更激进一点 |

## 对你 STISR 场景的具体建议

你的结构是「encoder + enhancer + mini_sr_decoder + mini_ocr_decoder」——**两个解码器**，这就改变了大小的算法。

### 关键区别：你的 decoder 不是"逐 token 生成"

- **NMT 的 decoder** 是 autoregressive，层数乘在延迟上 → 应该浅
- **你的 SR decoder / OCR decoder**：
  - SR 分支是**一次前向出整张图**（非 AR）→ **深度不直接乘延迟**
  - OCR 分支若是 CTC/并行解码 → 同理
  - 只有**自回归 OCR**（如 PARSeq 式）才受 decoder 深度影响

> **所以 NMT 的"12-1"结论不能直接套到你的 STISR 上。**

### 你库里已有的实际配置可以对照

| 论文 | 配置 |
|---|---|
| STIRER | 6 层 PSTST 编码器 + **两个独立解码器** |
| LRSTRN | 6 层骨干 + **mini（3 层）+ final** 双解码器 |

**它们的 mini 解码器都很浅（3 层左右），因为 mini 分支只负责中间监督**，真正的输出由 final 解码器给。

### 给你的建议

| 模块 | 建议 |
|---|---|
| **encoder** | 保持或加深（它要同时喂 SR 和 OCR 两条路，**容量压力最大**） |
| **enhancer** | 这是"共享的深层加工"，可以算作 encoder 的延伸 |
| **mini decoders** | **浅就够**（2~3 层），它们的职责是**中间监督**，不是最终输出 |
| **final decoder** | 按输出复杂度定；SR 非 AR 可以浅，AR 式 OCR 需要足够深 |

**一句话**：你的"mini 模块迭代"架构，本质是**把深度分配给 encoder/enhancer（共享加工），让 mini 解码器保持轻量**——这和 deep-encoder-shallow-decoder 的**精神一致**，只是理由不同（你是为了迭代效率，NMT 是为了解码延迟）。

## 三个常见误区

**① 以为 1:1 有理论依据。**
6-6 是原始论文的工程选择，T5 等深也是规模扩展的方便做法。**后来的实证明确质疑了等深**。[1]

**② 忽略 decoder 层更贵。**
decoder 层多 30% 参数（多 cross-attention）[1]，所以**砍一层 decoder 省的不等于砍一层 encoder**。

**③ 把 NMT 结论直接搬到视觉。**
"12-1 最好"的前提是**AR 解码**。你的 SR 分支是非 AR 的，**深度不乘延迟**，这条不适用。

## 一个实验建议

如果你要调这个比例，**固定总参数量**（不是固定层数）做对比，否则结论会混入"谁参数多"的影响：

```
对照组 A：encoder 加深，decoder 变浅，总参数不变
对照组 B：反之
对照组 C：等比同时加深
```

只比较"同参数量下"的指标，才能判断**分配**本身的影响。

## 相关笔记

- [[结构大改时该不该热启动]] — 你这套结构的训练策略
- [[热启动的限制]] — 改深度后能否热启动
- [[Transformer 为什么占显存]] — decoder 多了 cross-attention，显存也更多
- [[Transformer Decoder 中 self-attention 与 cross-attention 的顺序]] — decoder 层的内部结构
- [[STIRER 统一框架的低分辨率场景文本恢复与识别]] — 6 层编码器 + 双解码器的实例
- [[LRSTRN 恢复与识别迭代协同增强的低分辨率场景文本识别]] — mini/final 双解码器列

### 待建笔记

以下概念本文涉及但库中尚无独立笔记：LayerDrop 与层剪枝、early exit、latent depth（跨层共享）。

## Sources

[1] https://arxiv.org/abs/2006.10369 — Kasai et al. 2021, Deep Encoder, Shallow Decoder（12-1 打平 6-6 且快 2.5×；decoder 层多 30% 参数；AR vs NAR 的最优分配差异）
[2] https://aclanthology.org/2021.eacl-main.138.pdf — Multilingual NMT with Deep Encoder and Multiple Shallow Decoders（O2M 时浅 decoder 掉点；DEMSD 用 2 层 decoder 加速 1.8×）
[3] https://proceedings.neurips.cc/paper_files/paper/2020/file/1325cdae3b6f0f91a1b629307bf2d498-Paper.pdf — Deep Transformers with Latent Depth（36-12 vs 12-24 vs 24-24 的容量分配对比）
[4] https://arxiv.org/abs/1910.10683 — Raffel et al. 2019, T5（等深的规模扩展配置）
[5] https://arxiv.org/abs/1706.03762 — Vaswani et al. 2017, Attention Is All You Need（6-6 原始配置）