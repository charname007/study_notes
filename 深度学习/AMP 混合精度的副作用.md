---
created: 2026-11-30
updated: 2026-11-30
type: 概念
tags: [概念, 训练技巧, 显存, 数值精度]
---

# AMP 混合精度的副作用

## 一句话

**显存大减是真收益，但副作用的根源只有一个：fp16 的数值范围太窄。** 这套方法最早由 Micikevicius 等人系统提出。[5] 所有坑（下溢、溢出、跳过更新、指标异常）都是这一条的衍生。

而且有个**免费的解法**：换成 **bf16**，大部分副作用直接消失。

## 根源：三种精度的数值范围

| | fp32 | **fp16** | **bf16** |
|---|---|---|---|
| 最小正规数 | $1.18\times10^{-38}$ | **$6.1\times10^{-5}$** | $1.18\times10^{-38}$ |
| 最小次正规 | $1.4\times10^{-45}$ | $5.96\times10^{-8}$ | $9.2\times10^{-41}$ |
| 最大有限值 | $3.4\times10^{38}$ | **$6.55\times10^{4}$** | $3.39\times10^{38}$ |
| 尾数位数 | 23 | **10** | **7** |

**关键不对称**：

- **fp16 的指数位只有 5 位** → 动态范围窄，**两头都容易撞墙**
- **bf16 的指数位与 fp32 相同（8 位）** → 范围与 fp32 一样，只是精度差（7 位尾数）

**这就是为什么 bf16 不需要 loss scaling。**[1]

## autocast 与 GradScaler 分别是什么

**它们是两个独立的模块，解决两个不同的问题。** PyTorch 官方原话：「`torch.autocast` 和 `torch.amp.GradScaler` 是**模块化的**，可以按需单独使用。」[1]

| | `autocast` | `GradScaler` |
|---|---|---|
| **解决什么** | 哪个算子用什么精度 | 梯度太小会不会丢 |
| **作用位置** | **前向**（含 loss） | **反向 + 优化器步** |
| **是不是必须** | 核心机制 | **只有 fp16 需要** |
| **bf16 时** | ✅ 要用 | ❌ **不需要** |

### 一句话区分

> **`autocast` 管「用不用半精度」，`GradScaler` 管「半精度会不会算坏」。**

## `autocast`：自动给每个算子挑精度

### 它做什么

`torch.amp` 的定位很明确：[1]

> 有些算子（如 linear、conv）在低精度下**快得多**；另一些算子（如归约类）**常需要 float32 的动态范围**。混合精度就是**给每个算子匹配它合适的 dtype**。

### 三档精度策略

`autocast` 内部维护**算子白名单**，分三类处理：[1]

| 策略 | 含义 | 典型算子 |
|---|---|---|
| **转 fp16** | 这些算子 fp16 又快又稳 | `conv1d/2d/3d`、`linear`、`matmul`、`mm`、`bmm`、`addmm`、`GRUCell`、`LSTMCell`、`prelu` |
| **强制 fp32** | 数值敏感，必须高精度 | `softmax`、`log_softmax`、`layer_norm`、`group_norm`、`exp`、`log`、`pow`、`sum`、`norm`、`**cross_entropy**`、`mse_loss`、`kl_div`、`nll_loss`、`binary_cross_entropy_with_logits`、`cdist`、`cosine_similarity` |
| **按最宽输入** | 不需要特定精度，但要求输入 dtype 一致 | `addcdiv`、`addcmul`、`atan2`、`bilinear`、`cross`、`dot`、`grid_sample`、`scatter_add`、`tensordot` |

**这张表解释了两件事**：

- **为什么 loss 天然在 fp32 算**：`cross_entropy`、`mse_loss` 全都在 fp32 名单里 → **你不需要手动转，autocast 已处理**
- **为什么 BN 在 fp32**：`group_norm`、`layer_norm` 在名单里（BN 本身也有专门处理）

### 三个必须知道的限制

**① 只对 out-of-place 算子生效** [1]

> 只有 out-of-place 算子和 Tensor 方法才会走 autocast。in-place 变体和显式传 `out=...` 的调用**允许在 autocast 区域内，但不会做精度转换**。

```python
a.addmm(b, c)          # ✅ 会 autocast
a.addmm_(b, c)         # ❌ 不会
a.addmm(b, c, out=d)   # ❌ 不会
```

**② 不要手动 `.half()`** [1]

> 进入 autocast 区域时，张量可以是任意类型。**使用 autocasting 时不应该对模型或输入调用 `half()` 或 `bfloat16()`。**

**③ 只包前向** [1]

> `autocast` **只应包住网络的前向传播（含 loss 计算）**。**不推荐在 autocast 下做反向传播。**

反向会自动沿用前向时该算子选的精度。

### 一个会直接报错的坑

**`binary_cross_entropy` 在 autocast 区域会抛异常。** [1]

原因：它的反向梯度可能超出 fp16 表示范围（前向输入是 fp16，反向梯度就必须也是 fp16，转 fp32 前向也没用，因为要转回去）。

**解法**：用 `binary_cross_entropy_with_logits` / `BCEWithLogitsLoss`，把 sigmoid 和 BCE 合并 —— 这个**是安全可 autocast 的**。[1]

> 这条对你的 STISR 有直接意义：如果你有像素级的 BCE 损失（比如二值 mask），必须换成 `_with_logits` 版本。

## `GradScaler`：给梯度加一个安全的放大倍数

### 它做什么

PyTorch 的定义：[1]

> 如果某个算子的前向是 float16 输入，那么它的反向就会产生 float16 梯度。**幅度小的梯度在 float16 里无法表示，会被刷成零（underflow），于是对应参数的更新就丢失了。**

`GradScaler` 就是**把 loss 乘一个 scale、让梯度整体放大到安全区、反传后再除回来**。

### 它做了四件事

| 调用 | 内部动作 |
|---|---|
| `scaler.scale(loss)` | loss × scale |
| `scaler.scale(loss).backward()` | 反传得到**放大的**梯度 |
| `scaler.step(optimizer)` | **① 反缩放 ② 检查 Inf/NaN ③ 无问题才 `optimizer.step()`** |
| `scaler.update()` | 根据是否溢出**调整 scale** |

**注意 `scaler.step()` 干了三件事**，这是它不能换成 `optimizer.step()` 的原因——**用后者就绕过了 NaN 检测**。

### 动态调整逻辑

| 情况 | 动作 |
|---|---|
| 梯度含 Inf/NaN | **scale 减半（×0.5），跳过本次更新** |
| 连续 2000 次无溢出 | **scale 翻倍（×2）** |

这就是它叫「**动态**」的原因：自动贴住「不溢出前提下的最高 scale」，最大化利用 fp16 的动态范围。

### 为什么 bf16 不需要它

| | fp16 | bf16 |
|---|---|---|
| 最小正规数 | $6.1\times10^{-5}$ | $1.18\times10^{-38}$ |
| 最大有限值 | $6.55\times10^{4}$ | $3.39\times10^{38}$ |
| **需要 GradScaler** | ✅ | ❌ |

**bf16 的指数位与 fp32 相同**，梯度再小也不会下溢、再大也不会轻易上溢。

官方原文佐证：**CPU 上用 bf16 做混合精度「只需要 `torch.autocast`」**。[1]

## 两者为什么是分开的

这是个好问题。答案是**职责边界清晰**：

| | 管什么 | 不管什么 |
|---|---|---|
| `autocast` | 前向里**每个算子的 dtype** | 梯度会不会下溢 |
| `GradScaler` | 反向/优化器步的**数值安全** | 哪个算子用什么精度 |

**分开的三个好处**：

1. **bf16 场景可以只用 autocast**（省掉一个组件）
2. **推理时只用 autocast**（没有反向，不需要 scaler）
3. **可以单独用 GradScaler**（比如手动管理精度时）

**推理的标准写法就是只有 autocast**：

```python
model.eval()
with torch.no_grad(), autocast(device_type='cuda', dtype=torch.float16):
    out = model(x)
# 不需要 GradScaler —— 没有反向
```

## 完整的训练模板

```python
scaler = GradScaler()          # 只在 fp16 需要

for x, y in loader:
    optimizer.zero_grad()

    # autocast 只包前向（含 loss）
    with autocast(device_type='cuda', dtype=torch.float16):
        out  = model(x)
        loss = loss_fn(out, y)

    scaler.scale(loss).backward()          # 放大后反传

    scaler.unscale_(optimizer)             # 反缩放（若要做 clip）
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

    scaler.step(optimizer)                 # 检查 NaN + 条件 step
    scaler.update()                        # 调整 scale
```

**如果用 bf16，去掉 `scaler` 相关的三行，直接 `loss.backward()` + `optimizer.step()`。**

```python
# bf16 版本 —— 简洁得多
for x, y in loader:
    optimizer.zero_grad()
    with autocast(device_type='cuda', dtype=torch.bfloat16):
        out  = model(x)
        loss = loss_fn(out, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    optimizer.step()
```

## 一张对照表

| 场景 | autocast | GradScaler |
|---|---|---|
| **fp16 训练** | ✅ | ✅ **必须** |
| **bf16 训练**（Ampere+） | ✅ | ❌ 不需要 |
| **fp16 推理** | ✅ | ❌ 无反向 |
| **bf16 推理** | ✅ | ❌ |
| **纯 fp32** | ❌ | ❌ |

## 副作用一：梯度下溢（最主要）

梯度小于 $6.1\times10^{-5}$ 时，在 fp16 里就**掉进次正规区（精度极差）**，小于 $5.96\times10^{-8}$ 直接**刷成 0**。

| 梯度量级 | fp16 | bf16 |
|---|---|---|
| $10^{-3}$ | ✅ 正常 | ✅ |
| $10^{-5}$ | ⚠️ 次正规（精度差） | ✅ |
| $10^{-6}$ | ⚠️ 次正规 | ✅ |
| $10^{-8}$ | ❌ **下溢为 0** | ✅ |[1]

**后果**：对应参数的更新**直接丢失**。PyTorch 文档的原话：[1]

> 幅度小的梯度在 float16 里无法表示，会被**刷成零（underflow）**，于是**这些参数的更新就丢了**。

### 解法：GradScaler 动态缩放

把 loss 乘以 $S$，梯度整体放大到安全区，反传后除回来。[1][2]

$$S\times10^{-7}=1.024\times10^{-4}\ \Rightarrow\ \text{fp16 可表示}\ ✅$$

**动态调整流程**（NVIDIA 的经典描述）：[2]

| 步骤 | 动作 |
|---|---|
| 1 | 维护 fp32 主权重 |
| 2 | 初始 $S$ 设很大（如 $2^{24}$） |
| 3 | loss × $S$，反向传播 |
| 4 | 若梯度含 Inf/NaN → **减半 $S$，跳过本次更新** |
| 5 | 否则 → 除以 $1/S$，正常更新 |
| 6 | 连续 $N$ 次无溢出 → **增大 $S$** |

默认参数：`init_scale=65536`、`growth_factor=2`、`backoff_factor=0.5`、`growth_interval=2000`。[1]

## 副作用二：溢出导致跳过更新

这是**最容易被忽略**的一条：scale 太大时梯度上溢成 Inf，**`scaler.step()` 会静默跳过这次参数更新**。[1][2]

NVIDIA 的说法：只要溢出**不频繁**，训练计划不用调整也能达到 fp32 的精度。[2]

> **但你要能察觉它。** 如果跳过太频繁，等效学习率就下降了。

**怎么查**：
```python
scaler = GradScaler()
prev = scaler.get_scale()
# ... 训练一步后 ...
if scaler.get_scale() < prev:
    print(f"溢出，scale 降到 {scaler.get_scale()}")   # 跳过了这次更新
```

**跳过率**应该很低。如果频繁跳过，说明模型数值不稳或 scale 设置不当。

## 副作用三：⚠️ bf16 预训练的模型不能用 fp16

这是 PyTorch 官方文档里一条**很具体的警告**，很多人踩过：[1]

> **大多数 bf16 预训练的模型无法在 fp16 的最大值 65504 范围内工作，会导致梯度【溢出】而不是下溢。** 这时 scale factor 可能降到 1 以下——尽管你可能期望 scale 总是大于 1，`GradScaler` **不保证这一点**。

**实践含义**：
- 加载一个 bf16 训出来的权重，却用 fp16 AMP → **可能全程 NaN**
- 反过来（bf16 训、fp16 用）通常没事
- **换精度前先确认权重的来源精度**

## 副作用四：精度损失的隐性影响

fp16 只有 10 位尾数（约 3~4 位十进制有效数字），bf16 只有 7 位。

**受影响的地方**：

| 操作 | 风险 |
|---|---|
| **大数相减**（如 `x - mean`） | 灾难性抵消 |
| **softmax**（含 exp） | 上溢或精度损失 |
| **LayerNorm / BatchNorm 的统计量** | 方差计算累积误差 |
| **loss 累加** | 小 loss 被大 loss 吞掉 |
| **小学习率 + 小梯度** | `w - lr*g` 中 `lr*g` 被舍入掉 |

**fastai 总结的三个数值问题**很精炼：[4]

1. **权重更新不精确**：$w=1$ 而 $lr\cdot g=0.0001$ 时，fp16 下这个更新**什么也没做**
2. **梯度下溢成 0**
3. **激活或 loss 上溢**（比梯度更容易撞 NaN）

### 标准缓解手段

NVIDIA 的建议很实用：[4]

- **BN 层保持 fp32**（权重不多，不占多少显存）
- **loss 计算保持在 fp32**（把模型最后输出转 fp32 再算损失）

**PyTorch 的 autocast 已经帮你处理了大部分**——它会自动把 softmax、BN、loss 等数值敏感算子留在 fp32。[1]但**自定义算子不在保护名单里**，需要手动 `with autocast(enabled=False)`。

## 副作用五：忘了配 GradScaler 的调用顺序

代码顺序错了会**静默失效**，不报错但没效果。

### 正确顺序

```python
scaler = GradScaler()

for x, y in loader:
    optimizer.zero_grad()
    with autocast(device_type='cuda', dtype=torch.float16):
        out = model(x)
        loss = loss_fn(out, y)
    scaler.scale(loss).backward()      # ① 先 scale 再 backward
    scaler.step(optimizer)             # ② 内部 unscale + 检查 NaN + step
    scaler.update()                    # ③ 更新 scale
```

### 关键：gradient clipping 要在 `unscale_` 之后

这是**最经典的坑**：[3]

```python
scaler.scale(loss).backward()
scaler.unscale_(optimizer)                          # 先反缩放
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)   # 再裁剪
scaler.step(optimizer)
scaler.update()
```

> **如果直接对 scaled 梯度做 clip，裁的是放大后的值**——等价于你设的 `max_norm` 被除以了 scale，**裁剪完全失效**。

### 其他常见错误

| 错误 | 后果 |
|---|---|
| 在 `autocast` 里调 `backward()` | 文档明确不推荐[3] |
| 忘了 `scaler.update()` | scale 永不调整 |
| 只 `scaler.scale(loss).backward()` 但用 `optimizer.step()` | gradients 还是放大的 → 步子巨大 |
| 用 `optimizer.step()` 而不用 `scaler.step()` | **NaN 不会被检测，坏梯度直接写进权重** |

## 副作用六：自定义算子可能不支持

`autocast` 靠一张**算子白名单**决定哪些用 fp16、哪些留 fp32。[1]

**不在名单里的算子**（自定义 CUDA 扩展、某些稀疏/可变形算子）会：
- 按输入 dtype 执行（可能全程 fp16，精度崩）
- 或直接报错

**解法**：在数值敏感的自定义算子外面套：

```python
with autocast(enabled=False):
    out = my_risky_op(x.float())    # 显式转 fp32
```

## 一个容易被误判的现象

你观察到「显存大减」——**注意减的是什么**：

| 项目 | AMP 后变化 |
|---|---|
| 权重 | fp32 → fp16，**减半** |
| 激活值 | **减半**（这是显存大减的主因） |
| **优化器状态 $m,v$** | **仍是 fp32，没变** |
| **master 权重** | **仍是 fp32，没变** |

回顾 [[Transformer 为什么占显存]] 的 16 bytes/param：

| 项目 | 原 | AMP 后 |
|---|---|---|
| 权重 | 4（fp32） | **2**（fp16） |
| 梯度 | 4 | **2** |
| master 权重 | 4 | 4 |
| $m$ | 4 | 4 |
| $v$ | 4 | 4 |
| **合计** | **20**（纯 fp32） | **16** |

**所以 AMP 省的主要是激活值（②）和权重/梯度，不省优化器。**

> 如果优化器状态是大头（大模型场景），AMP 帮不上——得靠 ZeRO 或 8-bit 优化器。

## 该选 fp16 还是 bf16

| | fp16 | **bf16** |
|---|---|---|
| 数值范围 | 窄（$10^{\pm4}$ 左右） | ✅ 与 fp32 相同 |
| 精度 | 10 位尾数 | 7 位尾数 |
| 需要 GradScaler | ✅ 必须 | ❌ **不需要** |
| 溢出风险 | 高 | 低 |
| 硬件支持 | 更广（V100+） | Ampere（A100/3090）以上 |

**如果硬件支持 bf16 → 优先 bf16**：省掉 GradScaler 的全部麻烦，只牺牲一点精度。

**对照你的 GPU**：V100 **不支持 bf16**（只有 fp16）；A800/3090/4080 **支持 bf16**。你 SSH 配置里那几个 A800 和 30/40 系卡都可以直接上 bf16。

## 一个检查清单

开 AMP 后，按这个顺序验证：

1. **loss 曲线**和 fp32 基线对比，前几个 epoch 是否一致（允许小抖动）
2. **跳过率**：打印 `scaler.get_scale()`，看是否频繁下降
3. **gradient clipping**：确认在 `unscale_` 之后
4. **BN 和 loss**：确认在 fp32 下计算（autocast 一般自动处理）
5. **最终指标**：和 fp32 基线比，掉点超过 0.5% 就值得查
6. **NaN 排查**：如果 bf16 权重配了 fp16 AMP，先换 bf16 试

## 相关笔记

- [[Transformer 为什么占显存]] — 16 bytes/param 的完整分解，AMP 改了哪几项
- [[checkpoint 保存策略]] — AMP 下 master 权重与 fp16 权重的保存差异
- [[热启动的限制]] — 精度变化对续训状态的影响
- [[各种初始化方式]] — 初始化尺度与数值范围的交互
- [[输出层激活的选择]] — loss 计算为什么要在 fp32

### 待建笔记

以下概念本文涉及但库中尚无独立笔记：autocast 的算子白名单机制、bf16 的舍入模式（round-to-nearest-even）、FP8 训练。

## Sources

[1] https://docs.pytorch.org/docs/main/amp.html — PyTorch AMP 官方文档（下溢说明、`GradScaler` 默认参数、bf16 模型用 fp16 会溢出的警告）
[2] https://docs.nvidia.com/deeplearning/performance/mixed-precision-training — NVIDIA 混合精度训练指南（动态 loss scaling 六步流程、溢出频率与训练计划）
[3] https://docs.pytorch.org/docs/2.14/notes/amp_examples.html — AMP 官方示例（`unscale_` 与 gradient clipping 的正确顺序）
[4] https://docs.fast.ai/training/callback.fp16.html — fastai 混合精度（三个数值问题；BN 留 fp32、loss 用 fp32）
[5] https://arxiv.org/abs/1803.05268 — Micikevicius et al. 2018, Mixed Precision Training（原始方法）