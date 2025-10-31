# Transformer 架构详解

## 目录
1. [Transformer 概述](#transformer-概述)
2. [整体架构](#整体架构)
3. [编码器 (Encoder)](#编码器-encoder)
4. [解码器 (Decoder)](#解码器-decoder)
5. [关键组件详解](#关键组件详解)
6. [训练过程](#训练过程)
7. [推理过程](#推理过程)

---

## Transformer 概述

### 为什么需要 Transformer?

在 Transformer 之前,NLP 主要依赖 RNN/LSTM:

**RNN 的问题:**
- ❌ **串行计算**: 必须按顺序处理,无法并行
- ❌ **长距离依赖**: 梯度消失/爆炸问题
- ❌ **速度慢**: 处理长序列耗时

**Transformer 的优势:**
- ✅ **完全并行**: 所有位置同时计算
- ✅ **全局感知**: 直接建模任意距离的依赖
- ✅ **高效**: 训练和推理速度快

### 核心思想

> **"Attention Is All You Need"**

Transformer 完全基于注意力机制,抛弃了循环和卷积:
- **自注意力**: 序列内部建模关系
- **位置编码**: 保留位置信息
- **多头机制**: 从多个角度理解序列

---

## 整体架构

### 架构图

```
输入序列                                    输出序列
   ↓                                           ↓
[Embedding]                              [Embedding]
   ↓                                           ↓
[Position Encoding]                      [Position Encoding]
   ↓                                           ↓
┌─────────────────┐                      ┌─────────────────┐
│                 │                      │                 │
│  Encoder x N    │  ──────────→        │  Decoder x N    │
│                 │    (注意力)          │                 │
└─────────────────┘                      └─────────────────┘
                                               ↓
                                         [Linear + Softmax]
                                               ↓
                                           输出概率
```

### 数据流

**编码器:**
```
输入文本 → Token化 → Embedding → +位置编码 → N个编码器层 → 编码表示
```

**解码器:**
```
目标文本 → Token化 → Embedding → +位置编码 → N个解码器层 → 输出概率
                                   ↑
                          (接收编码器输出)
```

---

## 编码器 (Encoder)

### 编码器层结构

每个编码器层包含两个子层:

```
输入
 ↓
[Multi-Head Self-Attention]  ←┐
 ↓                             │ 残差连接
[Add & Normalize] ─────────────┘
 ↓
[Feed-Forward Network]       ←┐
 ↓                             │ 残差连接
[Add & Normalize] ─────────────┘
 ↓
输出
```

### 详细组件

#### 1. 多头自注意力 (Multi-Head Self-Attention)

**作用**: 让每个词关注输入序列中的所有词

$$\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, ..., \text{head}_h)W^O$$

其中每个头:
$$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

**参数**:
- 头数 $h = 8$
- 每个头的维度 $d_k = d_{model}/h = 64$

#### 2. 残差连接和层归一化

**残差连接**:
$$\text{output} = \text{LayerNorm}(x + \text{Sublayer}(x))$$

**为什么重要**:
- 缓解梯度消失
- 加速训练
- 允许更深的网络

#### 3. 前馈网络 (Feed-Forward Network)

两层全连接网络 + ReLU 激活:

$$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$

**参数**:
- 输入/输出维度: $d_{model} = 512$
- 隐藏层维度: $d_{ff} = 2048$

**作用**: 对每个位置独立地进行非线性变换

### 编码器栈

通常堆叠 **N = 6** 个相同的编码器层:

```python
# 伪代码
def encoder_stack(x, N=6):
    for i in range(N):
        # 多头自注意力
        attn_output = multi_head_attention(x, x, x)
        x = layer_norm(x + attn_output)
        
        # 前馈网络
        ffn_output = feed_forward(x)
        x = layer_norm(x + ffn_output)
    
    return x
```

---

## 解码器 (Decoder)

### 解码器层结构

每个解码器层包含三个子层:

```
输入
 ↓
[Masked Multi-Head Self-Attention]  ←┐
 ↓                                     │ 残差连接
[Add & Normalize] ─────────────────────┘
 ↓
[Multi-Head Cross-Attention]        ←┐
 ↓  (K,V来自编码器)                   │ 残差连接
[Add & Normalize] ─────────────────────┘
 ↓
[Feed-Forward Network]               ←┐
 ↓                                     │ 残差连接
[Add & Normalize] ─────────────────────┘
 ↓
输出
```

### 关键差异

#### 1. 掩码自注意力 (Masked Self-Attention)

**目的**: 防止位置 $i$ 看到位置 $i$ 之后的信息

**实现**: 使用因果掩码
```
[[1, 0, 0, 0],
 [1, 1, 0, 0],
 [1, 1, 1, 0],
 [1, 1, 1, 1]]
```

#### 2. 交叉注意力 (Cross-Attention)

**目的**: 让解码器关注编码器的输出

**计算**:
- Query: 来自解码器上一层
- Key & Value: 来自编码器输出

$$\text{CrossAttn} = \text{Attention}(Q_{\text{dec}}, K_{\text{enc}}, V_{\text{enc}})$$

这就是 Seq2Seq 中的"注意力机制"!

### 解码器栈

同样堆叠 **N = 6** 个解码器层

---

## 关键组件详解

### 1. 位置编码 (Positional Encoding)

**问题**: 自注意力本身没有位置信息

**解决**: 添加位置编码到词嵌入

$$PE_{(pos, 2i)} = \sin(pos / 10000^{2i/d_{model}})$$
$$PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d_{model}})$$

**特点**:
- 每个位置的编码唯一
- 相对位置关系可学习
- 可以外推到更长序列

**可视化**:
```python
# 位置0, 1, 2的编码示意
位置0: [sin(0/10000^0), cos(0/10000^0), sin(0/10000^0.04), ...]
位置1: [sin(1/10000^0), cos(1/10000^0), sin(1/10000^0.04), ...]
位置2: [sin(2/10000^0), cos(2/10000^0), sin(2/10000^0.04), ...]
```

### 2. 层归一化 (Layer Normalization)

对每个样本的特征维度归一化:

$$\text{LayerNorm}(x) = \gamma \frac{x - \mu}{\sigma} + \beta$$

**与 Batch Norm 的区别**:
- Batch Norm: 对批次维度归一化
- Layer Norm: 对特征维度归一化
- Layer Norm 更适合序列模型

### 3. Dropout

**位置**:
- 注意力权重上
- 每个子层输出上
- 位置编码上

**作用**: 防止过拟合

### 4. 输出层

**Linear + Softmax**:
```python
logits = Linear(decoder_output)  # [batch, seq_len, vocab_size]
probs = Softmax(logits)           # 每个位置的词概率分布
```

---

## 训练过程

### 1. 教师强制 (Teacher Forcing)

训练时,解码器的输入是**真实目标序列**(而非预测结果):

```
编码器输入: "I love AI"
解码器输入: "<sos> 我 爱"
解码器输出: "我 爱 AI"
目标序列:   "我 爱 AI <eos>"
```

**优势**: 训练更快,更稳定

### 2. 损失函数

使用交叉熵损失:

$$\mathcal{L} = -\sum_{t=1}^{T} \log P(y_t | y_{<t}, x)$$

**忽略 padding**: 通过掩码不计算 padding 位置的损失

### 3. 优化器

**Adam** 优化器 + **学习率预热**:

$$lr = d_{model}^{-0.5} \cdot \min(step^{-0.5}, step \cdot warmup^{-1.5})$$

前 `warmup_steps` 步线性增加,之后逐渐衰减。

### 4. 正则化技巧

- **Dropout**: 0.1
- **Label Smoothing**: 减少过拟合
- **Gradient Clipping**: 防止梯度爆炸

---

## 推理过程

### 自回归生成

推理时,逐步生成输出:

```python
# 伪代码
def inference(encoder_output, max_len=100):
    # 从 <sos> 开始
    decoder_input = ["<sos>"]
    
    for i in range(max_len):
        # 解码下一个词
        decoder_output = decoder(decoder_input, encoder_output)
        next_token = argmax(decoder_output[-1])
        
        # 添加到序列
        decoder_input.append(next_token)
        
        # 遇到 <eos> 停止
        if next_token == "<eos>":
            break
    
    return decoder_input
```

### 生成策略

1. **贪心搜索**: 每步选概率最高的词
   - 简单快速
   - 可能不是全局最优

2. **Beam Search**: 保留 top-k 个候选序列
   - 质量更高
   - 计算量更大

3. **采样**: 按概率分布随机采样
   - 增加多样性
   - 适合创造性任务

---

## 模型复杂度

### 参数量

以标准 Transformer (Base) 为例:

| 组件 | 参数量 |
|------|--------|
| 词嵌入 | `vocab_size × d_model` |
| 位置编码 | 0 (固定) |
| 每个编码器层 | ~7M |
| 每个解码器层 | ~10M |
| 输出层 | `vocab_size × d_model` |
| **总计** | ~65M (base), ~213M (large) |

### 计算复杂度

每层的复杂度:

| 操作 | 复杂度 |
|------|--------|
| Self-Attention | $O(n^2 \cdot d)$ |
| Feed-Forward | $O(n \cdot d^2)$ |

**瓶颈**: 当序列长 $n$ 很大时,自注意力成为瓶颈。

---

## Transformer 变体

### 1. 只用编码器
- **BERT**: 双向编码,用于理解任务
- **RoBERTa**: 改进的 BERT

### 2. 只用解码器
- **GPT**: 单向生成,用于生成任务
- **GPT-2/3**: 更大规模

### 3. 编码器-解码器
- **T5**: 统一框架,所有任务都是 text-to-text
- **BART**: 去噪自编码器

### 4. 高效 Transformer
- **Longformer**: 稀疏注意力,处理长文档
- **Linformer**: 线性复杂度注意力
- **Reformer**: 局部敏感哈希注意力

---

## 关键设计思想

### 1. 模块化
每个组件功能单一,易于替换和改进

### 2. 残差连接
让梯度流动更顺畅,支持更深网络

### 3. 层归一化
稳定训练,加速收敛

### 4. 多头机制
从多个表示子空间捕获信息

### 5. 位置编码
在保持并行性的同时保留位置信息

---

## 实现技巧

### 1. 维度一致性

确保所有层的输出维度一致,便于残差连接:
```
embed_dim = 512  # 贯穿始终
```

### 2. 初始化

- Xavier/Glorot 初始化
- 偏置初始化为 0

### 3. 训练稳定性

- 梯度裁剪
- 学习率预热
- 混合精度训练

### 4. 推理优化

- KV Cache: 缓存已计算的 Key 和 Value
- 批处理推理
- 模型量化

---

## 常见问题

### Q1: 为什么需要 6 层?
**A**: 经验值。更深可能更强,但也更难训练。可以根据任务调整。

### Q2: 编码器和解码器层数必须相同吗?
**A**: 不必。可以根据任务调整(如 6 层编码器 + 3 层解码器)。

### Q3: 能否只用编码器或解码器?
**A**: 可以!
- 只用编码器: 分类、NER 等理解任务 (BERT)
- 只用解码器: 语言生成任务 (GPT)

### Q4: Transformer 的主要限制是什么?
**A**: 
- 序列长度的平方复杂度
- 需要大量数据和计算资源
- 缺乏结构化归纳偏置

---

## 实战建议

### 学习路径
1. ✅ 理解自注意力机制
2. ✅ 实现多头注意力
3. ✅ 理解位置编码
4. 🎯 实现完整编码器
5. 🎯 实现完整解码器
6. 🎯 在简单任务上训练

### 调试技巧
- 先在小数据上过拟合
- 检查每层的输出形状
- 可视化注意力权重
- 监控梯度范数

### 优化方向
- 从小模型开始
- 使用预训练模型微调
- 考虑使用高效变体

---

## 总结

Transformer 的革命性在于:
1. **并行化**: 完全摆脱串行依赖
2. **全局感知**: 直接建模长距离依赖
3. **可扩展**: 堆叠更多层,使用更大数据
4. **通用性**: 适用于各种序列建模任务

**下一步**: 让我们用代码实现完整的 Transformer! 🚀

→ 运行 `code/03_transformer_model.py`
