"""
完整的 Transformer 模型实现

本文件实现了完整的 Transformer 架构,包括:
- 多头注意力机制
- 位置编码
- 编码器和解码器
- 完整的 Transformer 模型

作者: Transformer Learning Guide
日期: 2025-10-29
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. 多头注意力机制
# ============================================================

class MultiHeadAttention(nn.Module):
    """
    多头注意力机制
    
    将输入投影到多个子空间,每个子空间独立计算注意力,
    然后拼接所有头的输出。
    """
    
    def __init__(self, d_model, num_heads, dropout=0.1):
        """
        参数:
            d_model: 模型维度
            num_heads: 注意力头的数量
            dropout: dropout 概率
        """
        super(MultiHeadAttention, self).__init__()
        
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度
        
        # Q, K, V 的线性变换
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # 输出的线性变换
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([self.d_k]))
        
    def split_heads(self, x, batch_size):
        """
        将最后一个维度分割成 (num_heads, d_k)
        x: [batch_size, seq_len, d_model]
        return: [batch_size, num_heads, seq_len, d_k]
        """
        x = x.view(batch_size, -1, self.num_heads, self.d_k)
        return x.permute(0, 2, 1, 3)
    
    def forward(self, query, key, value, mask=None):
        """
        前向传播
        
        参数:
            query: [batch_size, seq_len_q, d_model]
            key: [batch_size, seq_len_k, d_model]
            value: [batch_size, seq_len_v, d_model]
            mask: [batch_size, 1, seq_len_q, seq_len_k] 或 [batch_size, 1, 1, seq_len_k]
        """
        batch_size = query.shape[0]
        
        # 1. 线性变换
        Q = self.W_q(query)  # [batch_size, seq_len_q, d_model]
        K = self.W_k(key)    # [batch_size, seq_len_k, d_model]
        V = self.W_v(value)  # [batch_size, seq_len_v, d_model]
        
        # 2. 分割成多头
        Q = self.split_heads(Q, batch_size)  # [batch_size, num_heads, seq_len_q, d_k]
        K = self.split_heads(K, batch_size)  # [batch_size, num_heads, seq_len_k, d_k]
        V = self.split_heads(V, batch_size)  # [batch_size, num_heads, seq_len_v, d_k]
        
        # 3. 计算注意力得分
        # [batch_size, num_heads, seq_len_q, d_k] @ [batch_size, num_heads, d_k, seq_len_k]
        # -> [batch_size, num_heads, seq_len_q, seq_len_k]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale.to(query.device)
        
        # 4. 应用掩码
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e10)
        
        # 5. Softmax
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 6. 加权求和
        # [batch_size, num_heads, seq_len_q, seq_len_k] @ [batch_size, num_heads, seq_len_v, d_k]
        # -> [batch_size, num_heads, seq_len_q, d_k]
        context = torch.matmul(attention_weights, V)
        
        # 7. 合并多头
        # [batch_size, num_heads, seq_len_q, d_k] -> [batch_size, seq_len_q, num_heads, d_k]
        context = context.permute(0, 2, 1, 3).contiguous()
        # -> [batch_size, seq_len_q, d_model]
        context = context.view(batch_size, -1, self.d_model)
        
        # 8. 输出线性变换
        output = self.W_o(context)
        
        return output, attention_weights


# ============================================================
# 2. 位置编码
# ============================================================

class PositionalEncoding(nn.Module):
    """
    位置编码
    
    使用正弦和余弦函数生成位置编码,加到词嵌入上
    """
    
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        """
        参数:
            d_model: 词嵌入维度
            max_len: 最大序列长度
            dropout: dropout 概率
        """
        super(PositionalEncoding, self).__init__()
        
        self.dropout = nn.Dropout(dropout)
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # 计算 div_term = 10000^(2i/d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            (-math.log(10000.0) / d_model))
        
        # PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        # PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 添加 batch 维度: [max_len, d_model] -> [1, max_len, d_model]
        pe = pe.unsqueeze(0)
        
        # 注册为 buffer (不会被当作模型参数,但会随模型一起保存/加载)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        """
        参数:
            x: [batch_size, seq_len, d_model]
        返回:
            [batch_size, seq_len, d_model]
        """
        # 添加位置编码
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ============================================================
# 3. 前馈网络
# ============================================================

class PositionWiseFeedForward(nn.Module):
    """
    位置前馈网络
    
    两层全连接网络,中间有 ReLU 激活
    FFN(x) = max(0, xW1 + b1)W2 + b2
    """
    
    def __init__(self, d_model, d_ff, dropout=0.1):
        """
        参数:
            d_model: 输入/输出维度
            d_ff: 隐藏层维度
            dropout: dropout 概率
        """
        super(PositionWiseFeedForward, self).__init__()
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        """
        x: [batch_size, seq_len, d_model]
        return: [batch_size, seq_len, d_model]
        """
        # x -> [batch_size, seq_len, d_ff]
        x = self.linear1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # [batch_size, seq_len, d_ff] -> [batch_size, seq_len, d_model]
        x = self.linear2(x)
        return x


# ============================================================
# 4. 编码器层
# ============================================================

class EncoderLayer(nn.Module):
    """
    单个编码器层
    
    包含:
    1. 多头自注意力
    2. Add & Norm
    3. 前馈网络
    4. Add & Norm
    """
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(EncoderLayer, self).__init__()
        
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)
        
        # 层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        """
        参数:
            x: [batch_size, seq_len, d_model]
            mask: [batch_size, 1, 1, seq_len]
        """
        # 1. 多头自注意力 + 残差连接 + 层归一化
        attn_output, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # 2. 前馈网络 + 残差连接 + 层归一化
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x


# ============================================================
# 5. 解码器层
# ============================================================

class DecoderLayer(nn.Module):
    """
    单个解码器层
    
    包含:
    1. 掩码多头自注意力
    2. Add & Norm
    3. 多头交叉注意力 (与编码器交互)
    4. Add & Norm
    5. 前馈网络
    6. Add & Norm
    """
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(DecoderLayer, self).__init__()
        
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """
        参数:
            x: 解码器输入 [batch_size, tgt_len, d_model]
            encoder_output: 编码器输出 [batch_size, src_len, d_model]
            src_mask: 源序列掩码 [batch_size, 1, 1, src_len]
            tgt_mask: 目标序列掩码 (因果掩码) [batch_size, 1, tgt_len, tgt_len]
        """
        # 1. 掩码自注意力
        attn_output, _ = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # 2. 交叉注意力 (Q来自解码器,K和V来自编码器)
        cross_output, _ = self.cross_attn(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + self.dropout(cross_output))
        
        # 3. 前馈网络
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        
        return x


# ============================================================
# 6. 完整的 Transformer 模型
# ============================================================

class Transformer(nn.Module):
    """
    完整的 Transformer 模型
    
    包含编码器栈和解码器栈
    """
    
    def __init__(
        self,
        src_vocab_size,      # 源语言词汇表大小
        tgt_vocab_size,      # 目标语言词汇表大小
        d_model=512,         # 模型维度
        num_heads=8,         # 注意力头数
        num_encoder_layers=6,  # 编码器层数
        num_decoder_layers=6,  # 解码器层数
        d_ff=2048,           # 前馈网络隐藏层维度
        dropout=0.1,         # Dropout 概率
        max_len=5000         # 最大序列长度
    ):
        super(Transformer, self).__init__()
        
        # 词嵌入
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        # 编码器层栈
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_encoder_layers)
        ])
        
        # 解码器层栈
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_decoder_layers)
        ])
        
        # 输出层
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model
        
        # 初始化参数
        self._init_parameters()
        
    def _init_parameters(self):
        """初始化模型参数"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def make_src_mask(self, src):
        """
        创建源序列掩码 (用于padding)
        src: [batch_size, src_len]
        return: [batch_size, 1, 1, src_len]
        """
        src_mask = (src != 0).unsqueeze(1).unsqueeze(2)
        return src_mask
    
    def make_tgt_mask(self, tgt):
        """
        创建目标序列掩码 (padding + 因果掩码)
        tgt: [batch_size, tgt_len]
        return: [batch_size, 1, tgt_len, tgt_len]
        """
        batch_size, tgt_len = tgt.shape
        
        # Padding 掩码
        tgt_pad_mask = (tgt != 0).unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, tgt_len]
        
        # 因果掩码 (下三角矩阵)
        tgt_sub_mask = torch.tril(
            torch.ones((tgt_len, tgt_len), device=tgt.device)
        ).bool()  # [tgt_len, tgt_len]
        
        # 合并两个掩码
        tgt_mask = tgt_pad_mask & tgt_sub_mask
        return tgt_mask
    
    def encode(self, src, src_mask):
        """
        编码器前向传播
        src: [batch_size, src_len]
        src_mask: [batch_size, 1, 1, src_len]
        return: [batch_size, src_len, d_model]
        """
        # 1. 词嵌入 + 缩放
        x = self.src_embedding(src) * math.sqrt(self.d_model)
        
        # 2. 位置编码
        x = self.pos_encoding(x)
        
        # 3. 通过所有编码器层
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        
        return x
    
    def decode(self, tgt, encoder_output, src_mask, tgt_mask):
        """
        解码器前向传播
        tgt: [batch_size, tgt_len]
        encoder_output: [batch_size, src_len, d_model]
        src_mask: [batch_size, 1, 1, src_len]
        tgt_mask: [batch_size, 1, tgt_len, tgt_len]
        return: [batch_size, tgt_len, d_model]
        """
        # 1. 词嵌入 + 缩放
        x = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        
        # 2. 位置编码
        x = self.pos_encoding(x)
        
        # 3. 通过所有解码器层
        for layer in self.decoder_layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        
        return x
    
    def forward(self, src, tgt):
        """
        前向传播
        src: [batch_size, src_len]
        tgt: [batch_size, tgt_len]
        return: [batch_size, tgt_len, tgt_vocab_size]
        """
        # 创建掩码
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt)
        
        # 编码
        encoder_output = self.encode(src, src_mask)
        
        # 解码
        decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)
        
        # 输出层
        output = self.fc_out(decoder_output)
        
        return output


# ============================================================
# 7. 测试和演示
# ============================================================

def test_transformer():
    """测试 Transformer 模型"""
    print("=" * 60)
    print("Transformer 模型测试")
    print("=" * 60)
    
    # 设置参数
    src_vocab_size = 1000
    tgt_vocab_size = 1000
    d_model = 512
    num_heads = 8
    num_encoder_layers = 6
    num_decoder_layers = 6
    d_ff = 2048
    dropout = 0.1
    
    # 创建模型
    model = Transformer(
        src_vocab_size, tgt_vocab_size, d_model, num_heads,
        num_encoder_layers, num_decoder_layers, d_ff, dropout
    )
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n模型参数量:")
    print(f"  总参数: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")
    
    # 创建示例输入
    batch_size = 2
    src_len = 10
    tgt_len = 12
    
    src = torch.randint(1, src_vocab_size, (batch_size, src_len))
    tgt = torch.randint(1, tgt_vocab_size, (batch_size, tgt_len))
    
    print(f"\n输入形状:")
    print(f"  源序列: {src.shape}")
    print(f"  目标序列: {tgt.shape}")
    
    # 前向传播
    model.eval()
    with torch.no_grad():
        output = model(src, tgt)
    
    print(f"\n输出形状: {output.shape}")
    print(f"  期望形状: [batch_size={batch_size}, tgt_len={tgt_len}, tgt_vocab_size={tgt_vocab_size}]")
    
    print("\n✓ 模型测试成功!")


def visualize_positional_encoding():
    """可视化位置编码"""
    print("\n" + "=" * 60)
    print("位置编码可视化")
    print("=" * 60)
    
    d_model = 512
    max_len = 100
    
    pe_module = PositionalEncoding(d_model, max_len, dropout=0)
    pe = pe_module.pe.squeeze(0).numpy()  # [max_len, d_model]
    
    plt.figure(figsize=(15, 5))
    
    # 绘制位置编码热图
    plt.subplot(1, 2, 1)
    plt.imshow(pe, cmap='RdBu', aspect='auto')
    plt.xlabel('Dimension')
    plt.ylabel('Position')
    plt.title('Positional Encoding Heatmap')
    plt.colorbar()
    
    # 绘制不同维度的位置编码曲线
    plt.subplot(1, 2, 2)
    for i in [0, 1, 2, 3, 10, 50, 100, 200]:
        if i < d_model:
            plt.plot(pe[:, i], label=f'dim {i}')
    plt.xlabel('Position')
    plt.ylabel('Encoding Value')
    plt.title('Positional Encoding for Different Dimensions')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('positional_encoding.png', dpi=300, bbox_inches='tight')
    print("✓ 位置编码可视化已保存到 positional_encoding.png")
    plt.show()


if __name__ == "__main__":
    print("\n" + "🚀" * 30)
    print("完整 Transformer 模型实现")
    print("🚀" * 30)
    
    # 1. 测试模型
    test_transformer()
    
    # 2. 可视化位置编码
    visualize_positional_encoding()
    
    print("\n" + "=" * 60)
    print("✨ 恭喜!你已经掌握了 Transformer 的完整实现!")
    print("=" * 60)
    print("\n接下来你可以:")
    print("  ✓ 在实际任务上训练这个模型")
    print("  ✓ 尝试改进模型架构")
    print("  ✓ 探索 BERT、GPT 等变体")
    print("\n下一步: 查看实战项目")
    print("  → projects/machine_translation/")
