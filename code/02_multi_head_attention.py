"""
多头注意力机制实现和可视化

本文件实现多头注意力,并提供丰富的可视化功能,
帮助理解不同头学习到的不同模式。

作者: Transformer Learning Guide
日期: 2025-10-29
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制
    
    将输入分成多个头,每个头独立计算注意力,
    最后拼接所有头的输出。
    """
    
    def __init__(self, d_model, num_heads, dropout=0.1):
        """
        参数:
            d_model: 模型维度 (必须能被 num_heads 整除)
            num_heads: 注意力头的数量
            dropout: dropout 概率
        """
        super(MultiHeadAttention, self).__init__()
        
        assert d_model % num_heads == 0, \
            f"d_model ({d_model}) 必须能被 num_heads ({num_heads}) 整除"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度
        
        print(f"初始化多头注意力:")
        print(f"  模型维度 (d_model): {d_model}")
        print(f"  头数 (num_heads): {num_heads}")
        print(f"  每个头维度 (d_k): {self.d_k}")
        
        # 定义 Q, K, V 的线性变换
        # 可以为所有头一次性计算,而不是每个头单独计算
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        
        # 输出的线性变换
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([self.d_k]))
        
    def split_heads(self, x, batch_size):
        """
        将最后一个维度分割成 (num_heads, d_k)
        
        输入: [batch_size, seq_len, d_model]
        输出: [batch_size, num_heads, seq_len, d_k]
        """
        # 先reshape成 [batch_size, seq_len, num_heads, d_k]
        x = x.view(batch_size, -1, self.num_heads, self.d_k)
        # 然后转置成 [batch_size, num_heads, seq_len, d_k]
        return x.permute(0, 2, 1, 3)
    
    def combine_heads(self, x, batch_size):
        """
        将多个头合并回原始维度
        
        输入: [batch_size, num_heads, seq_len, d_k]
        输出: [batch_size, seq_len, d_model]
        """
        # 转置: [batch_size, num_heads, seq_len, d_k] -> [batch_size, seq_len, num_heads, d_k]
        x = x.permute(0, 2, 1, 3).contiguous()
        # reshape: [batch_size, seq_len, num_heads, d_k] -> [batch_size, seq_len, d_model]
        return x.view(batch_size, -1, self.d_model)
    
    def forward(self, query, key, value, mask=None, return_attention=False):
        """
        前向传播
        
        参数:
            query: [batch_size, seq_len_q, d_model]
            key: [batch_size, seq_len_k, d_model]
            value: [batch_size, seq_len_v, d_model]
            mask: [batch_size, 1, seq_len_q, seq_len_k]
            return_attention: 是否返回注意力权重
        
        返回:
            output: [batch_size, seq_len_q, d_model]
            attention_weights: (可选) [batch_size, num_heads, seq_len_q, seq_len_k]
        """
        batch_size = query.shape[0]
        
        print(f"\n{'='*60}")
        print(f"多头注意力前向传播")
        print(f"{'='*60}")
        
        # ========== 步骤1: 线性变换 ==========
        print(f"\n步骤1: 线性变换")
        print(f"  输入 Q 形状: {query.shape}")
        
        Q = self.W_q(query)  # [batch_size, seq_len_q, d_model]
        K = self.W_k(key)    # [batch_size, seq_len_k, d_model]
        V = self.W_v(value)  # [batch_size, seq_len_v, d_model]
        
        print(f"  变换后 Q 形状: {Q.shape}")
        
        # ========== 步骤2: 分割成多头 ==========
        print(f"\n步骤2: 分割成多头")
        
        Q = self.split_heads(Q, batch_size)  # [batch, num_heads, seq_len_q, d_k]
        K = self.split_heads(K, batch_size)  # [batch, num_heads, seq_len_k, d_k]
        V = self.split_heads(V, batch_size)  # [batch, num_heads, seq_len_v, d_k]
        
        print(f"  分割后 Q 形状: {Q.shape}")
        print(f"  [batch_size={batch_size}, num_heads={self.num_heads}, seq_len={Q.shape[2]}, d_k={self.d_k}]")
        
        # ========== 步骤3: 缩放点积注意力 ==========
        print(f"\n步骤3: 计算注意力得分")
        
        # 计算注意力得分: Q @ K^T
        scores = torch.matmul(Q, K.transpose(-2, -1))  # [batch, num_heads, seq_len_q, seq_len_k]
        print(f"  得分矩阵形状: {scores.shape}")
        
        # 缩放
        scores = scores / self.scale.to(query.device)
        
        # 应用掩码
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e10)
        
        # Softmax
        attention_weights = F.softmax(scores, dim=-1)  # [batch, num_heads, seq_len_q, seq_len_k]
        attention_weights = self.dropout(attention_weights)
        
        print(f"  注意力权重形状: {attention_weights.shape}")
        
        # ========== 步骤4: 加权求和 ==========
        print(f"\n步骤4: 加权求和")
        
        # 注意力加权 V
        context = torch.matmul(attention_weights, V)  # [batch, num_heads, seq_len_q, d_k]
        print(f"  上下文向量形状: {context.shape}")
        
        # ========== 步骤5: 合并多头 ==========
        print(f"\n步骤5: 合并多头")
        
        context = self.combine_heads(context, batch_size)  # [batch, seq_len_q, d_model]
        print(f"  合并后形状: {context.shape}")
        
        # ========== 步骤6: 输出线性变换 ==========
        print(f"\n步骤6: 输出线性变换")
        
        output = self.W_o(context)  # [batch, seq_len_q, d_model]
        print(f"  最终输出形状: {output.shape}")
        
        if return_attention:
            return output, attention_weights
        return output


def visualize_multi_head_attention(attention_weights, tokens, num_heads_to_show=4):
    """
    可视化多头注意力的不同头
    
    参数:
        attention_weights: [num_heads, seq_len, seq_len]
        tokens: 词列表
        num_heads_to_show: 显示多少个头
    """
    num_heads = min(num_heads_to_show, attention_weights.shape[0])
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for i in range(num_heads):
        ax = axes[i]
        
        # 获取第 i 个头的注意力权重
        head_attention = attention_weights[i].detach().numpy()
        
        # 绘制热图
        sns.heatmap(
            head_attention,
            xticklabels=tokens,
            yticklabels=tokens,
            cmap='YlOrRd',
            annot=True,
            fmt='.2f',
            ax=ax,
            cbar_kws={'label': 'Attention Weight'}
        )
        
        ax.set_title(f'Head {i+1}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Key', fontsize=12)
        ax.set_ylabel('Query', fontsize=12)
    
    plt.suptitle('Multi-Head Attention Visualization', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('multi_head_attention_visualization.png', dpi=300, bbox_inches='tight')
    print("\n✓ 多头注意力可视化已保存到 multi_head_attention_visualization.png")
    plt.show()


def compare_heads(attention_weights, tokens):
    """
    比较不同头学到的模式
    """
    num_heads = attention_weights.shape[0]
    
    print("\n" + "="*60)
    print("不同头的注意力模式分析")
    print("="*60)
    
    for i in range(num_heads):
        head_attention = attention_weights[i].detach().numpy()
        
        print(f"\n头 {i+1}:")
        
        # 对每个查询词,找出它最关注的键词
        for q_idx, query_token in enumerate(tokens):
            # 获取该查询词对所有键词的注意力
            attn = head_attention[q_idx]
            
            # 找到最高注意力的键
            max_idx = np.argmax(attn)
            max_attn = attn[max_idx]
            
            print(f"  '{query_token}' 最关注 '{tokens[max_idx]}' (权重: {max_attn:.3f})", end="")
            
            # 如果不是自注意(不是关注自己)
            if max_idx != q_idx:
                print(" ← 跨词注意!")
            else:
                print(" ← 自注意")


def demonstrate_multi_head():
    """
    演示多头注意力机制
    """
    print("🚀" * 30)
    print("多头注意力机制演示")
    print("🚀" * 30)
    
    # 设置随机种子
    torch.manual_seed(42)
    
    # 定义参数
    d_model = 16  # 较小的维度便于演示
    num_heads = 4
    tokens = ["The", "cat", "sat", "down"]
    seq_len = len(tokens)
    
    # 创建输入
    x = torch.randn(1, seq_len, d_model)
    
    print(f"\n输入句子: {' '.join(tokens)}")
    print(f"词向量维度: {d_model}")
    print(f"注意力头数: {num_heads}")
    print(f"每个头维度: {d_model // num_heads}")
    
    # 创建多头注意力模块
    multi_head_attn = MultiHeadAttention(d_model, num_heads)
    
    # 前向传播
    output, attention_weights = multi_head_attn(x, x, x, return_attention=True)
    
    print(f"\n" + "="*60)
    print(f"结果汇总")
    print(f"="*60)
    print(f"输出形状: {output.shape}")
    print(f"注意力权重形状: {attention_weights.shape}")
    print(f"  [batch_size=1, num_heads={num_heads}, seq_len={seq_len}, seq_len={seq_len}]")
    
    # 分析不同头
    compare_heads(attention_weights[0], tokens)
    
    # 可视化
    visualize_multi_head_attention(attention_weights[0], tokens)


def demonstrate_head_importance():
    """
    演示不同头的重要性
    """
    print("\n\n" + "="*60)
    print("头的重要性分析")
    print("="*60)
    
    torch.manual_seed(42)
    
    d_model = 16
    num_heads = 8
    tokens = ["I", "love", "machine", "learning"]
    seq_len = len(tokens)
    
    x = torch.randn(1, seq_len, d_model)
    
    multi_head_attn = MultiHeadAttention(d_model, num_heads, dropout=0)
    output, attention_weights = multi_head_attn(x, x, x, return_attention=True)
    
    # 计算每个头的"多样性"(熵)
    attention_weights_np = attention_weights[0].detach().numpy()
    
    entropies = []
    for i in range(num_heads):
        # 计算该头所有注意力分布的平均熵
        head_attn = attention_weights_np[i]
        head_entropy = 0
        for row in head_attn:
            # 计算熵: -Σ p*log(p)
            entropy = -np.sum(row * np.log(row + 1e-10))
            head_entropy += entropy
        head_entropy /= seq_len
        entropies.append(head_entropy)
    
    print("\n每个头的注意力分布熵 (越高越分散):")
    for i, entropy in enumerate(entropies):
        print(f"  头 {i+1}: {entropy:.3f}", end="")
        if entropy == max(entropies):
            print(" ← 最分散")
        elif entropy == min(entropies):
            print(" ← 最集中")
        else:
            print()
    
    # 可视化
    plt.figure(figsize=(10, 6))
    plt.bar(range(1, num_heads+1), entropies, color='steelblue', alpha=0.7)
    plt.xlabel('Head Number', fontsize=12)
    plt.ylabel('Entropy (Diversity)', fontsize=12)
    plt.title('Attention Diversity Across Heads', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('head_diversity.png', dpi=300, bbox_inches='tight')
    print("\n✓ 头的多样性可视化已保存到 head_diversity.png")
    plt.show()


if __name__ == "__main__":
    print("\n" + "🎓" * 30)
    print("欢迎来到多头注意力机制教程!")
    print("🎓" * 30)
    
    # 1. 基本演示
    demonstrate_multi_head()
    
    # 2. 头的重要性分析
    demonstrate_head_importance()
    
    print("\n\n" + "="*60)
    print("✨ 教程完成!")
    print("="*60)
    print("\n你已经学会了:")
    print("  ✓ 多头注意力的工作原理")
    print("  ✓ 如何分割和合并多个头")
    print("  ✓ 不同头学到的不同模式")
    print("  ✓ 头的多样性分析")
    print("\n下一步: 学习完整 Transformer 架构")
    print("  → 阅读: docs/03_Transformer架构详解.md")
    print("  → 运行: python code/03_transformer_model.py")
