"""
自注意力机制 (Self-Attention) 的完整实现

本文件从零实现自注意力机制,包含详细的注释和可视化功能。
通过这个实现,你将深入理解注意力机制的每一个计算步骤。

作者: Transformer Learning Guide
日期: 2025-10-29
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


class SelfAttention(nn.Module):
    """
    自注意力机制的实现
    
    参数:
        embed_dim (int): 输入词向量的维度
        attention_dim (int): Q, K, V 的维度 (默认与 embed_dim 相同)
    """
    
    def __init__(self, embed_dim, attention_dim=None):
        super(SelfAttention, self).__init__()
        
        # 如果没有指定 attention_dim,就使用 embed_dim
        if attention_dim is None:
            attention_dim = embed_dim
            
        self.embed_dim = embed_dim
        self.attention_dim = attention_dim
        
        # 定义三个线性变换矩阵 W^Q, W^K, W^V
        self.W_q = nn.Linear(embed_dim, attention_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, attention_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, attention_dim, bias=False)
        
        # 缩放因子:除以 sqrt(d_k) 防止点积过大
        self.scale = torch.sqrt(torch.FloatTensor([attention_dim]))
        
    def forward(self, x, mask=None, return_attention=False):
        """
        前向传播
        
        参数:
            x: 输入张量,形状 [batch_size, seq_len, embed_dim]
            mask: 可选的掩码,形状 [batch_size, seq_len, seq_len]
            return_attention: 是否返回注意力权重(用于可视化)
            
        返回:
            output: 注意力输出,形状 [batch_size, seq_len, attention_dim]
            attention_weights: (可选) 注意力权重矩阵
        """
        batch_size, seq_len, _ = x.shape
        
        # ========== 步骤1: 计算 Q, K, V ==========
        # Q, K, V 的形状都是 [batch_size, seq_len, attention_dim]
        Q = self.W_q(x)  # Query: 我想找什么?
        K = self.W_k(x)  # Key: 我是什么?
        V = self.W_v(x)  # Value: 我的值是什么?
        
        print(f"Q shape: {Q.shape}")  # [batch_size, seq_len, attention_dim]
        print(f"K shape: {K.shape}")
        print(f"V shape: {V.shape}")
        
        # ========== 步骤2: 计算注意力得分 ==========
        # 计算 Q 和 K 的点积: QK^T
        # 形状: [batch_size, seq_len, seq_len]
        attention_scores = torch.matmul(Q, K.transpose(-2, -1))
        print(f"\nAttention scores shape: {attention_scores.shape}")
        
        # ========== 步骤3: 缩放 ==========
        # 除以 sqrt(d_k) 防止 softmax 梯度消失
        attention_scores = attention_scores / self.scale.to(x.device)
        print(f"Scaled attention scores (sample): \n{attention_scores[0]}")
        
        # ========== 步骤4: 应用掩码(可选) ==========
        if mask is not None:
            # 将掩码位置设为一个很大的负数,softmax后会接近0
            attention_scores = attention_scores.masked_fill(mask == 0, -1e10)
        
        # ========== 步骤5: Softmax 归一化 ==========
        # 将得分转换为概率分布(每行和为1)
        attention_weights = F.softmax(attention_scores, dim=-1)
        print(f"\nAttention weights shape: {attention_weights.shape}")
        print(f"Attention weights (sample, first row): \n{attention_weights[0][0]}")
        print(f"Sum of attention weights: {attention_weights[0][0].sum()}")  # 应该等于1
        
        # ========== 步骤6: 加权求和 ==========
        # 用注意力权重对 V 进行加权求和
        # 形状: [batch_size, seq_len, attention_dim]
        output = torch.matmul(attention_weights, V)
        print(f"\nOutput shape: {output.shape}")
        
        if return_attention:
            return output, attention_weights
        return output


def visualize_attention(attention_weights, tokens):
    """
    可视化注意力权重矩阵
    
    参数:
        attention_weights: 注意力权重,形状 [seq_len, seq_len]
        tokens: 词列表
    """
    plt.figure(figsize=(10, 8))
    
    # 使用热图显示注意力权重
    sns.heatmap(
        attention_weights.detach().numpy(),
        xticklabels=tokens,
        yticklabels=tokens,
        cmap='YlOrRd',
        annot=True,  # 显示数值
        fmt='.3f',   # 保留3位小数
        cbar_kws={'label': 'Attention Weight'}
    )
    
    plt.xlabel('Key (被关注的词)', fontsize=12)
    plt.ylabel('Query (当前词)', fontsize=12)
    plt.title('Self-Attention Weights Visualization', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('attention_visualization.png', dpi=300, bbox_inches='tight')
    print("\n✓ 注意力权重可视化已保存到 attention_visualization.png")
    plt.show()


def create_simple_example():
    """
    创建一个简单的示例来演示自注意力机制
    """
    print("=" * 60)
    print("自注意力机制演示")
    print("=" * 60)
    
    # 设置随机种子以保证可重复性
    torch.manual_seed(42)
    
    # ========== 定义输入 ==========
    # 假设我们有一个句子: "I love AI"
    tokens = ["I", "love", "AI"]
    seq_len = len(tokens)
    embed_dim = 8  # 词向量维度
    
    # 创建随机词向量作为输入 (实际应用中会用预训练的词向量)
    # 形状: [batch_size=1, seq_len=3, embed_dim=8]
    x = torch.randn(1, seq_len, embed_dim)
    
    print(f"\n输入句子: {' '.join(tokens)}")
    print(f"输入形状: {x.shape}")
    print(f"输入向量 (第一个词 'I'):\n{x[0][0]}")
    
    # ========== 创建自注意力模块 ==========
    attention = SelfAttention(embed_dim=embed_dim, attention_dim=16)
    
    # ========== 前向传播 ==========
    print("\n" + "=" * 60)
    print("开始计算自注意力...")
    print("=" * 60 + "\n")
    
    output, attention_weights = attention(x, return_attention=True)
    
    # ========== 分析结果 ==========
    print("\n" + "=" * 60)
    print("结果分析")
    print("=" * 60)
    
    print(f"\n输出形状: {output.shape}")
    print(f"输出向量 (第一个词 'I' 的新表示):\n{output[0][0]}")
    
    # 显示每个词最关注哪些词
    print("\n" + "-" * 60)
    print("每个词的注意力分布:")
    print("-" * 60)
    
    for i, token in enumerate(tokens):
        weights = attention_weights[0][i].detach().numpy()
        print(f"\n'{token}' 的注意力权重:")
        for j, other_token in enumerate(tokens):
            print(f"  对 '{other_token}': {weights[j]:.4f}", end="")
            # 用星号表示权重大小
            stars = "★" * int(weights[j] * 10)
            print(f"  {stars}")
    
    # ========== 可视化 ==========
    print("\n" + "=" * 60)
    print("生成可视化...")
    print("=" * 60)
    visualize_attention(attention_weights[0], tokens)
    
    return output, attention_weights


def demonstrate_masking():
    """
    演示掩码 (Masking) 的作用
    用于 Transformer 解码器中的因果注意力(不能看到未来的词)
    """
    print("\n\n" + "=" * 60)
    print("掩码演示:因果注意力 (Causal Attention)")
    print("=" * 60)
    
    torch.manual_seed(42)
    
    tokens = ["The", "cat", "sat"]
    seq_len = len(tokens)
    embed_dim = 8
    
    x = torch.randn(1, seq_len, embed_dim)
    
    # 创建因果掩码:下三角矩阵
    # [[1, 0, 0],
    #  [1, 1, 0],
    #  [1, 1, 1]]
    # 意思是:每个词只能看到它自己和之前的词
    mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0)
    
    print(f"\n因果掩码:\n{mask[0]}")
    print("\n解释:")
    print("  1 = 可以关注")
    print("  0 = 不可以关注(未来的词)")
    
    attention = SelfAttention(embed_dim=embed_dim)
    output, attention_weights = attention(x, mask=mask, return_attention=True)
    
    print(f"\n带掩码的注意力权重:\n{attention_weights[0]}")
    
    # 可视化
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        attention_weights[0].detach().numpy(),
        xticklabels=tokens,
        yticklabels=tokens,
        cmap='Blues',
        annot=True,
        fmt='.3f'
    )
    plt.title('Causal Self-Attention (with Masking)', fontweight='bold')
    plt.xlabel('Key')
    plt.ylabel('Query')
    plt.tight_layout()
    plt.savefig('causal_attention_visualization.png', dpi=300, bbox_inches='tight')
    print("\n✓ 因果注意力可视化已保存到 causal_attention_visualization.png")
    plt.show()


def compare_with_without_attention():
    """
    比较使用自注意力前后的词向量表示
    """
    print("\n\n" + "=" * 60)
    print("对比:使用自注意力前后的变化")
    print("=" * 60)
    
    torch.manual_seed(42)
    
    tokens = ["king", "queen", "man", "woman"]
    seq_len = len(tokens)
    embed_dim = 4
    
    # 创建输入(模拟词向量)
    x = torch.randn(1, seq_len, embed_dim)
    
    print("\n原始词向量:")
    for i, token in enumerate(tokens):
        print(f"  {token}: {x[0][i].detach().numpy()}")
    
    # 应用自注意力
    attention = SelfAttention(embed_dim=embed_dim)
    output, _ = attention(x, return_attention=True)
    
    print("\n经过自注意力后的表示:")
    for i, token in enumerate(tokens):
        print(f"  {token}: {output[0][i].detach().numpy()}")
    
    print("\n解释:")
    print("  每个词的新表示融入了其他词的信息")
    print("  例如:'king' 的新表示包含了对 'queen', 'man', 'woman' 的理解")


if __name__ == "__main__":
    """
    运行所有演示
    """
    print("\n" + "🚀" * 30)
    print("欢迎来到自注意力机制教程!")
    print("🚀" * 30)
    
    # 1. 基本示例
    create_simple_example()
    
    # 2. 掩码演示
    demonstrate_masking()
    
    # 3. 对比演示
    compare_with_without_attention()
    
    print("\n\n" + "=" * 60)
    print("✨ 教程完成!")
    print("=" * 60)
    print("\n你已经学会了:")
    print("  ✓ 自注意力的计算过程")
    print("  ✓ Q, K, V 的作用")
    print("  ✓ 注意力权重的含义")
    print("  ✓ 掩码的应用")
    print("\n下一步: 学习多头注意力机制 (Multi-Head Attention)")
    print("  → 运行: python code/02_multi_head_attention.py")
