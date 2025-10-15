#!/usr/bin/env python3
"""
Learnable Attention Pooling模块
使用可学习的query从大量token中聚合信息
"""

import torch
import torch.nn as nn


class LearnableAttentionPooling(nn.Module):
    """
    使用可学习的query embeddings通过attention从多个token中聚合信息
    类似于BERT的[CLS] token机制
    """
    
    def __init__(self, input_dim=3584, num_queries=4, num_heads=8, dropout=0.1):
        """
        初始化Attention Pooling模块
        
        Args:
            input_dim: 输入特征维度 (LLaVA的hidden_dim)
            num_queries: 可学习的query数量
            num_heads: Multi-head attention的头数
            dropout: Dropout比率
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.num_queries = num_queries
        self.num_heads = num_heads
        
        # 可学习的query embeddings
        self.queries = nn.Parameter(torch.randn(1, num_queries, input_dim))
        nn.init.normal_(self.queries, mean=0.0, std=0.02)
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(input_dim)
        self.norm2 = nn.LayerNorm(input_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(input_dim, input_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim * 4, input_dim),
            nn.Dropout(dropout)
        )
        
        print(f"✓ LearnableAttentionPooling初始化:")
        print(f"  - 输入维度: {input_dim}")
        print(f"  - Query数量: {num_queries}")
        print(f"  - Attention头数: {num_heads}")
    
    def forward(self, concat_features):
        """
        前向传播
        
        Args:
            concat_features: (batch_size, num_tokens, input_dim)
                           例如: (B, 1458, 3584) for current+goal
        
        Returns:
            output: (batch_size, num_queries, input_dim)
                   例如: (B, 4, 3584)
            attn_weights: attention权重 (可选，用于可视化)
        """
        batch_size = concat_features.size(0)
        
        # 扩展queries到batch
        queries = self.queries.expand(batch_size, -1, -1)  # (B, num_queries, input_dim)
        
        # Multi-head attention
        # queries attend to concat_features
        attn_out, attn_weights = self.attention(
            query=queries,
            key=concat_features,
            value=concat_features
        )  # attn_out: (B, num_queries, input_dim)
        
        # Residual connection + Layer norm
        queries = self.norm1(queries + attn_out)
        
        # Feed-forward network
        ffn_out = self.ffn(queries)
        
        # Residual connection + Layer norm
        output = self.norm2(queries + ffn_out)
        
        return output, attn_weights


if __name__ == "__main__":
    # 测试代码
    print("=" * 70)
    print("测试Learnable Attention Pooling")
    print("=" * 70)
    
    # 创建模块
    pooling = LearnableAttentionPooling(
        input_dim=3584,
        num_queries=4,
        num_heads=8
    )
    
    # 创建测试输入 (模拟current+goal拼接后的特征)
    batch_size = 2
    num_tokens = 1458  # 729 * 2
    input_dim = 3584
    
    test_input = torch.randn(batch_size, num_tokens, input_dim)
    
    print(f"\n输入形状: {test_input.shape}")
    
    # 前向传播
    output, attn_weights = pooling(test_input)
    
    print(f"输出形状: {output.shape}")
    print(f"Attention权重形状: {attn_weights.shape}")
    
    # 检查参数数量
    total_params = sum(p.numel() for p in pooling.parameters())
    trainable_params = sum(p.numel() for p in pooling.parameters() if p.requires_grad)
    
    print(f"\n参数统计:")
    print(f"  - 总参数: {total_params:,}")
    print(f"  - 可训练参数: {trainable_params:,}")
    
    print(f"\n✓ 测试通过!")

