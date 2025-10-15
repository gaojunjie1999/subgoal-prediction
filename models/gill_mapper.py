#!/usr/bin/env python3
"""
GILL Mapper实现
基于GILL项目的TextFcLayer，用于将特征映射到视觉输出空间
"""

import torch
import torch.nn as nn


class GILLMapper(nn.Module):
    """
    GILL Mapper模块
    
    使用Transformer架构将输入特征映射到输出空间
    包含残差连接和可学习的query embeddings
    
    架构:
    1. 残差连接: x = x + input_embs
    2. FC层: hidden_dim映射
    3. Transformer: encoder-decoder结构
    4. 输出层: 映射到目标维度
    """
    
    def __init__(
        self,
        input_dim=384,
        output_dim=384,
        num_tokens=4,
        hidden_dim=512,
        num_encoder_layers=4,
        num_decoder_layers=4,
        num_heads=4,
        dropout=0.0
    ):
        """
        初始化GILL Mapper
        
        Args:
            input_dim: 输入特征维度
            output_dim: 输出特征维度
            num_tokens: 输入/输出token数量
            hidden_dim: Transformer隐藏层维度
            num_encoder_layers: Encoder层数
            num_decoder_layers: Decoder层数
            num_heads: 注意力头数
            dropout: Dropout比例
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_tokens = num_tokens
        self.hidden_dim = hidden_dim
        
        # 1. 输入映射层
        self.fc_in = nn.Linear(input_dim, hidden_dim)
        
        # 2. Transformer (encoder-decoder)
        self.transformer = nn.Transformer(
            d_model=hidden_dim,
            nhead=num_heads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        
        # 3. 可学习的query embeddings
        self.query_embs = nn.Parameter(
            torch.randn(1, num_tokens, hidden_dim)
        )
        
        # 4. 输出映射层
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        # Xavier初始化
        nn.init.xavier_uniform_(self.fc_in.weight)
        nn.init.zeros_(self.fc_in.bias)
        
        nn.init.xavier_uniform_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)
        
        # Query embeddings使用小的随机值
        nn.init.normal_(self.query_embs, mean=0.0, std=0.02)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入特征 (batch_size, num_tokens, input_dim)
        
        Returns:
            output: 输出特征 (batch_size, num_tokens, output_dim)
        """
        batch_size = x.shape[0]
        
        # 1. 映射到隐藏维度
        x = self.fc_in(x)  # (batch_size, num_tokens, hidden_dim)
        
        # 2. Transformer处理
        # 使用可学习的query embeddings作为decoder输入
        queries = self.query_embs.repeat(batch_size, 1, 1)  # (batch_size, num_tokens, hidden_dim)
        x = self.transformer(x, queries)  # (batch_size, num_tokens, hidden_dim)
        
        # 3. 映射到输出维度
        output = self.fc_out(x)  # (batch_size, num_tokens, output_dim)
        
        return output


if __name__ == "__main__":
    # 测试代码
    print("=" * 70)
    print("测试GILL Mapper")
    print("=" * 70)
    
    # 创建模型
    model = GILLMapper(
        input_dim=384,
        output_dim=384,
        num_tokens=4,
        hidden_dim=512
    )
    
    print(f"\n模型参数:")
    print(f"  - 输入维度: 384")
    print(f"  - 输出维度: 384")
    print(f"  - Token数量: 4")
    print(f"  - 隐藏维度: 512")
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n参数统计:")
    print(f"  - 总参数: {total_params:,}")
    print(f"  - 可训练参数: {trainable_params:,}")
    
    # 测试前向传播
    batch_size = 2
    num_tokens = 4
    input_dim = 384
    
    x = torch.randn(batch_size, num_tokens, input_dim)
    
    print(f"\n测试前向传播:")
    print(f"  - 输入形状: {x.shape}")
    
    with torch.no_grad():
        output = model(x)
    
    print(f"  - 输出形状: {output.shape}")
    
    assert output.shape == (batch_size, num_tokens, 384), f"输出形状错误: {output.shape}"
    
    print("\n" + "=" * 70)
    print("✓ GILL Mapper测试通过!")
    print("=" * 70)

