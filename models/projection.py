#!/usr/bin/env python3
"""
Linear Projection模块
将LLaVA的特征维度投影到GILL Mapper的输入维度
"""

import torch
import torch.nn as nn


class LinearProjection(nn.Module):
    """
    将高维特征投影到低维空间
    支持简单线性投影或MLP投影
    """
    
    def __init__(self, input_dim=3584, output_dim=768, use_mlp=True, dropout=0.1):
        """
        初始化投影模块
        
        Args:
            input_dim: 输入维度 (LLaVA hidden_dim)
            output_dim: 输出维度 (GILL Mapper input_dim)
            use_mlp: 是否使用MLP (True) 或简单线性层 (False)
            dropout: Dropout比率
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_mlp = use_mlp
        
        if use_mlp:
            # 使用两层MLP with GELU activation
            hidden_dim = (input_dim + output_dim) // 2  # 中间维度
            self.projection = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
                nn.LayerNorm(output_dim)
            )
        else:
            # 简单线性投影
            self.projection = nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.LayerNorm(output_dim)
            )
        
        # 初始化权重
        self._init_weights()
        
        print(f"✓ LinearProjection初始化:")
        print(f"  - 输入维度: {input_dim}")
        print(f"  - 输出维度: {output_dim}")
        print(f"  - 使用MLP: {use_mlp}")
    
    def _init_weights(self):
        """初始化权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: (batch_size, num_tokens, input_dim)
               例如: (B, 4, 3584)
        
        Returns:
            output: (batch_size, num_tokens, output_dim)
                   例如: (B, 4, 768)
        """
        return self.projection(x)


if __name__ == "__main__":
    # 测试代码
    print("=" * 70)
    print("测试Linear Projection")
    print("=" * 70)
    
    # 测试MLP版本
    print("\n1. 测试MLP Projection:")
    mlp_proj = LinearProjection(
        input_dim=3584,
        output_dim=768,
        use_mlp=True
    )
    
    batch_size = 2
    num_tokens = 4
    test_input = torch.randn(batch_size, num_tokens, 3584)
    
    print(f"   输入形状: {test_input.shape}")
    output = mlp_proj(test_input)
    print(f"   输出形状: {output.shape}")
    
    # 测试简单线性版本
    print("\n2. 测试Linear Projection:")
    linear_proj = LinearProjection(
        input_dim=3584,
        output_dim=768,
        use_mlp=False
    )
    
    output = linear_proj(test_input)
    print(f"   输入形状: {test_input.shape}")
    print(f"   输出形状: {output.shape}")
    
    # 参数统计
    mlp_params = sum(p.numel() for p in mlp_proj.parameters())
    linear_params = sum(p.numel() for p in linear_proj.parameters())
    
    print(f"\n参数统计:")
    print(f"  - MLP Projection: {mlp_params:,} 参数")
    print(f"  - Linear Projection: {linear_params:,} 参数")
    
    print(f"\n✓ 测试通过!")

