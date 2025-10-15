#!/usr/bin/env python3
"""
特征聚合模块
用于将多个token聚合为单个特征向量
"""

import torch
import torch.nn as nn


class MLPAggregator(nn.Module):
    """
    MLP聚合器
    
    将(batch, num_tokens, dim)聚合为(batch, output_dim)
    使用简单的MLP结构，比GILL Mapper轻量得多
    """
    
    def __init__(
        self,
        input_dim=384,
        num_tokens=4,
        hidden_dim=512,
        output_dim=384,
        dropout=0.1
    ):
        """
        初始化MLP聚合器
        
        Args:
            input_dim: 输入特征维度
            num_tokens: 输入token数量
            hidden_dim: 隐藏层维度
            output_dim: 输出特征维度
            dropout: Dropout比例
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.num_tokens = num_tokens
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # 方案1: Flatten + MLP
        flatten_dim = num_tokens * input_dim
        
        self.mlp = nn.Sequential(
            # Flatten后的第一层
            nn.Linear(flatten_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            
            # 第二层
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim // 2),
            nn.Dropout(dropout),
            
            # 输出层
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        # 初始化权重
        self._init_weights()
    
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
            x: 输入特征 (batch_size, num_tokens, input_dim)
        
        Returns:
            output: 输出特征 (batch_size, output_dim)
        """
        batch_size = x.shape[0]
        
        # Flatten: (batch, num_tokens, input_dim) -> (batch, num_tokens * input_dim)
        x = x.view(batch_size, -1)
        
        # MLP
        output = self.mlp(x)  # (batch, output_dim)
        
        return output


class SimpleMeanPooling(nn.Module):
    """
    简单的Mean Pooling + MLP
    
    先对tokens做mean pooling，再通过小MLP
    """
    
    def __init__(
        self,
        input_dim=384,
        hidden_dim=512,
        output_dim=384,
        dropout=0.1
    ):
        """
        初始化SimpleMeanPooling
        
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            output_dim: 输出特征维度
            dropout: Dropout比例
        """
        super().__init__()
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, output_dim)
        )
        
        # 初始化权重
        self._init_weights()
    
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
            x: 输入特征 (batch_size, num_tokens, input_dim)
        
        Returns:
            output: 输出特征 (batch_size, output_dim)
        """
        # Mean pooling
        x = x.mean(dim=1)  # (batch, input_dim)
        
        # MLP
        output = self.mlp(x)  # (batch, output_dim)
        
        return output


if __name__ == "__main__":
    # 测试代码
    print("=" * 70)
    print("测试特征聚合模块")
    print("=" * 70)
    
    batch_size = 2
    num_tokens = 4
    input_dim = 384
    output_dim = 384
    
    x = torch.randn(batch_size, num_tokens, input_dim)
    
    # 测试MLPAggregator
    print("\n1. MLPAggregator:")
    model1 = MLPAggregator(
        input_dim=input_dim,
        num_tokens=num_tokens,
        output_dim=output_dim
    )
    
    total_params = sum(p.numel() for p in model1.parameters())
    print(f"   参数量: {total_params:,}")
    
    with torch.no_grad():
        output1 = model1(x)
    print(f"   输入: {x.shape}")
    print(f"   输出: {output1.shape}")
    assert output1.shape == (batch_size, output_dim)
    print("   ✓ 测试通过!")
    
    # 测试SimpleMeanPooling
    print("\n2. SimpleMeanPooling:")
    model2 = SimpleMeanPooling(
        input_dim=input_dim,
        output_dim=output_dim
    )
    
    total_params = sum(p.numel() for p in model2.parameters())
    print(f"   参数量: {total_params:,}")
    
    with torch.no_grad():
        output2 = model2(x)
    print(f"   输入: {x.shape}")
    print(f"   输出: {output2.shape}")
    assert output2.shape == (batch_size, output_dim)
    print("   ✓ 测试通过!")
    
    print("\n" + "=" * 70)
    print("✓ 所有测试通过!")
    print("=" * 70)

