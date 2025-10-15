#!/usr/bin/env python3
"""
Sub-goal预测主模型
整合所有模块: LLaVA + Attention Pooling + Projection + GILL Mapper + ViT
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoImageProcessor

from subgoal_prediction.models.feature_extractor import DualImageFeatureExtractor
from subgoal_prediction.models.attention_pooling import LearnableAttentionPooling
from subgoal_prediction.models.projection import LinearProjection
from subgoal_prediction.models.aggregator import SimpleMeanPooling  # 替换GILL Mapper


class SubGoalPredictor(nn.Module):
    """
    Sub-goal预测模型
    
    架构:
    LLaVA (冻结) → Attention Pooling → Projection → GILL Mapper → 输出
                                                                    ↓
                                                            MSE Loss with ViT
    """
    
    def __init__(
        self,
        llava_model_path="lmms-lab/llava-onevision-qwen2-7b-ov",
        vit_model_name="facebook/dinov2-small",
        num_queries=4,
        device="cuda"
    ):
        """
        初始化Sub-goal预测模型
        
        Args:
            llava_model_path: LLaVA模型路径
            vit_model_name: ViT模型名称
            num_queries: Attention Pooling的query数量
            device: 设备
        """
        super().__init__()
        
        self.device = device
        self.num_queries = num_queries
        
        print("=" * 70)
        print("初始化SubGoalPredictor")
        print("=" * 70)
        
        # 1. LLaVA特征提取器 (冻结)
        print("\n1. 初始化LLaVA特征提取器...")
        self.feature_extractor = DualImageFeatureExtractor(
            model_path=llava_model_path,
            device=device
        )
        
        # 2. Learnable Attention Pooling (可训练)
        print("\n2. 初始化Attention Pooling...")
        self.attention_pooling = LearnableAttentionPooling(
            input_dim=3584,  # LLaVA hidden_dim
            num_queries=num_queries,
            num_heads=8,
            dropout=0.1
        )
        
        # 3. Linear Projection (可训练)
        print("\n3. 初始化Linear Projection...")
        self.projection = LinearProjection(
            input_dim=3584,
            output_dim=384,  # GILL Mapper input_dim (DINOv2 small = 384)
            use_mlp=True,
            dropout=0.1
        )
        
        # 4. MLP Aggregator (从头训练，替代GILL Mapper)
        print("\n4. 初始化MLP Aggregator...")
        self.aggregator = SimpleMeanPooling(
            input_dim=384,
            hidden_dim=512,
            output_dim=384,  # 与DINOv2 small一致 (384维)
            dropout=0.1
        )
        
        # 5. DINOv2 ViT-Small for GT特征提取 (冻结)
        print("\n5. 初始化DINOv2 ViT-Small...")
        self.vit_processor = AutoImageProcessor.from_pretrained(vit_model_name)
        self.vit_model = AutoModel.from_pretrained(vit_model_name)
        self.vit_model.to(device)
        
        # 冻结ViT
        for param in self.vit_model.parameters():
            param.requires_grad = False
        
        print(f"✓ DINOv2 ViT-Small加载完成 (冻结, 输出维度: 384)")
        
        # 移动可训练模块到设备
        self.attention_pooling.to(device)
        self.projection.to(device)
        self.aggregator.to(device)
        
        # 统计参数
        self._print_parameter_stats()
        
        print("\n" + "=" * 70)
        print("✓ SubGoalPredictor初始化完成!")
        print("=" * 70)
    
    def _print_parameter_stats(self):
        """打印参数统计"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print(f"\n📊 参数统计:")
        print(f"  - 总参数: {total_params:,}")
        print(f"  - 可训练参数: {trainable_params:,}")
        print(f"  - 冻结参数: {total_params - trainable_params:,}")
        print(f"  - 可训练比例: {trainable_params/total_params*100:.2f}%")
    
    def forward(self, current_obs_list, goal_img_list, prompt_list):
        """
        前向传播
        
        Args:
            current_obs_list: List of PIL Images (batch)
            goal_img_list: List of PIL Images (batch)
            prompt_list: List of str (batch)
        
        Returns:
            subgoal_pred: (batch_size, 384) 预测的sub-goal特征
        """
        batch_size = len(current_obs_list)
        
        # ========== 完全并行处理 ==========
        
        # 1. LLaVA特征提取 (Batch并行，冻结)
        with torch.no_grad():
            # 假设所有样本使用相同的prompt
            prompt = prompt_list[0]
            
            # Batch提取特征 (完全并行)
            current_features, goal_features = self.feature_extractor.extract_dual_features_batch(
                current_obs_list,
                goal_img_list,
                prompt
            )
            # current_features: (batch_size, 729, 3584)
            # goal_features: (batch_size, 729, 3584)
            
            # 拼接current和goal特征
            concat_features = torch.cat([current_features, goal_features], dim=1)
            # concat_features: (batch_size, 1458, 3584)
            
            # 转换为float32以匹配可训练模块的dtype
            concat_features = concat_features.float()
        
        # 2. Attention Pooling (可训练，Batch并行)
        pooled, _ = self.attention_pooling(concat_features)
        # pooled: (batch_size, num_queries, 3584)
        
        # 3. Linear Projection (可训练，Batch并行)
        projected = self.projection(pooled)
        # projected: (batch_size, num_queries, 384)
        
        # 4. MLP Aggregator (可训练，Batch并行)
        subgoal_pred = self.aggregator(projected)
        # subgoal_pred: (batch_size, 384)
        
        return subgoal_pred
    
    def extract_gt_features(self, subgoal_gt_list):
        """
        提取Ground Truth的sub-goal特征
        
        Args:
            subgoal_gt_list: List of PIL Images (batch)
        
        Returns:
            gt_features: (batch_size, 384)
        """
        with torch.no_grad():
            # 使用DINOv2 processor处理图像
            inputs = self.vit_processor(
                images=subgoal_gt_list,
                return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # DINOv2 forward
            outputs = self.vit_model(**inputs)
            
            # 提取pooler_output (等价于CLS token)
            gt_features = outputs.pooler_output  # (batch_size, 384)
        
        return gt_features
    
    def compute_loss(self, subgoal_pred, subgoal_gt_list):
        """
        计算MSE Loss和Cosine Similarity
        
        Args:
            subgoal_pred: (batch_size, 384) 预测的特征
            subgoal_gt_list: List of PIL Images (batch)
        
        Returns:
            loss: MSE Loss
            metrics: dict with cosine_similarity
        """
        # 提取GT特征
        gt_features = self.extract_gt_features(subgoal_gt_list)
        
        # L2 Normalization (推荐用于特征匹配任务)
        subgoal_pred_norm = F.normalize(subgoal_pred, p=2, dim=-1)
        gt_features_norm = F.normalize(gt_features, p=2, dim=-1)
        
        # MSE Loss on normalized features
        loss = F.mse_loss(subgoal_pred_norm, gt_features_norm)
        
        # Cosine Similarity (用于监控训练效果)
        # 注意: 对于L2归一化的向量，cosine_sim = dot product
        # 所以直接用点积更清晰
        cos_sim = (subgoal_pred_norm * gt_features_norm).sum(dim=-1).mean()
        
        metrics = {
            'cosine_similarity': cos_sim.item()
        }
        
        return loss, metrics


if __name__ == "__main__":
    # 测试代码
    from PIL import Image
    import requests
    from io import BytesIO
    
    print("=" * 70)
    print("测试SubGoalPredictor")
    print("=" * 70)
    
    # 创建模型
    model = SubGoalPredictor(device="cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载测试图像
    image_url = "https://llava-vl.github.io/static/images/view.jpg"
    response = requests.get(image_url)
    test_image = Image.open(BytesIO(response.content)).convert('RGB')
    
    # 创建测试batch
    current_obs_list = [test_image, test_image]
    goal_img_list = [test_image, test_image]
    subgoal_gt_list = [test_image, test_image]
    prompt_list = ["第一张是当前观察，第二张是目标位置"] * 2
    
    print(f"\n测试前向传播...")
    
    # Forward
    subgoal_pred = model(current_obs_list, goal_img_list, prompt_list)
    print(f"✓ 预测特征形状: {subgoal_pred.shape}")
    
    # Compute loss
    loss = model.compute_loss(subgoal_pred, subgoal_gt_list)
    print(f"✓ Loss: {loss.item():.4f}")
    
    print(f"\n✓ 测试通过!")

