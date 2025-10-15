#!/usr/bin/env python3
"""
双图像特征提取器 - 扩展LLaVA支持精确提取两个图像的特征
"""

import torch
import sys
import os

# 添加父目录到路径以导入 llava_feature_extractor
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from llava_feature_extractor import LLaVAFeatureExtractor
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token, process_images


class DualImageFeatureExtractor:
    """
    扩展LLaVA特征提取器，支持双图像输入并精确分离两个图像的特征
    """
    
    def __init__(self, model_path="lmms-lab/llava-onevision-qwen2-7b-ov", device="cuda"):
        """
        初始化双图像特征提取器
        
        Args:
            model_path: LLaVA模型路径
            device: 设备 (cuda/cpu)
        """
        self.extractor = LLaVAFeatureExtractor(model_path=model_path, device=device)
        self.device = device
        
        # 冻结LLaVA模型
        for param in self.extractor.model.parameters():
            param.requires_grad = False
        
        print(f"✓ 双图像特征提取器初始化完成")
        print(f"  - 模型: {model_path}")
        print(f"  - 设备: {device}")
        print(f"  - LLaVA参数已冻结")
    
    def get_dual_image_positions(self, image1, image2, prompt):
        """
        获取双图像在序列中的精确位置
        
        Args:
            image1: 第一张图像 (PIL Image)
            image2: 第二张图像 (PIL Image)
            prompt: 文本提示
        
        Returns:
            dict: 包含两个图像的位置信息
        """
        # 准备prompt
        if DEFAULT_IMAGE_TOKEN not in prompt:
            # 添加两个IMAGE_TOKEN
            prompt = DEFAULT_IMAGE_TOKEN + " " + DEFAULT_IMAGE_TOKEN + "\n" + prompt
        
        # 使用对话模板
        conv = conv_templates["qwen_1_5"].copy()
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], None)
        prompt_formatted = conv.get_prompt()
        
        # Tokenize
        input_ids = tokenizer_image_token(
            prompt_formatted,
            self.extractor.tokenizer,
            IMAGE_TOKEN_INDEX,
            return_tensors='pt'
        ).unsqueeze(0).to(self.device)
        
        # 找到IMAGE_TOKEN的位置
        image_token_mask = (input_ids[0] == IMAGE_TOKEN_INDEX)
        image_token_positions = image_token_mask.nonzero(as_tuple=True)[0].tolist()
        
        if len(image_token_positions) != 2:
            raise ValueError(f"Expected 2 IMAGE_TOKENs, but found {len(image_token_positions)}")
        
        # 处理图像获取视觉token数量
        images = [image1, image2]
        image_tensors = process_images(images, self.extractor.image_processor, self.extractor.model.config)
        
        # 处理维度
        if isinstance(image_tensors, list):
            processed_tensors = []
            for img_tensor in image_tensors:
                if img_tensor.dim() == 4:
                    img_tensor = img_tensor.squeeze(0)
                processed_tensors.append(img_tensor)
            image_tensors = processed_tensors
            image_tensors = [img.to(self.device, dtype=torch.float16) for img in image_tensors]
        else:
            if image_tensors.dim() == 5:
                B, N, C, H, W = image_tensors.shape
                image_tensors = image_tensors.view(B * N, C, H, W)
            image_tensors = image_tensors.to(self.device, dtype=torch.float16)
        
        # 编码图像获取实际的视觉token数量
        with torch.no_grad():
            if isinstance(image_tensors, list):
                concat_images = torch.stack(image_tensors, dim=0)
            else:
                concat_images = image_tensors
            
            vision_features = self.extractor.model.encode_images(concat_images)
            # vision_features: (2, num_visual_tokens, hidden_dim) 或 (num_visual_tokens, hidden_dim)
            
            if vision_features.dim() == 3:
                num_visual_tokens = vision_features.shape[1]
            else:
                num_visual_tokens = vision_features.shape[0]
        
        # 计算两个图像在序列中的位置
        img1_pos = image_token_positions[0]
        img2_pos = image_token_positions[1]
        
        # 第一个IMAGE_TOKEN被替换为num_visual_tokens个视觉token
        img1_start = img1_pos
        img1_end = img1_pos + num_visual_tokens
        
        # 第二个IMAGE_TOKEN的位置需要考虑第一个图像的扩展
        # 原始位置img2_pos，但第一个IMAGE_TOKEN(1个)变成了num_visual_tokens个
        # 所以实际位置需要加上 (num_visual_tokens - 1)
        img2_start = img2_pos + (num_visual_tokens - 1)
        img2_end = img2_start + num_visual_tokens
        
        return {
            'num_visual_tokens': num_visual_tokens,
            'image1_range': (img1_start, img1_end),
            'image2_range': (img2_start, img2_end),
            'original_positions': image_token_positions
        }
    
    def extract_dual_features(self, image1, image2, prompt):
        """
        提取双图像的特征
        
        Args:
            image1: 第一张图像 (PIL Image)
            image2: 第二张图像 (PIL Image)
            prompt: 文本提示
        
        Returns:
            tuple: (image1_features, image2_features)
                - image1_features: (1, num_visual_tokens, 3584)
                - image2_features: (1, num_visual_tokens, 3584)
        """
        # 获取位置信息
        position_info = self.get_dual_image_positions(image1, image2, prompt)
        
        # 提取LLaVA特征
        with torch.no_grad():
            features, _ = self.extractor.extract_features_with_response(
                images=[image1, image2],
                prompts=[prompt],
                remove_last_layer=True,
                max_new_tokens=1  # 不需要生成文本
            )
        
        if features is None:
            raise RuntimeError("Failed to extract features from LLaVA")
        
        # 分离两个图像的特征
        img1_start, img1_end = position_info['image1_range']
        img2_start, img2_end = position_info['image2_range']
        
        image1_features = features[:, img1_start:img1_end, :]
        image2_features = features[:, img2_start:img2_end, :]
        
        return image1_features, image2_features, position_info
    
    def extract_dual_features_batch(self, current_obs_list, goal_img_list, prompt):
        """
        批量提取双图像特征 (完全并行)
        
        Args:
            current_obs_list: List of PIL Images (batch_size)
            goal_img_list: List of PIL Images (batch_size)
            prompt: str (所有样本使用相同的prompt)
        
        Returns:
            tuple: (current_features, goal_features)
                - current_features: (batch_size, num_visual_tokens, 3584)
                - goal_features: (batch_size, num_visual_tokens, 3584)
        """
        batch_size = len(current_obs_list)
        
        # 1. 交错排列图像 (保持每个样本的配对)
        # [cur0, goal0, cur1, goal1, cur2, goal2, ...]
        all_images = []
        for i in range(batch_size):
            all_images.append(current_obs_list[i])
            all_images.append(goal_img_list[i])
        
        # 2. 创建batch的prompts (所有样本使用相同prompt)
        batch_prompts = [prompt] * batch_size
        
        # 3. Batch提取特征
        with torch.no_grad():
            features, _ = self.extractor.extract_features_with_response(
                images=all_images,
                prompts=batch_prompts,
                remove_last_layer=True,
                max_new_tokens=1
            )
        
        if features is None:
            raise RuntimeError("Failed to extract batch features from LLaVA")
        
        # features: (batch_size, total_seq_len, 3584)
        
        # 4. 获取单个样本的位置信息 (用于确定visual token数量)
        position_info = self.get_dual_image_positions(
            current_obs_list[0], 
            goal_img_list[0], 
            prompt
        )
        
        num_visual_tokens = position_info['num_visual_tokens']
        img1_start, img1_end = position_info['image1_range']
        img2_start, img2_end = position_info['image2_range']
        
        # 5. 分离current和goal特征
        # 每个样本的序列结构相同，所以可以直接切片
        current_features = features[:, img1_start:img1_end, :]  # (batch_size, 729, 3584)
        goal_features = features[:, img2_start:img2_end, :]     # (batch_size, 729, 3584)
        
        return current_features, goal_features


if __name__ == "__main__":
    # 测试代码
    from PIL import Image
    import requests
    from io import BytesIO
    
    print("=" * 70)
    print("测试双图像特征提取器")
    print("=" * 70)
    
    # 初始化
    extractor = DualImageFeatureExtractor()
    
    # 加载测试图像
    image_url = "https://llava-vl.github.io/static/images/view.jpg"
    response = requests.get(image_url)
    image1 = Image.open(BytesIO(response.content)).convert('RGB')
    image2 = image1.copy()  # 使用相同图像测试
    
    print(f"\n加载图像:")
    print(f"  - Image 1: {image1.size}")
    print(f"  - Image 2: {image2.size}")
    
    # 提取特征
    prompt = "第一张是当前观察，第二张是目标位置"
    print(f"\n提取特征...")
    
    feat1, feat2, pos_info = extractor.extract_dual_features(image1, image2, prompt)
    
    print(f"\n✓ 特征提取成功!")
    print(f"  - Image 1特征: {feat1.shape}")
    print(f"  - Image 2特征: {feat2.shape}")
    print(f"  - 视觉token数量: {pos_info['num_visual_tokens']}")
    print(f"  - Image 1位置: {pos_info['image1_range']}")
    print(f"  - Image 2位置: {pos_info['image2_range']}")

