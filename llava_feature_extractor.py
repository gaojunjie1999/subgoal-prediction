"""
LLaVA-OneVision 特征提取器
去除最后一层用于下游任务
"""

import torch
import torch.nn as nn
from typing import Optional, List, Union
import sys
import os

# 添加 LLaVA-NeXT 到路径
# 支持两种路径: subgoal_prediction/LLaVA-NeXT 或 ../LLaVA-NeXT
llava_next_path = os.path.join(os.path.dirname(__file__), 'LLaVA-NeXT')
if not os.path.exists(llava_next_path):
    llava_next_path = os.path.join(os.path.dirname(__file__), '..', 'LLaVA-NeXT')
sys.path.insert(0, llava_next_path)

try:
    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
    from llava.conversation import conv_templates
except ImportError:
    print("警告: LLaVA-NeXT 未安装，请先运行 setup.sh")


class LLaVAFeatureExtractor(nn.Module):
    """
    LLaVA-OneVision 特征提取器
    去除最后一层分类头，用于提取中间特征
    """
    
    def __init__(
        self, 
        model_path: str = "lmms-lab/llava-onevision-qwen2-7b-ov",
        model_base: Optional[str] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        load_8bit: bool = False,
        load_4bit: bool = False,
    ):
        """
        初始化特征提取器
        
        Args:
            model_path: 模型路径或 HuggingFace 模型 ID
            model_base: 基础模型路径（可选）
            device: 设备 (cuda/cpu)
            load_8bit: 是否使用 8-bit 量化
            load_4bit: 是否使用 4-bit 量化
        """
        super().__init__()
        
        # 对于量化模型，确保使用单一GPU设备
        if load_4bit or load_8bit:
            if "cuda" in device and ":" not in device:
                self.device = "cuda:0"  # 明确指定 GPU 0
            else:
                self.device = device
        else:
            self.device = device
        self.model_path = model_path
        
        print(f"加载模型: {model_path}")
        print(f"设备: {self.device}")
        print(f"量化配置: 4-bit={load_4bit}, 8-bit={load_8bit}")
        
        # 检查是否安装了 flash-attn
        try:
            import flash_attn
            use_flash_attention = torch.cuda.is_available()
            print("✓ Flash Attention 2 可用")
        except ImportError:
            use_flash_attention = False
            print("⚠ Flash Attention 2 未安装，使用标准注意力机制")
        
        # 加载预训练模型
        # 修复量化参数冲突：LLaVA-NeXT内部会同时设置load_in_4bit和quantization_config
        # 我们需要让LLaVA-NeXT处理量化，而不是传递冲突的参数
        try:
            tokenizer, model, image_processor, max_length = load_pretrained_model(
                model_path=model_path,
                model_base=model_base,
                model_name=get_model_name_from_path(model_path),
                device_map=device,
                attn_implementation="flash_attention_2" if use_flash_attention else None,
                load_8bit=load_8bit,
                load_4bit=load_4bit,
            )
        except ImportError as e:
            if "flash_attn" in str(e):
                # Flash Attention 导入失败，使用标准注意力
                print(f"警告: Flash Attention 导入失败，使用标准注意力机制: {e}")
                tokenizer, model, image_processor, max_length = load_pretrained_model(
                    model_path=model_path,
                    model_base=model_base,
                    model_name=get_model_name_from_path(model_path),
                    device_map=device,
                    attn_implementation=None,
                    load_8bit=load_8bit,
                    load_4bit=load_4bit,
                )
            else:
                raise
        
        self.model = model
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_length = max_length
        
        # 保存原始的 lm_head（最后一层）
        self.original_lm_head = self.model.lm_head
        
        # 检查实际使用的量化状态
        self._check_quantization_status()
        
        print("模型加载完成！")
    
    def _check_quantization_status(self):
        """检查实际使用的量化状态"""
        print("\n🔍 量化状态检查:")
        
        # 检查模型配置
        if hasattr(self.model.config, 'quantization_config'):
            quant_config = self.model.config.quantization_config
            print(f"  📊 模型量化配置: {quant_config}")
        else:
            print("  📊 模型量化配置: 无量化配置")
        
        # 检查参数数据类型
        param_dtypes = set()
        param_shapes = []
        for name, param in self.model.named_parameters():
            if param.numel() > 1000:  # 只检查大参数
                param_dtypes.add(str(param.dtype))
                param_shapes.append((name, param.dtype, param.shape))
                if len(param_shapes) >= 3:  # 只检查前3个参数
                    break
        
        print(f"  📊 参数数据类型: {list(param_dtypes)}")
        
        # 检查是否有量化相关的模块
        has_quantized_modules = False
        for name, module in self.model.named_modules():
            if 'quant' in name.lower() or 'int' in str(type(module)).lower():
                has_quantized_modules = True
                print(f"  📊 发现量化模块: {name} - {type(module)}")
                break
        
        if not has_quantized_modules:
            print("  📊 量化模块: 未发现量化模块")
        
        # 检查模型类型
        model_type = type(self.model).__name__
        print(f"  📊 模型类型: {model_type}")
        
        # 总结量化状态
        if 'int' in str(param_dtypes) or has_quantized_modules:
            print("  ✅ 量化状态: 已启用量化")
        else:
            print("  ⚠️  量化状态: 未启用量化 (使用 bfloat16/float16)")
    
    def extract_features(
        self, 
        images: Union[torch.Tensor, List],
        prompts: Optional[List[str]] = None,
        remove_last_layer: bool = True
    ) -> torch.Tensor:
        """
        提取特征
        
        Args:
            images: 输入图像（PIL Image 列表或 tensor）
            prompts: 文本提示（可选）
            remove_last_layer: 是否去除最后一层
            
        Returns:
            特征张量
        """
        if prompts is None:
            prompts = ["Describe this image in detail."] * len(images) if isinstance(images, list) else ["Describe this image in detail."]
        
        # 处理图像
        if not isinstance(images, torch.Tensor):
            image_tensors = process_images(images, self.image_processor, self.model.config)
            image_tensors = [img.to(self.device, dtype=torch.float16) for img in image_tensors]
        else:
            image_tensors = images
        
        # 准备输入
        input_ids_list = []
        for prompt in prompts:
            # 添加图像标记
            if DEFAULT_IMAGE_TOKEN not in prompt:
                prompt = DEFAULT_IMAGE_TOKEN + "\n" + prompt
            
            # 使用对话模板
            conv = conv_templates["qwen_1_5"].copy()
            conv.append_message(conv.roles[0], prompt)
            conv.append_message(conv.roles[1], None)
            prompt_formatted = conv.get_prompt()
            
            # Tokenize
            input_ids = tokenizer_image_token(
                prompt_formatted, 
                self.tokenizer, 
                IMAGE_TOKEN_INDEX, 
                return_tensors='pt'
            ).unsqueeze(0).to(self.device)
            
            input_ids_list.append(input_ids)
        
        # 前向传播
        with torch.no_grad():
            if remove_last_layer:
                # 获取隐藏状态（去除最后一层）
                outputs = self.model.model(
                    input_ids=input_ids_list[0],
                    images=image_tensors,
                    output_hidden_states=True,
                    return_dict=True
                )
                # 返回最后一个隐藏层的特征
                features = outputs.hidden_states[-1]
            else:
                # 完整前向传播
                outputs = self.model(
                    input_ids=input_ids_list[0],
                    images=image_tensors,
                    output_hidden_states=True,
                    return_dict=True
                )
                features = outputs.hidden_states[-1]
        
        return features
    
    def extract_features_with_response(
        self, 
        images: Union[torch.Tensor, List],
        prompts: Optional[List[str]] = None,
        remove_last_layer: bool = True,
        max_new_tokens: int = 512
    ) -> tuple:
        """
        提取特征并生成自然语言回答
        
        Args:
            images: 输入图像（PIL Image 列表或 tensor）
            prompts: 文本提示（可选）
            remove_last_layer: 是否去除最后一层
            max_new_tokens: 最大生成token数
            
        Returns:
            tuple: (特征张量, 自然语言回答)
        """
        if prompts is None:
            prompts = ["Describe this image in detail."] * len(images) if isinstance(images, list) else ["Describe this image in detail."]
        
        # 处理图像
        if not isinstance(images, torch.Tensor):
            image_tensors = process_images(images, self.image_processor, self.model.config)
            if isinstance(image_tensors, list):
                image_tensors = [img.to(self.device, dtype=torch.float16) for img in image_tensors]
            else:
                image_tensors = image_tensors.to(self.device, dtype=torch.float16)
        else:
            image_tensors = images
        
        # 获取图像尺寸信息
        if isinstance(images, list):
            image_sizes = [img.size for img in images]
        else:
            image_sizes = [images.size] if hasattr(images, 'size') else None
        
        # 准备输入
        input_ids_list = []
        for prompt in prompts:
            # 添加图像标记
            if DEFAULT_IMAGE_TOKEN not in prompt:
                prompt = DEFAULT_IMAGE_TOKEN + "\n" + prompt
            
            # 使用对话模板
            conv = conv_templates["qwen_1_5"].copy()
            conv.append_message(conv.roles[0], prompt)
            conv.append_message(conv.roles[1], None)
            prompt_formatted = conv.get_prompt()
            
            # Tokenize
            input_ids = tokenizer_image_token(
                prompt_formatted, 
                self.tokenizer, 
                IMAGE_TOKEN_INDEX, 
                return_tensors='pt'
            ).unsqueeze(0).to(self.device)
            
            input_ids_list.append(input_ids)
        
        # 前向传播 - 获取特征
        with torch.no_grad():
            try:
                # 使用完整的模型进行前向传播
                outputs = self.model(
                    input_ids=input_ids_list[0],
                    images=image_tensors,
                    image_sizes=image_sizes,
                    output_hidden_states=True,
                    return_dict=True
                )
                
                if remove_last_layer:
                    # 获取隐藏状态（去除最后一层）
                    features = outputs.hidden_states[-1]
                else:
                    # 使用完整的输出
                    features = outputs.logits
            except RuntimeError as e:
                # 如果forward失败，返回None并在后续生成中处理
                if "size of tensor" in str(e):
                    print(f'[Warning] Forward pass failed with tensor size mismatch, will skip feature extraction')
                    features = None
                else:
                    raise
        
        # 生成自然语言回答
        with torch.no_grad():
            try:
                # 使用完整的模型生成回答
                generation_outputs = self.model.generate(
                    input_ids_list[0],
                    images=image_tensors,
                    image_sizes=image_sizes,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                    use_cache=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            except RuntimeError as e:
                # 如果生成也失败，抛出更清晰的错误
                if "size of tensor" in str(e):
                    raise RuntimeError(f"Model generation failed with tensor size mismatch. This may be due to tokenization issues with the prompt: '{prompts[0][:50]}...'") from e
                else:
                    raise
            
            # 解码生成的回答
            input_token_len = input_ids_list[0].shape[1]
            generated_len = generation_outputs.shape[1]
            
            # 安全处理：确保生成长度足够
            if generated_len >= input_token_len:
                # 检查输入输出的匹配度
                min_len = min(input_token_len, generated_len)
                n_diff_input_output = (input_ids_list[0][:, :min_len] != generation_outputs[:, :min_len]).sum().item()
                if n_diff_input_output > 0:
                    print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
                
                outputs_token = generation_outputs[:, input_token_len:]
            else:
                # 如果生成长度小于输入长度，直接使用全部生成
                print(f'[Warning] Generated length ({generated_len}) < input length ({input_token_len})')
                outputs_token = generation_outputs
            
            response = self.tokenizer.batch_decode(outputs_token, skip_special_tokens=True)[0]
            response = response.strip()
        
        return features, response
    
    def extract_visual_features(
        self, 
        images: Union[torch.Tensor, List],
        return_pooled: bool = True
    ) -> torch.Tensor:
        """
        仅提取视觉特征（不包含语言模型）
        
        Args:
            images: 输入图像
            return_pooled: 是否返回池化后的特征
            
        Returns:
            视觉特征张量
        """
        # 处理图像
        if not isinstance(images, torch.Tensor):
            image_tensors = process_images(images, self.image_processor, self.model.config)
            # 确保图像张量是正确的维度
            if isinstance(image_tensors, list):
                # 如果返回的是列表，需要堆叠成批次
                if len(image_tensors) > 0:
                    # 检查每个张量的维度
                    for i, img_tensor in enumerate(image_tensors):
                        if img_tensor.dim() == 4:  # [1, C, H, W] -> [C, H, W]
                            image_tensors[i] = img_tensor.squeeze(0)
                    # 堆叠成批次 [B, C, H, W]
                    image_tensors = torch.stack(image_tensors, dim=0)
                else:
                    raise ValueError("图像处理结果为空")
            # 确保张量维度正确 [B, C, H, W]
            if image_tensors.dim() == 5:  # [B, N, C, H, W] -> [B*N, C, H, W]
                B, N, C, H, W = image_tensors.shape
                image_tensors = image_tensors.view(B * N, C, H, W)
            elif image_tensors.dim() == 4 and image_tensors.shape[0] == 1:
                # [1, C, H, W] 保持不变
                pass
            elif image_tensors.dim() == 3:  # [C, H, W] -> [1, C, H, W]
                image_tensors = image_tensors.unsqueeze(0)
            
            image_tensors = image_tensors.to(self.device, dtype=torch.float16)
        else:
            image_tensors = images
        
        with torch.no_grad():
            # 通过视觉编码器
            if hasattr(self.model, 'get_vision_tower'):
                vision_tower = self.model.get_vision_tower()
                # 直接传递处理后的图像张量
                visual_features = vision_tower(image_tensors)
            else:
                raise AttributeError("模型没有视觉编码器")
            
            if return_pooled and visual_features.dim() > 2:
                # 池化到固定维度
                visual_features = visual_features.mean(dim=1)
        
        return visual_features
    
    def forward(self, images, prompts=None, extract_layer=-2):
        """
        前向传播
        
        Args:
            images: 输入图像
            prompts: 文本提示
            extract_layer: 提取哪一层的特征（-1 表示最后一层，-2 表示倒数第二层）
        
        Returns:
            特征张量
        """
        return self.extract_features(
            images, 
            prompts, 
            remove_last_layer=(extract_layer != -1)
        )
    
    def get_feature_dim(self) -> int:
        """获取特征维度"""
        return self.model.config.hidden_size
    
    def save_results(self, features, response, prompt, image_path=None, save_path="results.pt"):
        """
        保存特征和回答结果
        
        Args:
            features: 提取的特征张量
            response: 自然语言回答
            prompt: 使用的提示词
            image_path: 图像路径（可选）
            save_path: 保存路径
        """
        import torch
        from datetime import datetime
        
        # 准备保存的数据
        save_data = {
            'features': features.cpu() if torch.is_tensor(features) else features,
            'response': response,
            'prompt': prompt,
            'image_path': image_path,
            'model_path': self.model_path,
            'feature_dim': self.get_feature_dim(),
            'timestamp': datetime.now().isoformat(),
            'device': str(self.device)
        }
        
        # 保存到文件
        torch.save(save_data, save_path)
        print(f"结果已保存到: {save_path}")
        
        # 同时保存为文本文件（便于查看）
        txt_path = save_path.replace('.pt', '.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"=== LLaVA-OneVision 处理结果 ===\n")
            f.write(f"时间: {save_data['timestamp']}\n")
            f.write(f"模型: {save_data['model_path']}\n")
            f.write(f"设备: {save_data['device']}\n")
            f.write(f"图像路径: {image_path or 'N/A'}\n")
            f.write(f"特征维度: {save_data['feature_dim']}\n")
            f.write(f"特征形状: {features.shape if torch.is_tensor(features) else 'N/A'}\n")
            f.write(f"\n=== 提示词 ===\n{prompt}\n")
            f.write(f"\n=== 模型回答 ===\n{response}\n")
        
        print(f"文本结果已保存到: {txt_path}")
        
        return save_path, txt_path


class DownstreamAdapter(nn.Module):
    """
    下游任务适配器
    在提取的特征上添加自定义层用于下游任务
    """
    
    def __init__(
        self, 
        feature_extractor: LLaVAFeatureExtractor,
        num_classes: int = 1000,
        hidden_dims: List[int] = [2048, 1024],
        dropout: float = 0.1
    ):
        """
        Args:
            feature_extractor: 特征提取器
            num_classes: 分类任务的类别数
            hidden_dims: 隐藏层维度列表
            dropout: Dropout 比率
        """
        super().__init__()
        
        self.feature_extractor = feature_extractor
        
        # 构建分类头
        input_dim = feature_extractor.get_feature_dim()
        layers = []
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim
        
        # 最后的分类层
        layers.append(nn.Linear(input_dim, num_classes))
        
        self.classifier = nn.Sequential(*layers)
    
    def forward(self, images, prompts=None):
        """
        前向传播
        
        Args:
            images: 输入图像
            prompts: 文本提示（可选）
        
        Returns:
            分类 logits
        """
        # 提取特征（冻结特征提取器）
        with torch.no_grad():
            features = self.feature_extractor.extract_visual_features(images, return_pooled=True)
        
        # 通过分类头
        logits = self.classifier(features)
        
        return logits


if __name__ == "__main__":
    # 测试代码
    print("初始化 LLaVA-OneVision 特征提取器...")
    
    extractor = LLaVAFeatureExtractor(
        model_path="lmms-lab/llava-onevision-qwen2-7b-ov",
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    print(f"特征维度: {extractor.get_feature_dim()}")
    print("特征提取器初始化成功！")

