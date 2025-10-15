#!/usr/bin/env python3
"""
Sub-goal预测数据集
从go_stanford_depth_output加载轨迹数据
"""

import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import pickle


class SubGoalDataset(Dataset):
    """
    Sub-goal预测数据集
    
    每个样本包含:
    - current_obs: 当前时刻t的RGB观察
    - goal_img: 最终目标 (时刻T, 通常是最后一帧)
    - subgoal_gt: t+8时刻的sub-goal (Ground Truth)
    - prompt: 文本提示
    """
    
    def __init__(
        self,
        data_root="/mnt/hdd/go_stanford_depth_output",
        split="train",
        k_steps=8,
        prompt_template="The first image shows the current observation, and the second image shows the goal location. Imagine what the sub-goal would look like 1 meter ahead.",
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42
    ):
        """
        初始化数据集
        
        Args:
            data_root: 数据集根目录
            split: 'train', 'val', 或 'test'
            k_steps: sub-goal的时间间隔 (默认8步)
            prompt_template: 文本提示模板
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            seed: 随机种子
        """
        self.data_root = data_root
        self.split = split
        self.k_steps = k_steps
        self.prompt_template = prompt_template
        
        # 设置随机种子
        random.seed(seed)
        
        # 获取所有场景
        all_scenes = sorted([
            d for d in os.listdir(data_root)
            if os.path.isdir(os.path.join(data_root, d))
        ])
        
        print(f"发现 {len(all_scenes)} 个场景")
        
        # 按场景划分数据集
        random.shuffle(all_scenes)
        n = len(all_scenes)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        if split == "train":
            self.scenes = all_scenes[:train_end]
        elif split == "val":
            self.scenes = all_scenes[train_end:val_end]
        elif split == "test":
            self.scenes = all_scenes[val_end:]
        else:
            raise ValueError(f"Invalid split: {split}")
        
        print(f"{split.upper()} 集: {len(self.scenes)} 个场景")
        
        # 构建样本列表
        self.samples = []
        self._build_samples()
        
        print(f"✓ {split.upper()} 数据集初始化完成")
        print(f"  - 场景数: {len(self.scenes)}")
        print(f"  - 样本数: {len(self.samples)}")
        print(f"  - K步: {k_steps}")
    
    def _build_samples(self):
        """构建样本列表"""
        for scene in self.scenes:
            scene_path = os.path.join(self.data_root, scene)
            
            # 统计帧数
            jpg_files = [f for f in os.listdir(scene_path) if f.endswith('.jpg')]
            num_frames = len(jpg_files)
            
            # 过滤太短的episode (至少需要k_steps+1帧)
            if num_frames < self.k_steps + 1:
                continue
            
            # 生成样本
            # t可以从0到num_frames-k_steps-1
            for t in range(num_frames - self.k_steps):
                self.samples.append({
                    'scene': scene,
                    'current_idx': t,
                    'goal_idx': num_frames - 1,  # 最后一帧作为goal
                    'subgoal_idx': t + self.k_steps
                })
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        获取一个样本
        
        Returns:
            dict: {
                'current_obs': PIL Image,
                'goal_img': PIL Image,
                'subgoal_gt': PIL Image,
                'prompt': str,
                'scene': str,
                'indices': dict
            }
        """
        sample = self.samples[idx]
        scene_path = os.path.join(self.data_root, sample['scene'])
        
        # 加载图像
        current_obs = Image.open(
            os.path.join(scene_path, f"{sample['current_idx']}.jpg")
        ).convert('RGB')
        
        goal_img = Image.open(
            os.path.join(scene_path, f"{sample['goal_idx']}.jpg")
        ).convert('RGB')
        
        subgoal_gt = Image.open(
            os.path.join(scene_path, f"{sample['subgoal_idx']}.jpg")
        ).convert('RGB')
        
        return {
            'current_obs': current_obs,
            'goal_img': goal_img,
            'subgoal_gt': subgoal_gt,
            'prompt': self.prompt_template,
            'scene': sample['scene'],
            'indices': {
                'current': sample['current_idx'],
                'goal': sample['goal_idx'],
                'subgoal': sample['subgoal_idx']
            }
        }


def collate_fn(batch):
    """
    自定义collate函数
    由于PIL Image不能直接batch，保持为list
    """
    return {
        'current_obs': [item['current_obs'] for item in batch],
        'goal_img': [item['goal_img'] for item in batch],
        'subgoal_gt': [item['subgoal_gt'] for item in batch],
        'prompt': [item['prompt'] for item in batch],
        'scene': [item['scene'] for item in batch],
        'indices': [item['indices'] for item in batch]
    }


if __name__ == "__main__":
    # 测试代码
    print("=" * 70)
    print("测试SubGoalDataset")
    print("=" * 70)
    
    # 创建数据集
    train_dataset = SubGoalDataset(split="train")
    val_dataset = SubGoalDataset(split="val")
    test_dataset = SubGoalDataset(split="test")
    
    print(f"\n数据集统计:")
    print(f"  - 训练集: {len(train_dataset)} 样本")
    print(f"  - 验证集: {len(val_dataset)} 样本")
    print(f"  - 测试集: {len(test_dataset)} 样本")
    
    # 测试获取样本
    print(f"\n测试获取样本:")
    sample = train_dataset[0]
    print(f"  - current_obs: {sample['current_obs'].size}")
    print(f"  - goal_img: {sample['goal_img'].size}")
    print(f"  - subgoal_gt: {sample['subgoal_gt'].size}")
    print(f"  - prompt: {sample['prompt'][:50]}...")
    print(f"  - scene: {sample['scene']}")
    print(f"  - indices: {sample['indices']}")
    
    # 测试DataLoader
    from torch.utils.data import DataLoader
    
    dataloader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    print(f"\n测试DataLoader:")
    batch = next(iter(dataloader))
    print(f"  - Batch size: {len(batch['current_obs'])}")
    print(f"  - current_obs[0]: {batch['current_obs'][0].size}")
    print(f"  - goal_img[0]: {batch['goal_img'][0].size}")
    
    print(f"\n✓ 测试通过!")

