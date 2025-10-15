#!/usr/bin/env python3
"""
Sub-goal预测训练脚本
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
# from torch.utils.tensorboard import SummaryWriter  # 已使用WANDB，不需要TensorBoard
import argparse
from tqdm import tqdm
import json
from datetime import datetime
import wandb

from subgoal_prediction.models.subgoal_predictor import SubGoalPredictor
from subgoal_prediction.data.dataset import SubGoalDataset, collate_fn


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Train Sub-goal Predictor")
    
    # 数据参数
    parser.add_argument("--data_root", type=str, 
                       default="/mnt/hdd/go_stanford_depth_output",
                       help="数据集根目录")
    parser.add_argument("--k_steps", type=int, default=8,
                       help="Sub-goal时间间隔")
    
    # 模型参数
    parser.add_argument("--llava_model", type=str,
                       default="lmms-lab/llava-onevision-qwen2-7b-ov",
                       help="LLaVA模型路径")
    parser.add_argument("--vit_model", type=str,
                       default="facebook/dinov2-small",
                       help="ViT模型名称 (DINOv2 small: 224x224 -> 384)")
    parser.add_argument("--num_queries", type=int, default=4,
                       help="Attention Pooling的query数量")
    
    # 训练参数
    parser.add_argument("--batch_size", type=int, default=4,
                       help="Batch size")
    parser.add_argument("--num_epochs", type=int, default=50,
                       help="训练轮数")
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="学习率")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                       help="权重衰减")
    parser.add_argument("--grad_accum_steps", type=int, default=4,
                       help="梯度累积步数")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="DataLoader workers")
    
    # 其他参数
    parser.add_argument("--save_dir", type=str, default="./checkpoints",
                       help="模型保存目录")
    parser.add_argument("--log_dir", type=str, default="./logs",
                       help="TensorBoard日志目录")
    parser.add_argument("--save_freq", type=int, default=5,
                       help="保存模型的频率(epoch)")
    parser.add_argument("--eval_freq", type=int, default=1,
                       help="评估的频率(epoch)")
    parser.add_argument("--device", type=str, default="cuda",
                       help="设备")
    parser.add_argument("--seed", type=int, default=42,
                       help="随机种子")
    
    # WANDB参数
    parser.add_argument("--use_wandb", action="store_true",
                       help="使用WANDB记录")
    parser.add_argument("--wandb_project", type=str, default="subgoal-prediction",
                       help="WANDB项目名称")
    parser.add_argument("--wandb_entity", type=str, default=None,
                       help="WANDB实体名称")
    parser.add_argument("--wandb_name", type=str, default=None,
                       help="WANDB运行名称")
    
    return parser.parse_args()


def set_seed(seed):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)


def train_one_epoch(model, dataloader, optimizer, epoch, args):
    """训练一个epoch"""
    model.train()
    
    total_loss = 0.0
    optimizer.zero_grad()
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.num_epochs}")
    
    for step, batch in enumerate(pbar):
        # Forward
        subgoal_pred = model(
            batch['current_obs'],
            batch['goal_img'],
            batch['prompt']
        )
        
        # Compute loss and metrics
        loss, metrics = model.compute_loss(subgoal_pred, batch['subgoal_gt'])
        
        # 梯度累积
        loss = loss / args.grad_accum_steps
        loss.backward()
        
        if (step + 1) % args.grad_accum_steps == 0:
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # 更新参数
            optimizer.step()
            optimizer.zero_grad()
        
        # 记录
        total_loss += loss.item() * args.grad_accum_steps
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item() * args.grad_accum_steps:.4f}',
            'avg_loss': f'{total_loss / (step + 1):.4f}',
            'cos_sim': f'{metrics["cosine_similarity"]:.4f}'
        })
        
        # WANDB
        if args.use_wandb:
            global_step = epoch * len(dataloader) + step
            wandb.log({
                'train/step_loss': loss.item() * args.grad_accum_steps,
                'train/avg_loss': total_loss / (step + 1),
                'train/cosine_similarity': metrics['cosine_similarity'],
                'epoch': epoch,
                'step': global_step
            })
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss


@torch.no_grad()
def evaluate(model, dataloader, epoch, args):
    """评估模型"""
    model.eval()
    
    total_loss = 0.0
    total_cos_sim = 0.0
    
    pbar = tqdm(dataloader, desc=f"Eval Epoch {epoch+1}")
    
    for batch in pbar:
        # Forward
        subgoal_pred = model(
            batch['current_obs'],
            batch['goal_img'],
            batch['prompt']
        )
        
        # Compute loss and metrics
        loss, metrics = model.compute_loss(subgoal_pred, batch['subgoal_gt'])
        
        total_loss += loss.item()
        total_cos_sim += metrics['cosine_similarity']
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'cos_sim': f'{metrics["cosine_similarity"]:.4f}'
        })
    
    avg_loss = total_loss / len(dataloader)
    avg_cos_sim = total_cos_sim / len(dataloader)
    
    # WANDB
    if args.use_wandb:
        wandb.log({
            'val/loss': avg_loss,
            'val/cosine_similarity': avg_cos_sim,
            'epoch': epoch
        })
    
    return avg_loss


def save_checkpoint(model, optimizer, epoch, loss, save_path):
    """保存检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    torch.save(checkpoint, save_path)
    print(f"✓ 保存检查点: {save_path}")


def main():
    args = parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # 保存配置
    config_path = os.path.join(args.save_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    print(f"✓ 配置已保存: {config_path}")
    
    # 初始化WANDB
    if args.use_wandb:
        # 生成运行名称
        if args.wandb_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            args.wandb_name = f"subgoal-pred-{timestamp}"
        
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_name,
            config=vars(args),
            tags=["subgoal-prediction", "llava", "gill", "vit"]
        )
        print(f"✓ WANDB初始化完成: {args.wandb_project}/{args.wandb_name}")
    
    # 创建带时间戳的日志目录（防止覆盖）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir_with_time = os.path.join(args.log_dir, f'run_{timestamp}')
    os.makedirs(log_dir_with_time, exist_ok=True)
    print(f"📁 日志目录: {log_dir_with_time}")
    
    print("=" * 70)
    print("Sub-goal预测训练")
    print("=" * 70)
    
    # 创建数据集
    print("\n1. 加载数据集...")
    train_dataset = SubGoalDataset(
        data_root=args.data_root,
        split="train",
        k_steps=args.k_steps,
        seed=args.seed
    )
    
    val_dataset = SubGoalDataset(
        data_root=args.data_root,
        split="val",
        k_steps=args.k_steps,
        seed=args.seed
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    print(f"✓ 数据集加载完成")
    print(f"  - 训练样本: {len(train_dataset)}")
    print(f"  - 验证样本: {len(val_dataset)}")
    print(f"  - Batch size: {args.batch_size}")
    print(f"  - 等效batch size: {args.batch_size * args.grad_accum_steps}")
    
    # 创建模型
    print("\n2. 初始化模型...")
    model = SubGoalPredictor(
        llava_model_path=args.llava_model,
        vit_model_name=args.vit_model,
        num_queries=args.num_queries,
        device=args.device
    )
    
    # 优化器
    print("\n3. 初始化优化器...")
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.num_epochs
    )
    
    print(f"✓ 优化器: AdamW")
    print(f"  - 学习率: {args.lr}")
    print(f"  - 权重衰减: {args.weight_decay}")
    print(f"  - 调度器: CosineAnnealingLR")
    
    # 训练
    print("\n4. 开始训练...")
    print("=" * 70)
    
    best_val_loss = float('inf')
    
    for epoch in range(args.num_epochs):
        print(f"\nEpoch {epoch+1}/{args.num_epochs}")
        print("-" * 70)
        
        # 训练
        train_loss = train_one_epoch(model, train_loader, optimizer, epoch, args)
        print(f"训练Loss: {train_loss:.4f}")
        
        # 学习率调度
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"学习率: {current_lr:.6f}")
        
        # WANDB记录epoch级别指标
        if args.use_wandb:
            wandb.log({
                'train/epoch_loss': train_loss,
                'train/learning_rate': current_lr,
                'epoch': epoch
            })
        
        # 评估
        if (epoch + 1) % args.eval_freq == 0:
            val_loss = evaluate(model, val_loader, epoch, args)
            print(f"验证Loss: {val_loss:.4f}")
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_path = os.path.join(args.save_dir, 'best_model.pth')
                save_checkpoint(model, optimizer, epoch, val_loss, save_path)
                print(f"✓ 新的最佳模型! Val Loss: {val_loss:.4f}")
                
                # WANDB记录最佳模型
                if args.use_wandb:
                    wandb.log({
                        'best/val_loss': best_val_loss,
                        'best/epoch': epoch
                    })
        
        # 定期保存
        if (epoch + 1) % args.save_freq == 0:
            save_path = os.path.join(args.save_dir, f'checkpoint_epoch_{epoch+1}.pth')
            save_checkpoint(model, optimizer, epoch, train_loss, save_path)
    
    # 保存最终模型
    final_path = os.path.join(args.save_dir, 'final_model.pth')
    save_checkpoint(model, optimizer, args.num_epochs-1, train_loss, final_path)
    
    print("\n" + "=" * 70)
    print("✓ 训练完成!")
    print(f"  - 最佳验证Loss: {best_val_loss:.4f}")
    print(f"  - 模型保存在: {args.save_dir}")
    print("=" * 70)
    
    # 关闭记录器
    if args.use_wandb:
        wandb.finish()
        print("✓ WANDB记录已关闭")


if __name__ == "__main__":
    main()

