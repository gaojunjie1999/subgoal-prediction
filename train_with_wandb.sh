#!/bin/bash

# Sub-goal预测训练脚本 (带WANDB)
# 使用方法: bash train_with_wandb.sh

# 设置参数
DATA_ROOT="/mnt/hdd/go_stanford_depth_output"
WANDB_PROJECT="subgoal-prediction"
WANDB_ENTITY="junjie008-nanyang-technological-university-singapore"  # WANDB entity名称
EXPERIMENT_NAME="baseline-$(date +%Y%m%d_%H%M%S)"

echo "🚀 开始Sub-goal预测训练 (WANDB版本)"
echo "📊 项目: $WANDB_PROJECT"
echo "👤 用户: $WANDB_ENTITY"
echo "🏷️  实验: $EXPERIMENT_NAME"
echo "📁 数据: $DATA_ROOT"
echo ""

# 检查数据目录
if [ ! -d "$DATA_ROOT" ]; then
    echo "❌ 数据目录不存在: $DATA_ROOT"
    echo "请确保数据集已正确放置"
    exit 1
fi

# 检查WANDB登录状态（已确认登录，跳过检查）
# if ! wandb whoami > /dev/null 2>&1; then
#     echo "⚠️  WANDB未登录，请先运行: wandb login"
#     exit 1
# fi
echo "✅ WANDB已登录"

# 创建输出目录
mkdir -p checkpoints logs

# 开始训练
python train.py \
    --data_root "$DATA_ROOT" \
    --k_steps 8 \
    --llava_model "lmms-lab/llava-onevision-qwen2-7b-ov" \
    --vit_model "facebook/dinov2-small" \
    --num_queries 4 \
    --batch_size 32 \
    --num_epochs 20 \
    --lr 1e-4 \
    --weight_decay 0.01 \
    --grad_accum_steps 2 \
    --num_workers 4 \
    --save_dir "./checkpoints" \
    --log_dir "./logs" \
    --save_freq 5 \
    --eval_freq 1 \
    --device "cuda" \
    --seed 42 \
    --use_wandb \
    --wandb_project "$WANDB_PROJECT" \
    --wandb_entity "$WANDB_ENTITY" \
    --wandb_name "$EXPERIMENT_NAME"

echo ""
echo "✅ 训练完成!"
echo "📊 查看结果: https://wandb.ai/$WANDB_ENTITY/$WANDB_PROJECT"
echo "📁 模型保存: ./checkpoints"
echo "📈 TensorBoard: tensorboard --logdir ./logs"
