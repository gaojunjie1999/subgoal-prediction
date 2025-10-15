#!/bin/bash

echo "=========================================="
echo "Sub-Goal Prediction 环境配置"
echo "=========================================="

# 检查 Python 版本
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python 版本: $python_version"

# 检查 CUDA
if command -v nvidia-smi &> /dev/null; then
    cuda_version=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}')
    echo "✓ CUDA 版本: $cuda_version"
else
    echo "⚠ 未检测到 CUDA"
fi

echo ""
echo "=========================================="
echo "步骤 1: 克隆 LLaVA-NeXT"
echo "=========================================="

if [ -d "LLaVA-NeXT" ]; then
    echo "✓ LLaVA-NeXT 已存在"
else
    echo "正在克隆 LLaVA-NeXT..."
    git clone https://github.com/LLaVA-VL/LLaVA-NeXT.git
    if [ $? -eq 0 ]; then
        echo "✓ LLaVA-NeXT 克隆成功"
    else
        echo "✗ LLaVA-NeXT 克隆失败"
        exit 1
    fi
fi

echo ""
echo "=========================================="
echo "步骤 2: 安装 LLaVA-NeXT"
echo "=========================================="

cd LLaVA-NeXT
pip install -e .
if [ $? -eq 0 ]; then
    echo "✓ LLaVA-NeXT 安装成功"
else
    echo "✗ LLaVA-NeXT 安装失败"
    exit 1
fi
cd ..

echo ""
echo "=========================================="
echo "步骤 3: 安装项目依赖"
echo "=========================================="

pip install -r requirements.txt
if [ $? -eq 0 ]; then
    echo "✓ 依赖安装成功"
else
    echo "✗ 依赖安装失败"
    exit 1
fi

echo ""
echo "=========================================="
echo "步骤 4: 验证安装"
echo "=========================================="

python3 << EOF
import sys
try:
    import torch
    print(f"✓ PyTorch: {torch.__version__}")
    print(f"✓ CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"✓ CUDA Device: {torch.cuda.get_device_name(0)}")
    
    import transformers
    print(f"✓ Transformers: {transformers.__version__}")
    
    from llava.model.builder import load_pretrained_model
    print("✓ LLaVA-NeXT 导入成功")
    
    import wandb
    print(f"✓ WANDB: {wandb.__version__}")
    
    print("\n所有依赖安装成功！")
except Exception as e:
    print(f"\n✗ 验证失败: {e}")
    sys.exit(1)
EOF

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ 环境配置完成！"
    echo "=========================================="
    echo ""
    echo "下一步："
    echo "1. 配置数据集路径 (修改 train_with_wandb.sh)"
    echo "2. 登录 WANDB: wandb login"
    echo "3. 开始训练: bash train_with_wandb.sh"
    echo ""
else
    echo ""
    echo "✗ 环境配置失败，请检查错误信息"
    exit 1
fi

