# Sub-Goal Prediction for Visual Navigation

基于 LLaVA-OneVision 的视觉导航子目标预测模型。

## 📋 项目简介

本项目实现了一个视觉导航的子目标预测模型，输入当前观察图像、目标图像和文本提示，预测下一步的子目标特征。

### 模型架构

```
Current RGB + Goal RGB + Text Prompt
         ↓
   LLaVA-OneVision (frozen)
         ↓
 Learnable Attention Pooling (4 queries)
         ↓
   Linear Projection (3584 → 384)
         ↓
   Simple Mean Pooling + MLP
         ↓
   Sub-goal Feature (384-dim)
```

### 训练目标

- **特征提取**: 使用冻结的 DINOv2-Small 提取 GT sub-goal 特征
- **损失函数**: L2 归一化后的 MSE Loss
- **监控指标**: Cosine Similarity

## 🚀 快速开始

### 1. 环境要求

- Python 3.8+
- CUDA 11.8+ (推荐)
- 至少 24GB GPU 显存

### 2. 安装依赖

#### 方法 1: 使用 Conda (推荐)

```bash
# 创建并激活环境
conda env create -f environment.yml
conda activate subgoal_prediction

# 克隆并安装 LLaVA-NeXT
git clone https://github.com/LLaVA-VL/LLaVA-NeXT.git
cd LLaVA-NeXT
pip install -e .
cd ..
```

#### 方法 2: 使用 pip

```bash
# 安装依赖
pip install -r requirements.txt

# 克隆并安装 LLaVA-NeXT
git clone https://github.com/LLaVA-VL/LLaVA-NeXT.git
cd LLaVA-NeXT
pip install -e .
cd ..
```

#### 方法 3: 自动安装脚本

```bash
bash setup.sh
```

**重要说明**:
- 需要 `transformers>=4.37.0` 以支持 LLaVA-OneVision 和 DINOv2
- 如果遇到版本冲突，建议使用 conda 环境隔离

### 3. 数据准备

数据集结构：
```
/path/to/dataset/
├── scene1/
│   ├── episode1/
│   │   ├── 0.png
│   │   ├── 1.png
│   │   └── ...
│   └── episode2/
│       └── ...
└── scene2/
    └── ...
```

### 4. 训练

```bash
cd subgoal_prediction

# 使用 WANDB 训练
bash train_with_wandb.sh

# 或直接使用 Python
python train.py \
    --data_root /path/to/dataset \
    --batch_size 32 \
    --num_epochs 20 \
    --learning_rate 1e-4 \
    --use_wandb
```

### 5. 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_root` | `/mnt/hdd/go_stanford_depth_output/` | 数据集路径 |
| `--batch_size` | 32 | 批次大小 |
| `--num_epochs` | 20 | 训练轮数 |
| `--learning_rate` | 1e-4 | 学习率 |
| `--num_queries` | 4 | Attention Pooling 查询数 |
| `--subgoal_offset` | 8 | Sub-goal 步数偏移 |
| `--grad_accum_steps` | 2 | 梯度累积步数 |

## 📊 训练监控

使用 WANDB 监控训练过程：

```bash
# 登录 WANDB
wandb login

# 查看训练曲线
# 访问 https://wandb.ai/your-entity/subgoal-prediction
```

监控指标：
- `train/step_loss`: 每步训练损失
- `train/cosine_similarity`: 训练集余弦相似度
- `val/loss`: 验证集损失
- `val/cosine_similarity`: 验证集余弦相似度

## 📁 项目结构

```
subgoal_prediction/
├── llava_feature_extractor.py    # LLaVA 特征提取器
├── LLaVA-NeXT/                   # LLaVA-NeXT 子模块 (需克隆)
├── models/
│   ├── feature_extractor.py      # 双图像特征提取
│   ├── attention_pooling.py      # 可学习注意力池化
│   ├── projection.py             # 线性投影
│   ├── aggregator.py             # 特征聚合器
│   └── subgoal_predictor.py      # 主模型
├── data/
│   └── dataset.py                # 数据集加载
├── train.py                      # 训练脚本
├── train_with_wandb.sh           # WANDB 训练脚本
├── setup.sh                      # 自动安装脚本
├── requirements.txt              # Python 依赖 (pip)
├── environment.yml               # Conda 环境配置
├── .gitignore                    # Git 忽略文件
└── README.md                     # 本文件
```

## 🔧 模型组件

### 1. LLaVA Feature Extractor
- 模型: `lmms-lab/llava-onevision-qwen2-7b-ov`
- 输出维度: 3584
- 状态: 冻结

### 2. Learnable Attention Pooling
- 查询数: 4 (可配置)
- 注意力头数: 8
- 输出: [batch, 4, 3584]

### 3. Linear Projection
- 结构: MLP (3584 → 1024 → 384)
- 激活: GELU
- Dropout: 0.1

### 4. Simple Mean Pooling
- 操作: Mean pooling + MLP
- 输出: [batch, 384]

### 5. DINOv2 Feature Extractor (GT)
- 模型: `facebook/dinov2-small`
- 输出维度: 384
- 状态: 冻结

## 📈 性能指标

当前性能（Epoch 1）：
- **Training Loss**: ~0.002
- **Cosine Similarity**: ~0.6

预期最终性能：
- **Cosine Similarity**: > 0.8

## 🐛 常见问题

### 1. 显存不足
```bash
# 减小 batch size
python train.py --batch_size 16

# 增加梯度累积
python train.py --grad_accum_steps 4
```

### 2. LLaVA-NeXT 导入错误
```bash
# 确保 LLaVA-NeXT 已正确安装
cd LLaVA-NeXT
pip install -e .
```

### 3. WANDB 登录问题
```bash
# 重新登录
wandb login --relogin
```

## 📝 引用

如果使用本项目，请引用：

```bibtex
@software{subgoal_prediction,
  title={Sub-Goal Prediction for Visual Navigation},
  author={Your Name},
  year={2024}
}
```

## 📄 许可证

MIT License

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📧 联系方式

如有问题，请联系：[your-email@example.com]
