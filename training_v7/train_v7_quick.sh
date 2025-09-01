#!/bin/bash
# V7快速训练启动脚本

set -e  # 遇到错误立即退出

echo "🚀 启动V7训练系统"
echo "=================================="

# 检查必要文件
echo "📋 检查必要文件..."

if [ ! -f "data/generated_sequences_super_enhanced/sequences_labels_fixed.jsonl" ]; then
    echo "❌ 错误: 训练数据文件不存在"
    exit 1
fi

if [ ! -f "data/generated_sequences_super_enhanced/vocab.json" ]; then
    echo "❌ 错误: 词汇表文件不存在"
    exit 1
fi

if [ ! -f "unified_codebook/unified_codebook.csv" ]; then
    echo "❌ 错误: 统一码本文件不存在"
    exit 1
fi

if [ ! -f "unified_codebook/kmeans_model.pkl" ]; then
    echo "❌ 错误: KMeans模型文件不存在"
    exit 1
fi

echo "✅ 所有必要文件检查通过"

# 检查GPU状态
echo "🖥️  检查GPU状态..."
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader,nounits

# 创建输出目录
mkdir -p outputs/v7_models
mkdir -p outputs/v7_logs
mkdir -p outputs/v7_checkpoints

echo "📂 输出目录已创建"

# 设置训练参数
BATCH_SIZE=${1:-16}        # 默认批次大小16
NUM_EPOCHS=${2:-25}        # 默认25轮
LEARNING_RATE=${3:-3e-5}   # 默认学习率3e-5

echo "⚙️  训练配置:"
echo "   批次大小: $BATCH_SIZE"
echo "   训练轮数: $NUM_EPOCHS"  
echo "   学习率: $LEARNING_RATE"

# 记录开始时间
START_TIME=$(date)
echo "🕐 训练开始时间: $START_TIME"

# 启动训练
echo "🎯 开始V7训练..."
python train_v7.py \
    --data_path data/generated_sequences_super_enhanced/sequences_labels_fixed.jsonl \
    --vocab_path data/generated_sequences_super_enhanced/vocab.json \
    --batch_size $BATCH_SIZE \
    --num_epochs $NUM_EPOCHS \
    --learning_rate $LEARNING_RATE \
    --max_length 1024 \
    --device auto \
    2>&1 | tee outputs/v7_logs/training_$(date +%Y%m%d_%H%M%S).log

# 记录结束时间
END_TIME=$(date)
echo "🏁 训练结束时间: $END_TIME"

echo "🎉 V7训练完成！"
echo "📊 查看训练日志: outputs/v7_logs/"
echo "🎯 模型文件: outputs/v7_models/"
echo "💾 检查点: outputs/v7_checkpoints/"
