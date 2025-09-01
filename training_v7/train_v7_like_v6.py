#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V7训练脚本 - 按照V6的成功方式
基于v6的训练日志分析，采用v6的所有训练策略
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
from typing import Optional
import json
import time
import logging
from datetime import datetime
from typing import Dict, Any, List, Tuple
import numpy as np
from transformers import GPT2Config, GPT2Model
from sklearn.model_selection import train_test_split

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)

class GPT2WithCLSHead_V6Style(nn.Module):
    """
    按照V6方式实现的GPT2WithCLSHead模型
    """
    
    def __init__(self, config: GPT2Config, num_classes: int = 10):
        super().__init__()
        self.config = config
        self.num_classes = num_classes
        
        # GPT2主干网络
        self.transformer = GPT2Model(config)
        
        # V6风格的分类头 - 更简单直接
        self.classifier = nn.Linear(config.n_embd, num_classes)
        
        # 注意力池化（V6推荐的attn_pool）
        self.attention_pool = nn.MultiheadAttention(
            embed_dim=config.n_embd,
            num_heads=8,  # 与transformer头数一致
            dropout=0.1,
            batch_first=True
        )
        
        # 初始化权重
        self.init_weights()
    
    def init_weights(self):
        """V6风格的权重初始化"""
        # 分类头初始化
        torch.nn.init.normal_(self.classifier.weight, mean=0.0, std=0.02)
        torch.nn.init.zeros_(self.classifier.bias)
        
        logger.info("V6风格权重初始化完成")
    
    def find_cls_positions(self, input_ids: torch.Tensor, cls_token_id: int = 4) -> List[int]:
        """找到每个样本的<CLS>位置"""
        batch_size = input_ids.size(0)
        cls_positions = []
        
        for i in range(batch_size):
            cls_pos = (input_ids[i] == cls_token_id).nonzero(as_tuple=True)[0]
            if len(cls_pos) == 0:
                raise ValueError(f"样本 {i} 中未找到<CLS>token")
            # 使用第一个<CLS>位置
            cls_positions.append(cls_pos[0].item())
        
        return cls_positions
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        cls_token_id: int = 4
    ) -> Dict[str, torch.Tensor]:
        """V6风格的前向传播"""
        
        # GPT2主干网络
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        hidden_states = transformer_outputs.last_hidden_state  # [batch_size, seq_len, hidden_size]
        
        # 找到<CLS>位置
        cls_positions = self.find_cls_positions(input_ids, cls_token_id)
        
        # 提取<CLS>位置的表示
        batch_size = hidden_states.size(0)
        cls_representations = []
        
        for i, cls_pos in enumerate(cls_positions):
            cls_repr = hidden_states[i, cls_pos, :]
            cls_representations.append(cls_repr)
        
        cls_representations = torch.stack(cls_representations)  # [batch_size, hidden_size]
        
        # V6风格的注意力池化
        # 使用<CLS>表示作为query，对整个序列进行注意力池化
        cls_query = cls_representations.unsqueeze(1)  # [batch_size, 1, hidden_size]
        
        pooled_output, _ = self.attention_pool(
            query=cls_query,
            key=hidden_states,
            value=hidden_states,
            key_padding_mask=attention_mask == 0 if attention_mask is not None else None
        )
        
        # 使用池化后的输出进行分类
        final_representation = pooled_output.squeeze(1)  # [batch_size, hidden_size]
        
        # 分类预测
        logits = self.classifier(final_representation)  # [batch_size, num_classes]
        
        # 计算损失
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
        
        return {
            'loss': loss,
            'logits': logits,
            'hidden_states': hidden_states,
            'cls_positions': cls_positions,
            'cls_representations': cls_representations
        }

class V6StyleDataset(Dataset):
    """V6风格的数据集处理"""
    
    def __init__(self, data_path: str, vocab_path: str, max_length: int = 1024):
        self.max_length = max_length
        
        # 加载词汇表
        with open(vocab_path, 'r', encoding='utf-8') as f:
            self.vocab = json.load(f)
        
        # 加载数据
        self.data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.data.append(json.loads(line))
        
        logger.info(f"V6风格数据集加载: {len(self.data)} 样本")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        tokens_str = item['tokens']
        label = item['label']
        
        # 转换为token IDs
        token_ids = []
        for token in tokens_str.split():
            token_ids.append(self.vocab.get(token, 1))  # 1是<UNK>
        
        # V6风格的序列处理：左截断保尾
        if len(token_ids) > self.max_length:
            token_ids = token_ids[-self.max_length:]
        
        # 填充
        original_length = len(token_ids)
        if len(token_ids) < self.max_length:
            token_ids = token_ids + [0] * (self.max_length - len(token_ids))  # 0是<PAD>
        
        # 创建attention_mask
        attention_mask = [1] * original_length + [0] * (self.max_length - original_length)
        
        return {
            'input_ids': torch.tensor(token_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def create_v6_style_dataloaders(data_path: str, vocab_path: str, batch_size: int = 16) -> Tuple[DataLoader, DataLoader]:
    """按照V6方式创建数据加载器"""
    
    # 创建数据集
    dataset = V6StyleDataset(data_path, vocab_path)
    
    # V6风格的数据划分
    labels = [item['label'] for item in dataset.data]
    indices = list(range(len(dataset)))
    
    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.2,
        stratify=labels,
        random_state=42
    )
    
    train_subset = torch.utils.data.Subset(dataset, train_indices)
    val_subset = torch.utils.data.Subset(dataset, val_indices)
    
    train_dataloader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_dataloader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    logger.info(f"V6风格数据加载器: 训练{len(train_indices)}, 验证{len(val_indices)}")
    
    return train_dataloader, val_dataloader

def compute_per_class_accuracy(predictions: torch.Tensor, labels: torch.Tensor) -> Dict[int, float]:
    """计算每类准确率 - V6风格"""
    per_class_acc = {}
    
    for class_id in range(10):
        class_mask = (labels == class_id)
        if class_mask.sum() > 0:
            class_correct = (predictions[class_mask] == labels[class_mask]).float()
            per_class_acc[class_id] = class_correct.mean().item()
        else:
            per_class_acc[class_id] = 0.0
    
    return per_class_acc

def train_v6_style():
    """按照V6方式进行训练"""
    
    # V6训练配置（基于日志分析）
    config = {
        'epochs': 30,
        'batch_size': 16,  # 推算：800样本÷50步=16
        'learning_rate': 5e-5,
        'weight_decay': 0.01,
        'warmup_steps': 100,
    }
    
    logger.info("V6 TRAIN start: epochs=30, steps/epoch=50")
    
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    # 创建数据加载器
    train_dataloader, val_dataloader = create_v6_style_dataloaders(
        data_path="data/generated_sequences_super_enhanced/sequences_labels_v7_fixed.jsonl",
        vocab_path="data/generated_sequences_super_enhanced/vocab.json",
        batch_size=config['batch_size']
    )
    
    # 创建模型（V6风格配置）
    model_config = GPT2Config(
        vocab_size=516,
        n_embd=384,
        n_layer=6,
        n_head=8,
        n_positions=1024,
        pad_token_id=0,
        eos_token_id=5
    )
    
    model = GPT2WithCLSHead_V6Style(model_config, num_classes=10)
    model.to(device)
    
    # V6风格的优化器设置
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # V6使用的混合精度训练
    scaler = GradScaler()
    
    # 训练循环
    best_val_acc = 0.0
    start_time = time.time()
    
    for epoch in range(config['epochs']):
        model.train()
        total_loss = 0.0
        
        # 训练阶段
        for batch_idx, batch in enumerate(train_dataloader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            
            # V6风格的混合精度训练
            with autocast():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs['loss']
            
            # 反向传播
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            
            # V6风格的进度显示
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(train_dataloader):
                logger.info(f"Progress - batch {batch_idx + 1}/{len(train_dataloader)} | loss={loss.item():.4f}")
        
        # 验证阶段
        model.eval()
        all_predictions = []
        all_labels = []
        val_loss = 0.0
        
        with torch.no_grad():
            for batch in val_dataloader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                with autocast():
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                
                logits = outputs['logits']
                loss = outputs['loss']
                
                predictions = torch.argmax(logits, dim=-1)
                
                all_predictions.append(predictions.cpu())
                all_labels.append(labels.cpu())
                val_loss += loss.item()
        
        # 计算指标
        all_predictions = torch.cat(all_predictions)
        all_labels = torch.cat(all_labels)
        
        val_acc = (all_predictions == all_labels).float().mean().item()
        avg_train_loss = total_loss / len(train_dataloader)
        avg_val_loss = val_loss / len(val_dataloader)
        
        # V6风格的每类准确率
        per_class_acc = compute_per_class_accuracy(all_predictions, all_labels)
        
        # V6风格的日志输出
        per_class_str = ", ".join([f"{i}:{acc:.2f}" for i, acc in per_class_acc.items()])
        logger.info(f"Per-class acc: {per_class_str}")
        logger.info(f"Epoch {epoch+1}/{config['epochs']} | loss={avg_train_loss:.4f} | val_acc={val_acc:.4f}")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
            # V6风格的模型保存
            model_save_dir = "outputs/v7_models/v6_style_best"
            os.makedirs(model_save_dir, exist_ok=True)
            
            # 保存模型权重
            torch.save(model.state_dict(), os.path.join(model_save_dir, 'pytorch_model.bin'))
            
            # 保存配置
            model_config_dict = {
                'model_type': 'GPT2WithCLSHead_V6Style',
                'vocab_size': model_config.vocab_size,
                'n_embd': model_config.n_embd,
                'n_layer': model_config.n_layer,
                'n_head': model_config.n_head,
                'n_positions': model_config.n_positions,
                'num_classes': 10,
                'best_epoch': epoch + 1,
                'best_val_accuracy': val_acc,
                'training_style': 'v6_compatible'
            }
            
            with open(os.path.join(model_save_dir, 'config.json'), 'w') as f:
                json.dump(model_config_dict, f, indent=2)
            
            logger.info(f"新的最佳模型保存 | val_acc={val_acc:.4f}")
    
    # 训练完成
    total_time = time.time() - start_time
    logger.info(f"V6 TRAIN done in {total_time/60:.2f} min | best_val_acc={best_val_acc:.4f}")
    
    return {
        'best_val_accuracy': best_val_acc,
        'total_time': total_time,
        'model': model
    }

def main():
    """主函数 - V6风格训练"""
    
    print("🚀 启动V6风格的V7训练")
    print("基于v6的成功训练方式和参数配置")
    print("="*60)
    
    # 检查必要文件
    data_path = "data/generated_sequences_super_enhanced/sequences_labels_v7_fixed.jsonl"
    vocab_path = "data/generated_sequences_super_enhanced/vocab.json"
    
    if not os.path.exists(data_path):
        print(f"❌ 训练数据不存在: {data_path}")
        return
    
    if not os.path.exists(vocab_path):
        print(f"❌ 词汇表不存在: {vocab_path}")
        return
    
    print("✅ 数据文件检查通过")
    
    # 创建输出目录
    os.makedirs("outputs/v7_models", exist_ok=True)
    os.makedirs("outputs/v7_logs", exist_ok=True)
    
    # 开始训练
    try:
        results = train_v6_style()
        
        print("\n🎉 V6风格训练完成！")
        print(f"📊 最佳验证准确率: {results['best_val_accuracy']:.4f}")
        print(f"⏱️ 总训练时间: {results['total_time']/60:.2f} 分钟")
        print(f"📁 最佳模型: outputs/v7_models/v6_style_best/")
        
        # 保存训练结果
        result_file = f"outputs/v7_logs/v6_style_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(result_file, 'w') as f:
            json.dump({
                'best_val_accuracy': results['best_val_accuracy'],
                'total_time_minutes': results['total_time']/60,
                'training_style': 'v6_compatible',
                'config': {
                    'epochs': 30,
                    'batch_size': 16,
                    'learning_rate': 5e-5,
                    'mixed_precision': True,
                    'attention_pooling': True
                }
            }, f, indent=2)
        
        print(f"📋 结果已保存: {result_file}")
        
    except Exception as e:
        logger.error(f"训练失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
