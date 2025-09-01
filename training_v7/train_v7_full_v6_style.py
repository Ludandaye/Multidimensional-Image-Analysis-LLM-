#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V7完整训练 - 完全按照V6的成功方式
30轮训练，复现V6的高准确率
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
import json
import time
import logging
from datetime import datetime
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
from transformers import GPT2Config, GPT2Model
from sklearn.model_selection import train_test_split

# 设置日志
log_file = f"outputs/v7_logs/v6_style_full_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
os.makedirs("outputs/v7_logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(log_file)
    ]
)
logger = logging.getLogger(__name__)

class GPT2WithCLSHead_V6Style(nn.Module):
    """完全按照V6方式的模型架构"""
    
    def __init__(self, config: GPT2Config, num_classes: int = 10):
        super().__init__()
        self.config = config
        self.num_classes = num_classes
        
        # GPT2主干网络
        self.transformer = GPT2Model(config)
        
        # V6风格的简单分类头
        self.classifier = nn.Linear(config.n_embd, num_classes)
        
        # V6推荐的注意力池化
        self.attention_pool = nn.MultiheadAttention(
            embed_dim=config.n_embd,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # V6风格权重初始化
        torch.nn.init.normal_(self.classifier.weight, mean=0.0, std=0.02)
        torch.nn.init.zeros_(self.classifier.bias)
    
    def forward(self, input_ids, attention_mask=None, labels=None, cls_token_id=4):
        # GPT2前向传播
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        hidden_states = transformer_outputs.last_hidden_state
        batch_size = hidden_states.size(0)
        
        # 找到<CLS>位置 - V6风格处理
        cls_positions = []
        for i in range(batch_size):
            cls_pos = (input_ids[i] == cls_token_id).nonzero(as_tuple=True)[0]
            if len(cls_pos) > 0:
                cls_positions.append(cls_pos[0].item())
            else:
                cls_positions.append(0)
        
        # 提取<CLS>表示
        cls_representations = torch.stack([
            hidden_states[i, cls_pos, :] for i, cls_pos in enumerate(cls_positions)
        ])
        
        # V6风格注意力池化
        cls_query = cls_representations.unsqueeze(1)
        pooled_output, _ = self.attention_pool(
            query=cls_query,
            key=hidden_states,
            value=hidden_states,
            key_padding_mask=attention_mask == 0 if attention_mask is not None else None
        )
        
        # 分类
        logits = self.classifier(pooled_output.squeeze(1))
        
        # 损失计算
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
        
        return {'loss': loss, 'logits': logits, 'cls_positions': cls_positions}

class V6StyleDataset(Dataset):
    """V6风格数据处理"""
    
    def __init__(self, data_path: str, vocab_path: str, max_length: int = 1024):
        self.max_length = max_length
        
        with open(vocab_path, 'r', encoding='utf-8') as f:
            self.vocab = json.load(f)
        
        self.data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.data.append(json.loads(line))
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        tokens_str = item['tokens']
        label = item['label']
        
        # 转换token IDs
        token_ids = [self.vocab.get(token, 1) for token in tokens_str.split()]
        
        # V6风格序列处理：左截断保尾
        if len(token_ids) > self.max_length:
            token_ids = token_ids[-self.max_length:]
        
        # 填充
        original_length = len(token_ids)
        if len(token_ids) < self.max_length:
            token_ids = token_ids + [0] * (self.max_length - len(token_ids))
        
        attention_mask = [1] * original_length + [0] * (self.max_length - original_length)
        
        return {
            'input_ids': torch.tensor(token_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def main():
    """完整的V6风格训练"""
    
    print("🚀 V7完整训练 - V6风格 (30轮)")
    print("基于GitHub项目的V6成功方式")
    print("="*60)
    
    # V6配置（基于训练日志分析）
    config = {
        'epochs': 30,
        'batch_size': 16,
        'learning_rate': 5e-5,
        'weight_decay': 0.01,
        'steps_per_epoch': 50  # 从v6日志中观察到的
    }
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    # 数据加载
    dataset = V6StyleDataset(
        "data/generated_sequences_super_enhanced/sequences_labels_v7_fixed.jsonl",
        "data/generated_sequences_super_enhanced/vocab.json"
    )
    
    # V6风格数据划分
    labels = [item['label'] for item in dataset.data]
    indices = list(range(len(dataset)))
    train_indices, val_indices = train_test_split(
        indices, test_size=0.2, stratify=labels, random_state=42
    )
    
    train_subset = torch.utils.data.Subset(dataset, train_indices)
    val_subset = torch.utils.data.Subset(dataset, val_indices)
    
    train_dataloader = DataLoader(train_subset, batch_size=config['batch_size'], shuffle=True, num_workers=4, pin_memory=True)
    val_dataloader = DataLoader(val_subset, batch_size=config['batch_size'], shuffle=False, num_workers=4, pin_memory=True)
    
    logger.info(f"V6风格数据加载: 训练{len(train_indices)}, 验证{len(val_indices)}")
    
    # 创建模型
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
    
    param_count = sum(p.numel() for p in model.parameters())
    logger.info(f"模型参数: {param_count:,}")
    
    # V6风格优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # V6使用的混合精度
    scaler = GradScaler()
    
    # 开始训练
    logger.info(f"V6 TRAIN start: epochs={config['epochs']}, steps/epoch={config['steps_per_epoch']}")
    
    best_val_acc = 0.0
    start_time = time.time()
    
    for epoch in range(config['epochs']):
        # 训练阶段
        model.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(train_dataloader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            
            # V6风格混合精度训练
            with autocast():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs['loss']
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            
            # V6风格进度显示
            if (batch_idx + 1) == len(train_dataloader):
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
                predictions = torch.argmax(logits, dim=-1)
                
                all_predictions.append(predictions.cpu())
                all_labels.append(labels.cpu())
                val_loss += outputs['loss'].item()
        
        # 计算指标
        all_predictions = torch.cat(all_predictions)
        all_labels = torch.cat(all_labels)
        val_acc = (all_predictions == all_labels).float().mean().item()
        
        # V6风格每类准确率
        per_class_acc = {}
        for class_id in range(10):
            class_mask = (all_labels == class_id)
            if class_mask.sum() > 0:
                class_acc = (all_predictions[class_mask] == all_labels[class_mask]).float().mean().item()
                per_class_acc[class_id] = class_acc
            else:
                per_class_acc[class_id] = 0.0
        
        # V6风格日志输出
        per_class_str = ", ".join([f"{i}:{acc:.2f}" for i, acc in per_class_acc.items()])
        logger.info(f"Per-class acc: {per_class_str}")
        logger.info(f"Epoch {epoch+1}/{config['epochs']} | loss={total_loss/len(train_dataloader):.4f} | val_acc={val_acc:.4f}")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
            # V6风格模型保存
            model_dir = "outputs/v7_models/v6_style_full_best"
            os.makedirs(model_dir, exist_ok=True)
            
            # 保存权重
            torch.save(model.state_dict(), os.path.join(model_dir, 'pytorch_model.bin'))
            
            # 保存配置
            model_config_dict = {
                'model_type': 'GPT2WithCLSHead_V6Style',
                'vocab_size': 516,
                'n_embd': 384,
                'n_layer': 6,
                'n_head': 8,
                'n_positions': 1024,
                'num_classes': 10,
                'best_epoch': epoch + 1,
                'best_val_accuracy': val_acc,
                'training_style': 'v6_full_compatible',
                'per_class_accuracy': per_class_acc
            }
            
            with open(os.path.join(model_dir, 'config.json'), 'w') as f:
                json.dump(model_config_dict, f, indent=2)
            
            logger.info(f"🎉 新的最佳模型 | val_acc={val_acc:.4f}")
        
        print(f"Epoch {epoch+1}/30 完成 | 验证准确率: {val_acc:.4f} | 最佳: {best_val_acc:.4f}")
    
    # 训练完成
    total_time = time.time() - start_time
    logger.info(f"V6 TRAIN done in {total_time/60:.2f} min | best_val_acc={best_val_acc:.4f}")
    
    print("\n" + "="*60)
    print("🎉 V6风格完整训练完成！")
    print(f"📊 最佳验证准确率: {best_val_acc:.4f}")
    print(f"⏱️ 总训练时间: {total_time/60:.2f} 分钟")
    print(f"📁 最佳模型: outputs/v7_models/v6_style_full_best/")
    print(f"📋 训练日志: {log_file}")
    
    # 保存最终结果
    final_results = {
        'training_completed': True,
        'best_val_accuracy': best_val_acc,
        'total_time_minutes': total_time/60,
        'epochs_completed': config['epochs'],
        'training_approach': 'v6_compatible_full',
        'model_path': 'outputs/v7_models/v6_style_full_best/',
        'reference': 'https://github.com/Ludan-daye/Multi-dimensional-image-segmentation-and-recognition-using-large-language-models/tree/main/training_v6'
    }
    
    result_file = f"outputs/v7_logs/v6_style_final_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(result_file, 'w') as f:
        json.dump(final_results, f, indent=2)
    
    print(f"📊 最终结果: {result_file}")

if __name__ == "__main__":
    main()
