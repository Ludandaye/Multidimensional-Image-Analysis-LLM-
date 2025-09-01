#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速测试V6风格训练（5轮）
验证V6方式是否能获得更好的准确率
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
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)

class GPT2WithCLSHead_V6Style(nn.Module):
    """V6风格的GPT2WithCLSHead模型"""
    
    def __init__(self, config: GPT2Config, num_classes: int = 10):
        super().__init__()
        self.config = config
        self.num_classes = num_classes
        
        # GPT2主干网络
        self.transformer = GPT2Model(config)
        
        # V6风格的分类头
        self.classifier = nn.Linear(config.n_embd, num_classes)
        
        # 注意力池化
        self.attention_pool = nn.MultiheadAttention(
            embed_dim=config.n_embd,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # 初始化权重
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
        
        # 找到<CLS>位置
        batch_size = hidden_states.size(0)
        cls_positions = []
        
        for i in range(batch_size):
            cls_pos = (input_ids[i] == cls_token_id).nonzero(as_tuple=True)[0]
            if len(cls_pos) > 0:
                cls_positions.append(cls_pos[0].item())
            else:
                cls_positions.append(0)  # 默认使用第一个位置
        
        # 提取<CLS>表示
        cls_representations = []
        for i, cls_pos in enumerate(cls_positions):
            cls_repr = hidden_states[i, cls_pos, :]
            cls_representations.append(cls_repr)
        
        cls_representations = torch.stack(cls_representations)
        
        # 注意力池化
        cls_query = cls_representations.unsqueeze(1)
        pooled_output, _ = self.attention_pool(
            query=cls_query,
            key=hidden_states,
            value=hidden_states,
            key_padding_mask=attention_mask == 0 if attention_mask is not None else None
        )
        
        final_representation = pooled_output.squeeze(1)
        
        # 分类
        logits = self.classifier(final_representation)
        
        # 计算损失
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
        
        return {
            'loss': loss,
            'logits': logits,
            'cls_positions': cls_positions
        }

class V6StyleDataset(Dataset):
    """V6风格数据集"""
    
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
        
        # 转换为token IDs
        token_ids = []
        for token in tokens_str.split():
            token_ids.append(self.vocab.get(token, 1))
        
        # 左截断保尾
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
    print("🚀 V6风格快速测试 (5轮)")
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    # 数据
    dataset = V6StyleDataset(
        "data/generated_sequences_super_enhanced/sequences_labels_v7_fixed.jsonl",
        "data/generated_sequences_super_enhanced/vocab.json"
    )
    
    # 数据划分
    labels = [item['label'] for item in dataset.data]
    indices = list(range(len(dataset)))
    train_indices, val_indices = train_test_split(indices, test_size=0.2, stratify=labels, random_state=42)
    
    train_subset = torch.utils.data.Subset(dataset, train_indices)
    val_subset = torch.utils.data.Subset(dataset, val_indices)
    
    train_dataloader = DataLoader(train_subset, batch_size=16, shuffle=True, num_workers=0)
    val_dataloader = DataLoader(val_subset, batch_size=16, shuffle=False, num_workers=0)
    
    print(f"数据: 训练{len(train_indices)}, 验证{len(val_indices)}")
    
    # 模型
    config = GPT2Config(vocab_size=516, n_embd=384, n_layer=6, n_head=8, n_positions=1024)
    model = GPT2WithCLSHead_V6Style(config, num_classes=10)
    model.to(device)
    
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")
    
    # 优化器
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    scaler = GradScaler()
    
    # 训练5轮
    best_val_acc = 0.0
    
    for epoch in range(5):
        # 训练
        model.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(train_dataloader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            
            with autocast():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs['loss']
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            
            if (batch_idx + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/5 - Batch {batch_idx+1}/{len(train_dataloader)} - Loss: {loss.item():.4f}")
        
        # 验证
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
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                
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
        
        # 每类准确率
        per_class_acc = {}
        for class_id in range(10):
            class_mask = (all_labels == class_id)
            if class_mask.sum() > 0:
                class_acc = (all_predictions[class_mask] == all_labels[class_mask]).float().mean().item()
                per_class_acc[class_id] = class_acc
            else:
                per_class_acc[class_id] = 0.0
        
        # V6风格输出
        per_class_str = ", ".join([f"{i}:{acc:.2f}" for i, acc in per_class_acc.items()])
        print(f"Per-class acc: {per_class_str}")
        print(f"Epoch {epoch+1}/5 | loss={total_loss/len(train_dataloader):.4f} | val_acc={val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print(f"🎉 新的最佳验证准确率: {val_acc:.4f}")
        
        print("-" * 80)
    
    print(f"\n🎯 V6风格测试完成!")
    print(f"最佳验证准确率: {best_val_acc:.4f}")
    
    # 保存最佳模型
    if best_val_acc > 0.15:  # 如果准确率超过15%，保存模型
        model_dir = "outputs/v7_models/v6_style_test"
        os.makedirs(model_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(model_dir, 'pytorch_model.bin'))
        print(f"✅ 模型已保存到: {model_dir}")

if __name__ == "__main__":
    main()
