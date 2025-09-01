#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最终V6方式100轮训练
基于GitHub v6真实代码，GPU独占模式
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import json
import math
from transformers import GPT2Config, GPT2LMHeadModel
from collections import Counter
import time
import os
from datetime import datetime
import logging

def main():
    print('🚀 V6精确方式100轮最终训练')
    print('基于GitHub v6真实代码，GPU独占模式')
    print('='*60)
    
    # 确保GPU可用
    if not torch.cuda.is_available():
        print('❌ GPU不可用')
        return
    
    device = torch.device('cuda')
    torch.cuda.empty_cache()
    print(f'✅ GPU就绪: {torch.cuda.get_device_name(0)}')
    
    # 设置日志
    os.makedirs('outputs/v7_logs', exist_ok=True)
    log_file = f'outputs/v7_logs/v6_final_100epochs_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    
    # V6精确模型
    class GPT2WithCLSHead(nn.Module):
        def __init__(self, config, num_classes=10):
            super().__init__()
            config.output_hidden_states = True
            config.output_attentions = True
            self.backbone = GPT2LMHeadModel(config)
            self.cls_head = nn.Linear(config.n_embd, num_classes)
            self.cls_strategy = 'attn_pool'
            self.pad_token_id = 0
            self.attn_query = nn.Parameter(torch.randn(config.n_embd))
            self.attn_dropout = nn.Dropout(0.1)
        
        def forward(self, input_ids, attention_mask=None, labels=None, cls_positions=None):
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            hidden_states = outputs.hidden_states[-1]
            
            # V6注意力池化
            query = self.attn_query
            scores = torch.matmul(hidden_states, query) / math.sqrt(hidden_states.size(-1))
            if attention_mask is None:
                attention_mask = (input_ids != self.pad_token_id).long()
            scores = scores.masked_fill(attention_mask == 0, float('-inf'))
            attn_weights = torch.softmax(scores, dim=1)
            attn_weights = self.attn_dropout(attn_weights)
            rep = torch.bmm(attn_weights.unsqueeze(1), hidden_states).squeeze(1)
            
            cls_logits = self.cls_head(rep)
            return outputs, cls_logits
    
    # V6数据集
    class V6Dataset(Dataset):
        def __init__(self, data_path, vocab_path):
            with open(vocab_path, 'r') as f:
                self.vocab = json.load(f)
            self.data = []
            with open(data_path, 'r') as f:
                for line in f:
                    if line.strip():
                        self.data.append(json.loads(line))
            logger.info(f'数据加载完成: {len(self.data)} 样本')
        
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            item = self.data[idx]
            token_ids = [self.vocab.get(token, 1) for token in item['tokens'].split()]
            if len(token_ids) > 1024:
                token_ids = token_ids[-1024:]
            orig_len = len(token_ids)
            if len(token_ids) < 1024:
                token_ids = token_ids + [0] * (1024 - len(token_ids))
            attention_mask = [1] * orig_len + [0] * (1024 - orig_len)
            labels = [(-100 if t == 0 else t) for t in token_ids]
            
            return {
                'input_ids': torch.tensor(token_ids, dtype=torch.long),
                'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
                'labels': torch.tensor(labels, dtype=torch.long),
                'cls_label': torch.tensor(item['label'], dtype=torch.long),
                'cls_position': token_ids.index(4) if 4 in token_ids else 0
            }
    
    # 数据准备
    dataset = V6Dataset('data/generated_sequences_super_enhanced/sequences_labels_v7_fixed.jsonl',
                       'data/generated_sequences_super_enhanced/vocab.json')
    
    from sklearn.model_selection import train_test_split
    labels = [item['label'] for item in dataset.data]
    indices = list(range(len(dataset)))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, stratify=labels, random_state=42)
    
    train_dl = DataLoader(torch.utils.data.Subset(dataset, train_idx), 
                         batch_size=16, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
    val_dl = DataLoader(torch.utils.data.Subset(dataset, val_idx), 
                       batch_size=16, shuffle=False, num_workers=8, pin_memory=True)
    
    logger.info(f'数据划分: 训练{len(train_idx)}, 验证{len(val_idx)}')
    logger.info(f'每轮步数: {len(train_dl)}')
    
    # V6模型
    config = GPT2Config(
        vocab_size=516, n_embd=384, n_layer=6, n_head=8, n_positions=1024,
        resid_dropout=0.1, embd_dropout=0.1, attn_pdrop=0.1
    )
    
    model = GPT2WithCLSHead(config).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    logger.info(f'V6模型就绪: {param_count:,} 参数')
    
    # V6优化器
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    scaler = GradScaler()
    
    # 学习率调度
    total_steps = 100 * len(train_dl)
    warmup_steps = int(total_steps * 0.1)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps-warmup_steps, eta_min=1e-7)
    
    logger.info(f"V6 TRAIN start: epochs=100, steps/epoch={len(train_dl)}")
    
    best_acc = 0.0
    best_epoch = 0
    start_time = time.time()
    
    for epoch in range(100):
        # 训练
        model.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(train_dl):
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            attn = batch['attention_mask'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True)
            cls_pos = batch['cls_position']
            cls_labels = batch['cls_label'].to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            with autocast():
                outputs, cls_logits = model(input_ids=input_ids, attention_mask=attn, 
                                          labels=labels, cls_positions=cls_pos)
                seq_loss = outputs.loss
                cls_loss = nn.CrossEntropyLoss()(cls_logits, cls_labels)
                total_loss_val = 0.03 * seq_loss + 1.2 * cls_loss
            
            scaler.scale(total_loss_val).backward()
            scaler.step(optimizer)
            scaler.update()
            
            if epoch * len(train_dl) + batch_idx > warmup_steps:
                scheduler.step()
            
            total_loss += total_loss_val.detach().item()
            
            # V6风格进度输出
            if (batch_idx + 1) % 25 == 0 or (batch_idx + 1) == len(train_dl):
                logger.info(f"Progress - batch {batch_idx+1}/{len(train_dl)} | loss={total_loss_val.item():.4f}")
        
        # 验证
        model.eval()
        correct, total = 0, 0
        per_class, per_class_correct = Counter(), Counter()
        
        with torch.no_grad():
            for batch in val_dl:
                input_ids = batch['input_ids'].to(device, non_blocking=True)
                attn = batch['attention_mask'].to(device, non_blocking=True)
                labels = batch['labels'].to(device, non_blocking=True)
                cls_pos = batch['cls_position']
                cls_labels = batch['cls_label'].to(device, non_blocking=True)
                
                with autocast():
                    outputs, cls_logits = model(input_ids=input_ids, attention_mask=attn, 
                                              labels=labels, cls_positions=cls_pos)
                
                preds = torch.argmax(cls_logits, dim=-1)
                correct += (preds == cls_labels).sum().item()
                total += cls_labels.size(0)
                
                for y, p in zip(cls_labels.tolist(), preds.tolist()):
                    per_class[y] += 1
                    if y == p:
                        per_class_correct[y] += 1
        
        val_acc = correct / total
        
        # V6每类准确率
        parts = []
        for c in sorted(per_class.keys()):
            n = per_class[c]
            k = per_class_correct.get(c, 0)
            parts.append(f'{c}:{k/n:.2f}')
        per_class_str = ', '.join(parts)
        
        logger.info(f"Per-class acc: {per_class_str}")
        logger.info(f"Epoch {epoch+1}/100 | loss={total_loss/len(train_dl):.4f} | val_acc={val_acc:.4f}")
        
        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            
            model_dir = 'outputs/v7_models/v6_final_100epochs_best'
            os.makedirs(model_dir, exist_ok=True)
            
            torch.save(model.state_dict(), os.path.join(model_dir, 'pytorch_model.bin'))
            
            config_dict = {
                'model_type': 'GPT2WithCLSHead_V6Final',
                'best_epoch': best_epoch,
                'best_val_accuracy': best_acc,
                'training_epochs': 100,
                'cls_strategy': 'attn_pool',
                'github_reference': 'https://github.com/Ludan-daye/Multi-dimensional-image-segmentation-and-recognition-using-large-language-models/tree/main/training_v6'
            }
            
            with open(os.path.join(model_dir, 'config.json'), 'w') as f:
                json.dump(config_dict, f, indent=2)
            
            print(f'🎉 新最佳! Epoch {epoch+1} | 准确率: {val_acc:.4f}')
        
        # 每10轮显示进度
        if (epoch + 1) % 10 == 0:
            elapsed = time.time() - start_time
            eta = (elapsed / (epoch + 1)) * (100 - epoch - 1)
            print(f'\\n📊 Epoch {epoch+1}/100 | 当前: {val_acc:.4f} | 最佳: {best_acc:.4f} | 时间: {elapsed/60:.1f}/{eta/60:.1f}min')
            print(f'Per-class: {per_class_str}')
    
    # 完成
    elapsed = time.time() - start_time
    logger.info(f"V6 TRAIN done in {elapsed/60:.2f} min | best_val_acc={best_acc:.4f}")
    
    print('\\n🎉 V6方式100轮训练完成！')
    print(f'最佳准确率: {best_acc:.4f} (Epoch {best_epoch})')
    print(f'训练时间: {elapsed/60:.2f} 分钟')

if __name__ == "__main__":
    main()
