#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V7训练 - 完全按照GitHub v6的精确方式 (50轮测试)
基于拉取的v6真实代码实现
"""

import json
import math
import time
import sys
import os
from typing import Dict, Any, List
from collections import Counter
from pathlib import Path
import logging

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.cuda.amp import autocast, GradScaler
from transformers import GPT2Config, GPT2LMHeadModel

# V6的精确模型架构
class GPT2WithCLSHead(nn.Module):
    def __init__(self, config: GPT2Config, num_classes: int = 10, head_config=None):
        super().__init__()
        config.output_hidden_states = True
        if hasattr(config, 'output_attentions'):
            config.output_attentions = True
        self.backbone = GPT2LMHeadModel(config)
        hidden = config.n_embd
        self.cls_head = nn.Linear(hidden, num_classes)
        # 策略配置
        self.cls_strategy = getattr(head_config, 'cls_strategy', 'attn_pool') if head_config is not None else 'attn_pool'
        self.pad_token_id = getattr(head_config, 'pad_token_id', 0)
        self.eos_token_id = getattr(head_config, 'eos_token_id', 5)
        # 注意力池化参数
        self.attn_query = nn.Parameter(torch.randn(hidden))
        self.attn_dropout = nn.Dropout(getattr(head_config, 'dropout', 0.1) if head_config is not None else 0.1)

    def _select_repr(self, hidden_last: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor, cls_positions):
        bsz, seq_len, hidden = hidden_last.size()
        device = hidden_last.device
        
        if self.cls_strategy == 'explicit' and cls_positions is not None:
            idx_b = torch.arange(bsz, device=device)
            pos = torch.as_tensor(cls_positions, device=device, dtype=torch.long)
            return hidden_last[idx_b, pos, :]
        
        if self.cls_strategy == 'attn_pool':
            # V6的注意力池化策略
            query = self.attn_query
            scores = torch.matmul(hidden_last, query) / math.sqrt(hidden_last.size(-1))
            if attention_mask is None:
                attention_mask = (input_ids != self.pad_token_id).long()
            scores = scores.masked_fill(attention_mask == 0, float('-inf'))
            attn_weights = torch.softmax(scores, dim=1)
            attn_weights = self.attn_dropout(attn_weights)
            rep = torch.bmm(attn_weights.unsqueeze(1), hidden_last).squeeze(1)
            return rep
        
        # 回退到explicit
        idx_b = torch.arange(bsz, device=device)
        pos = torch.as_tensor(cls_positions if cls_positions is not None else [0]*bsz, device=device, dtype=torch.long)
        return hidden_last[idx_b, pos, :]

    def forward(self, input_ids, attention_mask=None, labels=None, cls_positions=None):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        hidden_states = outputs.hidden_states[-1] if outputs.hidden_states is not None else None
        cls_logits = None
        if hidden_states is not None:
            rep = self._select_repr(hidden_states, input_ids, attention_mask if attention_mask is not None else (input_ids != self.pad_token_id).long(), cls_positions)
            cls_logits = self.cls_head(rep)
        return outputs, cls_logits

# V6的精确数据处理
class V6DataProcessor:
    def __init__(self, vocab: Dict[str, int], max_length: int = 1024, num_classes: int = 10):
        self.vocab = vocab
        self.max_length = max_length
        self.num_classes = num_classes
        self.pad_id = vocab.get('<PAD>', 0)
        self.cls_id = vocab.get('<CLS>', 4)
        self.eos_id = vocab.get('<EOS>', 5)
        self.cls_tokens = {i: vocab.get(f'<CLS_{i}>', 506 + i) for i in range(num_classes)}

    def process_sequence(self, token_ids: List[int], label: int) -> Dict[str, Any]:
        if len(token_ids) > self.max_length:
            token_ids = token_ids[-self.max_length:]
        if len(token_ids) < self.max_length:
            token_ids = token_ids + [self.pad_id] * (self.max_length - len(token_ids))
        try:
            cls_pos = token_ids.index(self.cls_id)
        except ValueError:
            raise ValueError('CLS not found')
        target_token = self.cls_tokens[label]
        attn = [0 if t == self.pad_id else 1 for t in token_ids]
        return {
            'input_ids': torch.tensor(token_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attn, dtype=torch.long),
            'labels': torch.tensor([(-100 if t == self.pad_id else t) for t in token_ids], dtype=torch.long),
            'cls_position': cls_pos,
            'cls_label': label,
            'cls_target_token': target_token,
        }

    def load_and_process(self, path: str) -> List[Dict[str, Any]]:
        data: List[Dict[str, Any]] = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line.strip())
                if 'input_ids' in item:
                    token_ids = item['input_ids']
                else:
                    tokens = item.get('tokens')
                    if isinstance(tokens, str):
                        names = tokens.split()
                        token_ids = [self.vocab.get(t, self.vocab.get('<UNK>', 1)) for t in names]
                    else:
                        token_ids = tokens
                label = int(item.get('label', 0))
                try:
                    data.append(self.process_sequence(token_ids, label))
                except Exception:
                    continue
        return data

    @staticmethod
    def stratified_split(data: List[Dict[str, Any]], seed: int = 42, train_ratio: float = 0.8):
        import random
        rnd = random.Random(seed)
        buckets: Dict[int, List[Dict[str, Any]]] = {}
        for x in data:
            buckets.setdefault(int(x['cls_label']), []).append(x)
        train, val = [], []
        for k, items in buckets.items():
            rnd.shuffle(items)
            n = len(items)
            n_train = max(1, min(n-1, int(n * train_ratio))) if n > 1 else 1
            train.extend(items[:n_train])
            val.extend(items[n_train:])
        rnd.shuffle(train)
        rnd.shuffle(val)
        return train, val

class V6Dataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]]):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        return self.rows[idx]

# V6的精确训练器
class V6Trainer:
    def __init__(self, epochs=50):  # 设置50轮
        # V6配置
        self.epochs = epochs
        self.batch_size = 16
        self.learning_rate = 5e-5
        self.weight_decay = 0.01
        self.classification_loss_weight = 1.2
        self.lm_loss_weight = 0.03
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.scaler = GradScaler()
        self.best_acc = 0.0
        
        # 设置日志
        os.makedirs('outputs/v7_logs', exist_ok=True)
        ts = time.strftime('%Y%m%d_%H%M%S')
        log_file = f'outputs/v7_logs/v6_exact_50epochs_{ts}.log'
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s | %(levelname)s | %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler(sys.stdout)
            ],
            force=True
        )
        self.logger = logging.getLogger(__name__)

    def _load_vocab(self) -> Dict[str, int]:
        with open('data/generated_sequences_super_enhanced/vocab.json', 'r', encoding='utf-8') as f:
            return json.load(f)

    def _build_model(self) -> nn.Module:
        config = GPT2Config(
            n_layer=6,
            n_head=8,
            n_embd=384,
            n_positions=1024,
            vocab_size=516,
            resid_dropout=0.1,
            embd_dropout=0.1,
            attn_pdrop=0.1,
            output_hidden_states=True,
            output_attentions=True,
        )
        
        # V6的head_config
        class HeadConfig:
            cls_strategy = 'attn_pool'  # V6推荐的策略
            pad_token_id = 0
            eos_token_id = 5
            dropout = 0.1
        
        model = GPT2WithCLSHead(config, num_classes=10, head_config=HeadConfig())
        return model.to(self.device)

    def _make_loaders(self):
        vocab = self._load_vocab()
        proc = V6DataProcessor(vocab, max_length=1024, num_classes=10)
        data = proc.load_and_process('data/generated_sequences_super_enhanced/sequences_labels_v7_fixed.jsonl')
        train_rows, val_rows = V6DataProcessor.stratified_split(data, seed=42, train_ratio=0.8)
        
        train_ds = V6Dataset(train_rows)
        val_ds = V6Dataset(val_rows)
        
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False, num_workers=4, pin_memory=True)
        
        return train_loader, val_loader

    def _compute_loss(self, outputs, cls_logits, batch):
        seq_loss = outputs.loss
        target_labels = batch['cls_label'].to(self.device)
        ce = nn.CrossEntropyLoss()
        cls_loss = ce(cls_logits, target_labels)
        total = self.lm_loss_weight * seq_loss + self.classification_loss_weight * cls_loss
        return total, seq_loss.detach().item(), cls_loss.detach().item()

    def _validate(self, model: nn.Module, val_loader: DataLoader) -> float:
        model.eval()
        correct = 0
        total = 0
        per_class = Counter()
        per_class_correct = Counter()
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attn = batch['attention_mask'].to(self.device)
                cls_pos = batch['cls_position']
                labels = batch['cls_label'].to(self.device)
                
                outputs, cls_logits = model(input_ids=input_ids, attention_mask=attn, 
                                          labels=batch['labels'].to(self.device), cls_positions=cls_pos)
                preds = torch.argmax(cls_logits, dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                
                for y, p in zip(labels.tolist(), preds.tolist()):
                    per_class[y] += 1
                    if y == p:
                        per_class_correct[y] += 1
        
        acc = correct / total if total else 0.0
        
        # V6风格的每类准确率输出
        if total:
            parts = []
            for c in sorted(per_class.keys()):
                n = per_class[c]
                k = per_class_correct.get(c, 0)
                parts.append(f"{c}:{(k/n):.2f}")
            self.logger.info("Per-class acc: " + ", ".join(parts))
        
        return acc

    def train_one_epoch(self, model, train_loader, optimizer, scheduler):
        model.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch['input_ids'].to(self.device)
            attn = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            cls_pos = batch['cls_position']
            
            with autocast():
                outputs, cls_logits = model(input_ids=input_ids, attention_mask=attn, 
                                          labels=labels, cls_positions=cls_pos)
                loss, seq_l, cls_l = self._compute_loss(outputs, cls_logits, batch)
            
            optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(optimizer)
            self.scaler.update()
            scheduler.step()
            
            total_loss += loss.detach().item()
            
            # V6风格进度输出
            if (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(train_loader):
                self.logger.info(f"Progress - batch {batch_idx+1}/{len(train_loader)} | loss={loss.detach().item():.4f}")
        
        return total_loss / max(1, len(train_loader))

    def train(self):
        print("🚀 V6精确方式训练 (50轮)")
        print("基于GitHub拉取的v6真实代码")
        print("="*50)
        
        model = self._build_model()
        train_loader, val_loader = self._make_loaders()
        
        # V6的优化器设置
        optimizer = optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        
        # V6的学习率调度
        total_steps = self.epochs * len(train_loader)
        warmup_steps = max(10, int(total_steps * 0.2))
        
        class WarmupThenCosine(optim.lr_scheduler._LRScheduler):
            def __init__(self, opt, warmup, cosine_total, last_epoch=-1):
                self.warmup = warmup
                self.cosine_total = cosine_total
                super().__init__(opt, last_epoch)
            
            def get_lr(self):
                base_lrs = [g.get('initial_lr', g['lr']) for g in self.optimizer.param_groups]
                step = self.last_epoch + 1
                if step <= self.warmup:
                    scale = step / float(max(1, self.warmup))
                else:
                    t = min(step - self.warmup, self.cosine_total)
                    scale = 0.5 * (1 + math.cos(math.pi * t / float(max(1, self.cosine_total))))
                return [lr * scale for lr in base_lrs]
        
        for g in optimizer.param_groups:
            if 'initial_lr' not in g:
                g['initial_lr'] = g['lr']
        
        scheduler = WarmupThenCosine(optimizer, warmup_steps, total_steps - warmup_steps)
        
        print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")
        print(f"训练样本: {len(train_loader.dataset)}")
        print(f"验证样本: {len(val_loader.dataset)}")
        print(f"每轮步数: {len(train_loader)}")
        
        self.logger.info(f"V6 TRAIN start: epochs={self.epochs}, steps/epoch={len(train_loader)}")
        
        start = time.time()
        
        for epoch in range(self.epochs):
            loss = self.train_one_epoch(model, train_loader, optimizer, scheduler)
            val_acc = self._validate(model, val_loader)
            
            self.logger.info(f"Epoch {epoch+1}/{self.epochs} | loss={loss:.4f} | val_acc={val_acc:.4f}")
            
            if val_acc > self.best_acc:
                self.best_acc = val_acc
                
                # 保存最佳模型
                model_dir = "outputs/v7_models/v6_exact_50epochs_best"
                os.makedirs(model_dir, exist_ok=True)
                
                torch.save(model.state_dict(), os.path.join(model_dir, 'pytorch_model.bin'))
                
                config_dict = {
                    'model_type': 'GPT2WithCLSHead_V6Exact',
                    'vocab_size': 516,
                    'n_embd': 384,
                    'n_layer': 6,
                    'n_head': 8,
                    'num_classes': 10,
                    'cls_strategy': 'attn_pool',
                    'best_epoch': epoch + 1,
                    'best_val_accuracy': val_acc,
                    'training_epochs': self.epochs
                }
                
                with open(os.path.join(model_dir, 'config.json'), 'w') as f:
                    json.dump(config_dict, f, indent=2)
                
                print(f"🎉 新最佳模型 | Epoch {epoch+1} | 准确率: {val_acc:.4f}")
            
            print(f"Epoch {epoch+1}/50 完成 | 当前: {val_acc:.4f} | 最佳: {self.best_acc:.4f}")
        
        dur = time.time() - start
        self.logger.info(f"V6 TRAIN done in {dur/60:.2f} min | best_val_acc={self.best_acc:.4f}")
        
        print("\\n" + "="*50)
        print("🎉 V6精确方式50轮训练完成！")
        print(f"📊 最佳验证准确率: {self.best_acc:.4f}")
        print(f"⏱️ 总训练时间: {dur/60:.2f} 分钟")
        print(f"📁 最佳模型: outputs/v7_models/v6_exact_50epochs_best/")
        
        return self.best_acc

def main():
    trainer = V6Trainer(epochs=50)
    trainer.train()

if __name__ == "__main__":
    main()
