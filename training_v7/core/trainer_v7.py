#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V7训练器
专门用于GPT2WithCLSHead模型的分类任务训练
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import time
import os
import json
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
import logging

from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn, MofNCompleteColumn, BarColumn, TextColumn, TimeRemainingColumn
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

logger = logging.getLogger(__name__)
console = Console()

class V7Trainer:
    """
    V7专用训练器
    专注于图像分类任务的训练
    """
    
    def __init__(
        self,
        model,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        config: Dict[str, Any],
        device: torch.device
    ):
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config
        self.device = device
        
        # 训练状态
        self.current_epoch = 0
        self.best_val_acc = 0.0
        self.best_val_loss = float('inf')
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rate': []
        }
        
        # 设置优化器和调度器
        self.setup_optimizer()
        
        # 输出目录
        self.output_dir = config.get('output_dir', 'outputs/v7_models')
        self.checkpoint_dir = config.get('checkpoint_dir', 'outputs/v7_checkpoints')
        self.log_dir = config.get('log_dir', 'outputs/v7_logs')
        
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
    
    def setup_optimizer(self):
        """设置优化器和学习率调度器"""
        # 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.get('learning_rate', 3e-5),
            weight_decay=self.config.get('weight_decay', 0.01),
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # 学习率调度器
        num_epochs = self.config.get('num_epochs', 25)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs,
            eta_min=1e-6
        )
        
        logger.info(f"优化器设置完成: AdamW, lr={self.config.get('learning_rate', 3e-5)}")
    
    def compute_accuracy(self, logits: torch.Tensor, labels: torch.Tensor) -> float:
        """计算分类准确率"""
        predictions = torch.argmax(logits, dim=-1)
        correct = (predictions == labels).float()
        accuracy = correct.mean().item()
        return accuracy
    
    def compute_per_class_accuracy(self, logits: torch.Tensor, labels: torch.Tensor) -> Dict[int, float]:
        """计算每类的准确率"""
        predictions = torch.argmax(logits, dim=-1)
        per_class_acc = {}
        
        for class_id in range(10):
            class_mask = (labels == class_id)
            if class_mask.sum() > 0:
                class_correct = (predictions[class_mask] == labels[class_mask]).float()
                per_class_acc[class_id] = class_correct.mean().item()
            else:
                per_class_acc[class_id] = 0.0
        
        return per_class_acc
    
    def train_epoch(self, epoch: int) -> Tuple[float, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_accuracy = 0.0
        num_batches = len(self.train_dataloader)
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("•"),
            TimeElapsedColumn(),
            TextColumn("•"),
            TimeRemainingColumn(),
            console=console
        ) as progress:
            task = progress.add_task(
                f"[cyan]第 {epoch+1}/{self.config.get('num_epochs', 25)} 轮 - 训练",
                total=num_batches
            )
            
            for batch_idx, batch in enumerate(self.train_dataloader):
                # 数据移到设备
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # 前向传播
                self.optimizer.zero_grad()
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    cls_token_id=self.model.config.cls_token_id
                )
                
                loss = outputs['loss']
                logits = outputs['logits']
                
                # 反向传播
                loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=self.config.get('gradient_clip', 1.0)
                )
                
                self.optimizer.step()
                
                # 计算指标
                batch_acc = self.compute_accuracy(logits, labels)
                total_loss += loss.item()
                total_accuracy += batch_acc
                
                # 更新进度条
                progress.update(
                    task,
                    advance=1,
                    description=f"[cyan]第 {epoch+1}/{self.config.get('num_epochs', 25)} 轮 - 训练 Loss: {loss.item():.4f} Acc: {batch_acc:.3f}"
                )
        
        avg_loss = total_loss / num_batches
        avg_accuracy = total_accuracy / num_batches
        
        return avg_loss, avg_accuracy
    
    def validate_epoch(self, epoch: int) -> Tuple[float, float, Dict[int, float]]:
        """验证一个epoch"""
        self.model.eval()
        total_loss = 0.0
        total_accuracy = 0.0
        all_logits = []
        all_labels = []
        num_batches = len(self.val_dataloader)
        
        with torch.no_grad():
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TextColumn("•"),
                TimeElapsedColumn(),
                console=console
            ) as progress:
                task = progress.add_task(
                    f"[yellow]第 {epoch+1}/{self.config.get('num_epochs', 25)} 轮 - 验证",
                    total=num_batches
                )
                
                for batch_idx, batch in enumerate(self.val_dataloader):
                    # 数据移到设备
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    labels = batch['labels'].to(self.device)
                    
                    # 前向传播
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        cls_token_id=self.model.config.cls_token_id
                    )
                    
                    loss = outputs['loss']
                    logits = outputs['logits']
                    
                    # 收集结果
                    batch_acc = self.compute_accuracy(logits, labels)
                    total_loss += loss.item()
                    total_accuracy += batch_acc
                    
                    all_logits.append(logits.cpu())
                    all_labels.append(labels.cpu())
                    
                    # 更新进度条
                    progress.update(
                        task,
                        advance=1,
                        description=f"[yellow]第 {epoch+1}/{self.config.get('num_epochs', 25)} 轮 - 验证 Loss: {loss.item():.4f} Acc: {batch_acc:.3f}"
                    )
        
        # 计算整体指标
        avg_loss = total_loss / num_batches
        avg_accuracy = total_accuracy / num_batches
        
        # 计算每类准确率
        all_logits = torch.cat(all_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        per_class_acc = self.compute_per_class_accuracy(all_logits, all_labels)
        
        return avg_loss, avg_accuracy, per_class_acc
    
    def save_checkpoint(self, epoch: int, train_loss: float, val_loss: float, val_acc: float):
        """保存训练检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'best_val_acc': self.best_val_acc,
            'best_val_loss': self.best_val_loss,
            'training_history': self.training_history,
            'config': self.config,
            'timestamp': datetime.now().isoformat()
        }
        
        checkpoint_path = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch}.pt')
        torch.save(checkpoint, checkpoint_path)
        
        # 保存最新检查点
        latest_path = os.path.join(self.checkpoint_dir, 'checkpoint_latest.pt')
        torch.save(checkpoint, latest_path)
        
        logger.info(f"检查点已保存: {checkpoint_path}")
    
    def save_best_model(self, epoch: int, val_acc: float, val_loss: float):
        """保存最佳模型"""
        best_model_dir = os.path.join(self.output_dir, 'best_model')
        os.makedirs(best_model_dir, exist_ok=True)
        
        # 保存模型权重
        model_path = os.path.join(best_model_dir, 'pytorch_model.bin')
        torch.save(self.model.state_dict(), model_path)
        
        # 保存配置
        config_path = os.path.join(best_model_dir, 'config.json')
        model_config = {
            'model_type': 'GPT2WithCLSHead',
            'architecture': 'GPT2WithCLSHead',
            'vocab_size': self.model.config.vocab_size,
            'n_embd': self.model.config.n_embd,
            'n_layer': self.model.config.n_layer,
            'n_head': self.model.config.n_head,
            'n_positions': self.model.config.n_positions,
            'num_classes': self.model.config.num_classes,
            'use_attention_pooling': self.model.config.use_attention_pooling,
            'classifier_dropout': self.model.config.classifier_dropout,
            'task_type': 'image_classification',
            'best_epoch': epoch,
            'best_val_accuracy': val_acc,
            'best_val_loss': val_loss,
            'training_config': self.config,
            'saved_at': datetime.now().isoformat()
        }
        
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(model_config, f, indent=2, ensure_ascii=False)
        
        logger.info(f"最佳模型已保存: {best_model_dir}")
        logger.info(f"验证准确率: {val_acc:.4f}, 验证损失: {val_loss:.4f}")
    
    def display_training_stats(self, epoch: int, train_loss: float, train_acc: float, 
                             val_loss: float, val_acc: float, per_class_acc: Dict[int, float],
                             elapsed_time: str, eta: str):
        """显示训练统计信息"""
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("指标", style="cyan", no_wrap=True)
        table.add_column("数值", style="yellow")
        
        table.add_row("轮次", f"{epoch+1}/{self.config.get('num_epochs', 25)}")
        table.add_row("训练损失", f"{train_loss:.4f}")
        table.add_row("验证损失", f"{val_loss:.4f}")
        table.add_row("训练准确率", f"{train_acc:.3f}")
        table.add_row("验证准确率", f"{val_acc:.3f}")
        table.add_row("最佳验证准确率", f"{self.best_val_acc:.3f}")
        table.add_row("学习率", f"{self.scheduler.get_last_lr()[0]:.2e}")
        table.add_row("已用时间", elapsed_time)
        table.add_row("预计剩余", eta)
        
        console.print(Panel(table, title=f"[bold green]V7训练进度 - 第 {epoch+1} 轮[/bold green]", 
                           border_style="green"))
        
        # 显示每类准确率
        class_table = Table(show_header=True, header_style="bold blue")
        class_table.add_column("数字类别", style="cyan")
        class_table.add_column("准确率", style="yellow")
        
        for class_id in range(10):
            acc = per_class_acc.get(class_id, 0.0)
            class_table.add_row(f"数字 {class_id}", f"{acc:.3f}")
        
        console.print(Panel(class_table, title="[bold blue]每类准确率[/bold blue]", 
                           border_style="blue"))
    
    def train(self) -> Dict[str, Any]:
        """执行完整的训练过程"""
        num_epochs = self.config.get('num_epochs', 25)
        start_time = time.time()
        
        console.print(Panel(
            f"[bold blue]开始V7训练[/bold blue]\n"
            f"模型: GPT2WithCLSHead\n"
            f"任务: 图像分类 (10类)\n"
            f"训练样本: {len(self.train_dataloader.dataset)}\n"
            f"验证样本: {len(self.val_dataloader.dataset)}\n"
            f"总轮数: {num_epochs}\n"
            f"批次大小: {self.config.get('batch_size', 16)}\n"
            f"设备: {self.device}",
            title="V7训练配置", 
            border_style="blue"
        ))
        
        for epoch in range(num_epochs):
            epoch_start_time = time.time()
            
            # 训练阶段
            train_loss, train_acc = self.train_epoch(epoch)
            
            # 验证阶段
            val_loss, val_acc, per_class_acc = self.validate_epoch(epoch)
            
            # 更新训练历史
            self.training_history['train_loss'].append(train_loss)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['train_acc'].append(train_acc)
            self.training_history['val_acc'].append(val_acc)
            self.training_history['learning_rate'].append(self.scheduler.get_last_lr()[0])
            
            # 计算时间统计
            epoch_time = time.time() - epoch_start_time
            total_elapsed = time.time() - start_time
            remaining_epochs = num_epochs - epoch - 1
            eta = remaining_epochs * (total_elapsed / (epoch + 1))
            
            elapsed_str = f"{int(total_elapsed // 60)}:{int(total_elapsed % 60):02d}"
            eta_str = f"{int(eta // 60)}:{int(eta % 60):02d}"
            
            # 显示统计信息
            self.display_training_stats(
                epoch, train_loss, train_acc, val_loss, val_acc,
                per_class_acc, elapsed_str, eta_str
            )
            
            # 保存检查点
            self.save_checkpoint(epoch, train_loss, val_loss, val_acc)
            
            # 保存最佳模型
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_val_loss = val_loss
                self.save_best_model(epoch, val_acc, val_loss)
                console.print(f"[green]🎉 新的最佳模型！验证准确率: {val_acc:.4f}[/green]")
            
            # 更新学习率
            self.scheduler.step()
            
            # 记录详细日志
            self.log_epoch_results(epoch, train_loss, train_acc, val_loss, val_acc, per_class_acc)
            
            console.print("─" * 80)
        
        # 训练完成
        total_time = time.time() - start_time
        final_results = {
            'total_epochs': num_epochs,
            'best_val_accuracy': self.best_val_acc,
            'best_val_loss': self.best_val_loss,
            'final_train_loss': train_loss,
            'final_val_loss': val_loss,
            'final_train_acc': train_acc,
            'final_val_acc': val_acc,
            'total_training_time': total_time,
            'training_history': self.training_history,
            'per_class_accuracy': per_class_acc
        }
        
        # 保存训练结果
        self.save_final_results(final_results)
        
        console.print(Panel(
            f"[bold green]🎉 V7训练完成！[/bold green]\n\n"
            f"📊 最佳验证准确率: {self.best_val_acc:.4f}\n"
            f"📉 最佳验证损失: {self.best_val_loss:.4f}\n"
            f"⏱️ 总训练时间: {int(total_time // 60)}:{int(total_time % 60):02d}\n"
            f"📁 最佳模型: {self.output_dir}/best_model/\n"
            f"📋 训练日志: {self.log_dir}/",
            title="训练完成", 
            border_style="green"
        ))
        
        return final_results
    
    def log_epoch_results(self, epoch: int, train_loss: float, train_acc: float,
                         val_loss: float, val_acc: float, per_class_acc: Dict[int, float]):
        """记录详细的epoch结果"""
        log_file = os.path.join(self.log_dir, f'v7_training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
        
        log_entry = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_accuracy': train_acc,
            'val_loss': val_loss,
            'val_accuracy': val_acc,
            'per_class_accuracy': per_class_acc,
            'learning_rate': self.scheduler.get_last_lr()[0],
            'is_best': val_acc > self.best_val_acc,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
    
    def save_final_results(self, results: Dict[str, Any]):
        """保存最终训练结果"""
        results_file = os.path.join(self.log_dir, f'v7_final_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"最终结果已保存: {results_file}")

def load_checkpoint(checkpoint_path: str, model, optimizer, scheduler) -> Dict[str, Any]:
    """加载训练检查点"""
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        logger.info(f"从检查点恢复训练: epoch {checkpoint['epoch']}")
        return checkpoint
    
    return None

if __name__ == "__main__":
    # 测试训练器
    print("V7训练器模块测试")
    print("请在主训练脚本中使用此训练器")
