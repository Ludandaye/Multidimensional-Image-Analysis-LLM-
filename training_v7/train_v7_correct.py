#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V7正确的训练脚本
按照原本的V7设计思路：GPT2WithCLSHead + 图像分类任务
"""

import os
import sys
import torch
import argparse
import logging
import random
import numpy as np
from datetime import datetime

# 添加模块路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'core'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'config'))

from core.model_v7 import GPT2WithCLSHead, V7ModelConfig
from core.trainer_v7 import V7Trainer
from core.data_processor_v7 import create_v7_dataloaders
from config.v7_config import load_v7_config, create_default_v7_config

from rich.console import Console
from rich.panel import Panel

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f'v7_training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    ]
)
logger = logging.getLogger(__name__)
console = Console()

def set_random_seed(seed: int = 42):
    """设置随机种子确保可重现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"随机种子设置为: {seed}")

def setup_device(device_config: str = "auto") -> torch.device:
    """设置训练设备"""
    if device_config == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"使用GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            device = torch.device("cpu")
            logger.info("使用CPU训练")
    else:
        device = torch.device(device_config)
        logger.info(f"使用指定设备: {device}")
    
    return device

def create_v7_model_from_config(config) -> GPT2WithCLSHead:
    """根据配置创建V7模型"""
    model_config = V7ModelConfig(
        vocab_size=config.model.vocab_size,
        n_embd=config.model.n_embd,
        n_layer=config.model.n_layer,
        n_head=config.model.n_head,
        n_positions=config.model.n_positions,
        num_classes=config.model.num_classes,
        use_attention_pooling=config.model.use_attention_pooling,
        classifier_dropout=config.model.classifier_dropout
    )
    
    # 转换为GPT2Config格式
    from transformers import GPT2Config
    gpt2_config = GPT2Config(
        vocab_size=model_config.vocab_size,
        n_embd=model_config.n_embd,
        n_layer=model_config.n_layer,
        n_head=model_config.n_head,
        n_positions=model_config.n_positions,
        pad_token_id=model_config.pad_token_id,
        eos_token_id=model_config.eos_token_id
    )
    
    # 添加V7特有属性
    gpt2_config.num_classes = model_config.num_classes
    gpt2_config.use_attention_pooling = model_config.use_attention_pooling
    gpt2_config.classifier_dropout = model_config.classifier_dropout
    gpt2_config.cls_token_id = model_config.cls_token_id
    
    model = GPT2WithCLSHead(gpt2_config, num_classes=model_config.num_classes)
    
    return model

def main():
    """主训练函数"""
    parser = argparse.ArgumentParser(description='V7图像分类模型训练')
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    parser.add_argument('--data_path', type=str, default=None, help='训练数据路径')
    parser.add_argument('--vocab_path', type=str, default=None, help='词汇表路径')
    parser.add_argument('--batch_size', type=int, default=None, help='批次大小')
    parser.add_argument('--num_epochs', type=int, default=None, help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=None, help='学习率')
    parser.add_argument('--device', type=str, default=None, help='设备选择')
    parser.add_argument('--experiment_name', type=str, default=None, help='实验名称')
    
    args = parser.parse_args()
    
    # 加载配置
    if args.config:
        config = load_v7_config(args.config)
    else:
        config = create_default_v7_config()
    
    # 命令行参数覆盖配置
    if args.data_path:
        config.data.train_data_path = args.data_path
    if args.vocab_path:
        config.data.vocab_path = args.vocab_path
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.num_epochs:
        config.training.num_epochs = args.num_epochs
    if args.learning_rate:
        config.training.learning_rate = args.learning_rate
    if args.device:
        config.device = args.device
    if args.experiment_name:
        config.experiment_name = args.experiment_name
    
    # 验证配置
    if not config.validate():
        logger.error("配置验证失败，退出训练")
        return
    
    # 设置随机种子
    set_random_seed(config.random_seed)
    
    # 设置设备
    device = setup_device(config.device)
    
    # 显示训练开始信息
    console.print(Panel(
        f"[bold blue]V7训练系统启动[/bold blue]\n\n"
        f"🎯 任务类型: 图像分类 (手写数字0-9)\n"
        f"🏗️ 模型架构: GPT2WithCLSHead\n"
        f"📊 数据集: {config.data.train_data_path}\n"
        f"📝 词汇表: {config.data.vocab_path}\n"
        f"🖥️ 设备: {device}\n"
        f"📦 批次大小: {config.training.batch_size}\n"
        f"🔄 训练轮数: {config.training.num_epochs}\n"
        f"📈 学习率: {config.training.learning_rate}\n"
        f"🎲 随机种子: {config.random_seed}",
        title="V7训练配置",
        border_style="blue"
    ))
    
    try:
        # 创建数据加载器
        console.print("[cyan]🔄 创建数据加载器...[/cyan]")
        train_dataloader, val_dataloader, dataset_info = create_v7_dataloaders(
            data_path=config.data.train_data_path,
            vocab_path=config.data.vocab_path,
            batch_size=config.training.batch_size,
            max_length=config.training.max_length,
            train_split=config.training.train_split,
            random_seed=config.random_seed,
            num_workers=config.training.num_workers
        )
        
        console.print(f"[green]✅ 数据加载器创建完成[/green]")
        console.print(f"   训练样本: {dataset_info['train_samples']}")
        console.print(f"   验证样本: {dataset_info['val_samples']}")
        console.print(f"   词汇表大小: {dataset_info['vocab_size']}")
        
        # 更新模型配置中的词汇表大小
        config.model.vocab_size = dataset_info['vocab_size']
        
        # 创建模型
        console.print("[cyan]🔄 创建V7模型...[/cyan]")
        model = create_v7_model_from_config(config)
        model.to(device)
        
        param_count = sum(p.numel() for p in model.parameters())
        console.print(f"[green]✅ V7模型创建完成[/green]")
        console.print(f"   参数数量: {param_count:,}")
        console.print(f"   模型大小: {param_count * 4 / 1e6:.1f} MB")
        
        # 创建训练器
        console.print("[cyan]🔄 初始化V7训练器...[/cyan]")
        trainer_config = {
            'batch_size': config.training.batch_size,
            'num_epochs': config.training.num_epochs,
            'learning_rate': config.training.learning_rate,
            'weight_decay': config.training.weight_decay,
            'gradient_clip': config.training.gradient_clip,
            'output_dir': config.output.output_dir,
            'checkpoint_dir': config.output.checkpoint_dir,
            'log_dir': config.output.log_dir
        }
        
        trainer = V7Trainer(
            model=model,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            config=trainer_config,
            device=device
        )
        
        console.print("[green]✅ V7训练器初始化完成[/green]")
        
        # 开始训练
        console.print("\n[bold yellow]🚀 开始V7训练...[/bold yellow]\n")
        
        training_results = trainer.train()
        
        # 显示最终结果
        console.print(Panel(
            f"[bold green]🎉 V7训练成功完成！[/bold green]\n\n"
            f"📊 最终结果:\n"
            f"   最佳验证准确率: {training_results['best_val_accuracy']:.4f}\n"
            f"   最佳验证损失: {training_results['best_val_loss']:.4f}\n"
            f"   总训练时间: {int(training_results['total_training_time'] // 60)}:{int(training_results['total_training_time'] % 60):02d}\n\n"
            f"📁 输出文件:\n"
            f"   最佳模型: {config.output.output_dir}/best_model/\n"
            f"   训练日志: {config.output.log_dir}/\n"
            f"   检查点: {config.output.checkpoint_dir}/\n\n"
            f"🚀 推理测试:\n"
            f"   python inference_v7.py --model_path {config.output.output_dir}/best_model",
            title="V7训练完成",
            border_style="green"
        ))
        
        # 保存最终配置
        final_config_path = os.path.join(config.output.log_dir, f'final_config_{datetime.now().strftime("%Y%m%d_%H%M%S")}.yaml')
        config.save(final_config_path)
        
        logger.info("V7训练流程完全完成！")
        
    except KeyboardInterrupt:
        console.print("\n[yellow]⚠️ 训练被用户中断[/yellow]")
        logger.info("训练被用户中断")
    except Exception as e:
        console.print(f"\n[red]❌ 训练失败: {e}[/red]")
        logger.error(f"训练失败: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    main()
