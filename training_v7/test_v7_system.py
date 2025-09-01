#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V7系统测试脚本
验证所有V7组件是否正常工作
"""

import os
import sys
import torch
import logging
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# 添加模块路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'core'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'config'))

console = Console()
logging.basicConfig(level=logging.INFO)

def test_imports():
    """测试模块导入"""
    console.print("[cyan]🔄 测试模块导入...[/cyan]")
    
    try:
        from core.model_v7 import GPT2WithCLSHead, create_v7_model
        from core.trainer_v7 import V7Trainer
        from core.data_processor_v7 import create_v7_dataloaders
        from config.v7_config import load_v7_config, create_default_v7_config
        
        console.print("[green]✅ 所有模块导入成功[/green]")
        return True
    except Exception as e:
        console.print(f"[red]❌ 模块导入失败: {e}[/red]")
        return False

def test_config_system():
    """测试配置系统"""
    console.print("[cyan]🔄 测试配置系统...[/cyan]")
    
    try:
        from config.v7_config import create_default_v7_config
        
        config = create_default_v7_config()
        is_valid = config.validate()
        
        if is_valid:
            console.print("[green]✅ 配置系统测试成功[/green]")
            return True
        else:
            console.print("[red]❌ 配置验证失败[/red]")
            return False
            
    except Exception as e:
        console.print(f"[red]❌ 配置系统测试失败: {e}[/red]")
        return False

def test_data_loading():
    """测试数据加载"""
    console.print("[cyan]🔄 测试数据加载...[/cyan]")
    
    try:
        from core.data_processor_v7 import create_v7_dataloaders
        
        train_dl, val_dl, info = create_v7_dataloaders(
            data_path="data/generated_sequences_super_enhanced/sequences_labels_fixed.jsonl",
            vocab_path="data/generated_sequences_super_enhanced/vocab.json",
            batch_size=4,
            num_workers=0  # 测试时不使用多进程
        )
        
        # 测试一个batch
        batch = next(iter(train_dl))
        
        console.print("[green]✅ 数据加载测试成功[/green]")
        console.print(f"   训练样本: {info['train_samples']}")
        console.print(f"   验证样本: {info['val_samples']}")
        console.print(f"   Batch shape: {batch['input_ids'].shape}")
        console.print(f"   CLS positions: {batch['cls_position']}")
        
        return True, info
        
    except Exception as e:
        console.print(f"[red]❌ 数据加载测试失败: {e}[/red]")
        import traceback
        traceback.print_exc()
        return False, None

def test_model_creation():
    """测试模型创建"""
    console.print("[cyan]🔄 测试模型创建...[/cyan]")
    
    try:
        from core.model_v7 import create_v7_model
        
        model = create_v7_model(vocab_size=516, num_classes=10)
        
        # 测试前向传播
        batch_size = 2
        seq_len = 100
        
        input_ids = torch.randint(0, 516, (batch_size, seq_len))
        input_ids[:, 50] = 4  # 设置<CLS>位置
        attention_mask = torch.ones(batch_size, seq_len)
        labels = torch.randint(0, 10, (batch_size,))
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        console.print("[green]✅ 模型创建和前向传播测试成功[/green]")
        console.print(f"   参数数量: {sum(p.numel() for p in model.parameters()):,}")
        console.print(f"   Loss: {outputs['loss']:.4f}")
        console.print(f"   Logits shape: {outputs['logits'].shape}")
        
        return True, model
        
    except Exception as e:
        console.print(f"[red]❌ 模型测试失败: {e}[/red]")
        import traceback
        traceback.print_exc()
        return False, None

def test_integration():
    """测试系统集成"""
    console.print("[cyan]🔄 测试系统集成...[/cyan]")
    
    try:
        # 测试完整流程
        from config.v7_config import create_default_v7_config
        from core.data_processor_v7 import create_v7_dataloaders
        from core.model_v7 import GPT2WithCLSHead
        from core.trainer_v7 import V7Trainer
        from transformers import GPT2Config
        
        # 创建配置
        config = create_default_v7_config()
        
        # 创建数据加载器（小批次测试）
        train_dl, val_dl, info = create_v7_dataloaders(
            data_path=config.data.train_data_path,
            vocab_path=config.data.vocab_path,
            batch_size=2,
            num_workers=0
        )
        
        # 创建模型
        gpt2_config = GPT2Config(
            vocab_size=info['vocab_size'],
            n_embd=config.model.n_embd,
            n_layer=config.model.n_layer,
            n_head=config.model.n_head,
            n_positions=config.model.n_positions
        )
        gpt2_config.num_classes = config.model.num_classes
        gpt2_config.use_attention_pooling = config.model.use_attention_pooling
        gpt2_config.cls_token_id = config.model.cls_token_id
        
        model = GPT2WithCLSHead(gpt2_config, num_classes=config.model.num_classes)
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        
        # 测试一个训练步骤
        model.train()
        batch = next(iter(train_dl))
        
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs['loss']
        logits = outputs['logits']
        
        console.print("[green]✅ 系统集成测试成功[/green]")
        console.print(f"   训练损失: {loss.item():.4f}")
        console.print(f"   输出维度: {logits.shape}")
        console.print(f"   CLS位置: {outputs['cls_positions']}")
        
        return True
        
    except Exception as e:
        console.print(f"[red]❌ 系统集成测试失败: {e}[/red]")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    console.print(Panel(
        "[bold blue]V7系统完整性测试[/bold blue]\n"
        "验证所有V7组件是否正常工作",
        title="V7系统测试",
        border_style="blue"
    ))
    
    tests = [
        ("模块导入", test_imports),
        ("配置系统", test_config_system),
        ("数据加载", lambda: test_data_loading()[0]),
        ("模型创建", lambda: test_model_creation()[0]),
        ("系统集成", test_integration)
    ]
    
    results = []
    for test_name, test_func in tests:
        console.print(f"\n{'='*60}")
        console.print(f"[bold yellow]测试: {test_name}[/bold yellow]")
        
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            console.print(f"[red]测试异常: {e}[/red]")
            results.append((test_name, False))
    
    # 显示测试结果总结
    console.print(f"\n{'='*60}")
    console.print("[bold magenta]测试结果总结[/bold magenta]")
    
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("测试项目", style="cyan")
    table.add_column("结果", style="yellow")
    
    all_passed = True
    for test_name, success in results:
        status = "[green]✅ 通过[/green]" if success else "[red]❌ 失败[/red]"
        table.add_row(test_name, status)
        if not success:
            all_passed = False
    
    console.print(table)
    
    if all_passed:
        console.print(Panel(
            "[bold green]🎉 所有测试通过！[/bold green]\n"
            "V7系统已准备就绪，可以开始训练：\n\n"
            "[bold cyan]python train_v7_correct.py[/bold cyan]",
            title="测试完成",
            border_style="green"
        ))
    else:
        console.print(Panel(
            "[bold red]❌ 部分测试失败[/bold red]\n"
            "请检查错误信息并修复问题",
            title="测试完成",
            border_style="red"
        ))

if __name__ == "__main__":
    main()
