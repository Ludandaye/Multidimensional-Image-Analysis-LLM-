#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V7推理脚本
专门用于GPT2WithCLSHead模型的图像分类推理
"""

import os
import sys
import torch
import json
import argparse
import logging
from typing import List, Dict, Any, Tuple
import numpy as np

# 添加模块路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'core'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'config'))

from core.model_v7 import GPT2WithCLSHead
from core.data_processor_v7 import V7ImageClassificationDataset

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

logger = logging.getLogger(__name__)
console = Console()

class V7Inferencer:
    """V7推理器"""
    
    def __init__(self, model_path: str, vocab_path: str, device: torch.device):
        self.device = device
        self.model_path = model_path
        
        # 加载词汇表
        with open(vocab_path, 'r', encoding='utf-8') as f:
            self.vocab = json.load(f)
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        
        # 加载模型
        self.model = self.load_model()
        self.model.to(device)
        self.model.eval()
        
        logger.info(f"V7推理器初始化完成")
        logger.info(f"模型路径: {model_path}")
        logger.info(f"词汇表大小: {len(self.vocab)}")
    
    def load_model(self) -> GPT2WithCLSHead:
        """加载训练好的V7模型"""
        # 加载配置
        config_path = os.path.join(self.model_path, 'config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                model_config = json.load(f)
        else:
            raise FileNotFoundError(f"模型配置文件不存在: {config_path}")
        
        # 创建模型配置
        from transformers import GPT2Config
        gpt2_config = GPT2Config(
            vocab_size=model_config['vocab_size'],
            n_embd=model_config['n_embd'],
            n_layer=model_config['n_layer'],
            n_head=model_config['n_head'],
            n_positions=model_config['n_positions']
        )
        
        # 添加V7特有属性
        gpt2_config.num_classes = model_config['num_classes']
        gpt2_config.use_attention_pooling = model_config['use_attention_pooling']
        gpt2_config.classifier_dropout = model_config['classifier_dropout']
        gpt2_config.cls_token_id = model_config.get('cls_token_id', 4)
        
        # 创建模型
        model = GPT2WithCLSHead(gpt2_config, num_classes=model_config['num_classes'])
        
        # 加载权重
        weights_path = os.path.join(self.model_path, 'pytorch_model.bin')
        if os.path.exists(weights_path):
            state_dict = torch.load(weights_path, map_location='cpu')
            model.load_state_dict(state_dict)
            logger.info(f"模型权重加载成功: {weights_path}")
        else:
            raise FileNotFoundError(f"模型权重文件不存在: {weights_path}")
        
        return model
    
    def tokens_to_ids(self, tokens_str: str) -> List[int]:
        """将token字符串转换为ID列表"""
        token_ids = []
        for token in tokens_str.split():
            if token in self.vocab:
                token_ids.append(self.vocab[token])
            else:
                token_ids.append(self.vocab.get('<UNK>', 1))
                logger.warning(f"未知token: {token}")
        return token_ids
    
    def preprocess_sequence(self, tokens_str: str, max_length: int = 1024) -> Dict[str, torch.Tensor]:
        """预处理输入序列"""
        # 转换为token IDs
        token_ids = self.tokens_to_ids(tokens_str)
        
        # 找到<CLS>位置
        cls_token_id = self.vocab.get('<CLS>', 4)
        try:
            cls_position = token_ids.index(cls_token_id)
        except ValueError:
            raise ValueError(f"输入序列中未找到<CLS>token")
        
        # 截断和填充
        if len(token_ids) > max_length:
            # 左截断保尾
            token_ids = token_ids[-max_length:]
            # 重新找<CLS>位置
            try:
                cls_position = token_ids.index(cls_token_id)
            except ValueError:
                # 如果<CLS>被截断，在开头添加
                token_ids = [cls_token_id] + token_ids[:-1]
                cls_position = 0
        
        original_length = len(token_ids)
        if len(token_ids) < max_length:
            pad_token_id = self.vocab.get('<PAD>', 0)
            token_ids = token_ids + [pad_token_id] * (max_length - len(token_ids))
        
        # 创建attention_mask
        attention_mask = [1] * original_length + [0] * (max_length - original_length)
        
        return {
            'input_ids': torch.tensor([token_ids], dtype=torch.long),
            'attention_mask': torch.tensor([attention_mask], dtype=torch.long),
            'cls_position': cls_position
        }
    
    def predict(self, tokens_str: str) -> Dict[str, Any]:
        """对单个序列进行预测"""
        # 预处理
        inputs = self.preprocess_sequence(tokens_str)
        
        # 移到设备
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        # 推理
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                cls_token_id=self.vocab.get('<CLS>', 4)
            )
        
        logits = outputs['logits'][0]  # [num_classes]
        probabilities = torch.softmax(logits, dim=-1)
        
        # 获取预测结果
        predicted_class = torch.argmax(logits).item()
        confidence = probabilities[predicted_class].item()
        
        # 获取所有类别的概率
        class_probs = {i: probabilities[i].item() for i in range(10)}
        
        return {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'class_probabilities': class_probs,
            'cls_position': inputs['cls_position'],
            'logits': logits.cpu().numpy().tolist()
        }
    
    def batch_predict(self, data_path: str) -> List[Dict[str, Any]]:
        """批量预测"""
        # 加载数据
        dataset = V7ImageClassificationDataset(
            data_path=data_path,
            vocab_path=os.path.join(os.path.dirname(data_path), 'vocab.json'),
            max_length=1024
        )
        
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=32,
            shuffle=False,
            num_workers=4
        )
        
        results = []
        all_predictions = []
        all_labels = []
        
        console.print(f"[cyan]🔄 批量推理 {len(dataset)} 个样本...[/cyan]")
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="推理进度"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    cls_token_id=self.vocab.get('<CLS>', 4)
                )
                
                logits = outputs['logits']
                probabilities = torch.softmax(logits, dim=-1)
                predictions = torch.argmax(logits, dim=-1)
                
                # 收集结果
                for i in range(len(predictions)):
                    result = {
                        'sample_id': batch['sample_id'][i].item(),
                        'true_label': labels[i].item(),
                        'predicted_label': predictions[i].item(),
                        'confidence': probabilities[i, predictions[i]].item(),
                        'class_probabilities': probabilities[i].cpu().numpy().tolist()
                    }
                    results.append(result)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # 计算整体准确率
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        overall_accuracy = (all_predictions == all_labels).mean()
        
        # 计算每类准确率
        per_class_acc = {}
        for class_id in range(10):
            class_mask = (all_labels == class_id)
            if class_mask.sum() > 0:
                class_acc = (all_predictions[class_mask] == all_labels[class_mask]).mean()
                per_class_acc[class_id] = float(class_acc)
            else:
                per_class_acc[class_id] = 0.0
        
        console.print(f"[green]✅ 批量推理完成[/green]")
        console.print(f"   整体准确率: {overall_accuracy:.4f}")
        console.print(f"   每类准确率: {per_class_acc}")
        
        return results, {
            'overall_accuracy': float(overall_accuracy),
            'per_class_accuracy': per_class_acc,
            'total_samples': len(results)
        }

def main():
    """主推理函数"""
    parser = argparse.ArgumentParser(description='V7图像分类模型推理')
    parser.add_argument('--model_path', type=str, required=True, help='模型路径')
    parser.add_argument('--vocab_path', type=str, default=None, help='词汇表路径')
    parser.add_argument('--data_path', type=str, default=None, help='测试数据路径（批量推理）')
    parser.add_argument('--device', type=str, default='auto', help='设备选择')
    parser.add_argument('--interactive', action='store_true', help='交互式推理模式')
    
    args = parser.parse_args()
    
    # 设备选择
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    # 词汇表路径
    if args.vocab_path is None:
        args.vocab_path = os.path.join(os.path.dirname(args.model_path), '..', 'data', 'generated_sequences_super_enhanced', 'vocab.json')
        if not os.path.exists(args.vocab_path):
            args.vocab_path = 'data/generated_sequences_super_enhanced/vocab.json'
    
    console.print(Panel(
        f"[bold blue]V7推理系统[/bold blue]\n"
        f"模型路径: {args.model_path}\n"
        f"词汇表: {args.vocab_path}\n"
        f"设备: {device}",
        title="推理配置",
        border_style="blue"
    ))
    
    try:
        # 创建推理器
        inferencer = V7Inferencer(args.model_path, args.vocab_path, device)
        
        if args.interactive:
            # 交互式推理
            console.print("[yellow]进入交互式推理模式（输入 'quit' 退出）[/yellow]")
            
            while True:
                user_input = input("\n请输入token序列: ").strip()
                if user_input.lower() == 'quit':
                    break
                
                try:
                    result = inferencer.predict(user_input)
                    
                    # 显示结果
                    table = Table(show_header=True, header_style="bold magenta")
                    table.add_column("数字", style="cyan")
                    table.add_column("概率", style="yellow")
                    table.add_column("状态", style="green")
                    
                    for digit in range(10):
                        prob = result['class_probabilities'][digit]
                        status = "✅ 预测" if digit == result['predicted_class'] else ""
                        table.add_row(str(digit), f"{prob:.4f}", status)
                    
                    console.print(f"\n[bold green]预测结果: 数字 {result['predicted_class']}[/bold green]")
                    console.print(f"[bold green]置信度: {result['confidence']:.4f}[/bold green]")
                    console.print(table)
                    
                except Exception as e:
                    console.print(f"[red]推理失败: {e}[/red]")
        
        elif args.data_path:
            # 批量推理
            console.print(f"[cyan]开始批量推理: {args.data_path}[/cyan]")
            
            results, stats = inferencer.batch_predict(args.data_path)
            
            # 显示统计结果
            table = Table(show_header=True, header_style="bold magenta")
            table.add_column("数字", style="cyan")
            table.add_column("准确率", style="yellow")
            
            for digit in range(10):
                acc = stats['per_class_accuracy'][digit]
                table.add_row(str(digit), f"{acc:.4f}")
            
            console.print(Panel(
                f"[bold green]批量推理完成[/bold green]\n"
                f"总样本数: {stats['total_samples']}\n"
                f"整体准确率: {stats['overall_accuracy']:.4f}",
                title="推理结果",
                border_style="green"
            ))
            console.print(table)
            
            # 保存详细结果
            results_file = f"inference_results_{len(results)}_samples.json"
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'statistics': stats,
                    'detailed_results': results
                }, f, indent=2, ensure_ascii=False)
            
            console.print(f"[green]详细结果已保存: {results_file}[/green]")
        
        else:
            console.print("[yellow]请指定 --interactive 或 --data_path 参数[/yellow]")
    
    except Exception as e:
        console.print(f"[red]推理失败: {e}[/red]")
        import traceback
        traceback.print_exc()

def test_model_loading(model_path: str, vocab_path: str):
    """测试模型加载"""
    console.print("[cyan]🔄 测试模型加载...[/cyan]")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        inferencer = V7Inferencer(model_path, vocab_path, device)
        console.print("[green]✅ 模型加载测试成功[/green]")
        
        # 测试一个简单的推理
        test_tokens = "<IMG> <Z_100> <Z_200> <Z_300> </IMG> <CLS> <EOS>"
        result = inferencer.predict(test_tokens)
        
        console.print(f"[green]✅ 推理测试成功[/green]")
        console.print(f"   预测类别: {result['predicted_class']}")
        console.print(f"   置信度: {result['confidence']:.4f}")
        
        return True
        
    except Exception as e:
        console.print(f"[red]❌ 模型加载测试失败: {e}[/red]")
        return False

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
