#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V7数据处理器
专门处理图像分类任务的数据，正确处理<CLS>位置和分类标签
"""

import json
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Any, Optional, Tuple
import logging
import numpy as np
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

class V7ImageClassificationDataset(Dataset):
    """
    V7图像分类数据集
    专门处理包含<CLS>token的序列分类任务
    """
    
    def __init__(
        self,
        data_path: str,
        vocab_path: str,
        max_length: int = 1024,
        cls_token_id: int = 4,
        pad_token_id: int = 0,
        eos_token_id: int = 5
    ):
        self.max_length = max_length
        self.cls_token_id = cls_token_id
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        
        # 加载词汇表
        self.vocab = self.load_vocab(vocab_path)
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        
        # 加载数据
        self.data = self.load_data(data_path)
        
        logger.info(f"V7数据集加载完成: {len(self.data)} 个样本")
        logger.info(f"词汇表大小: {len(self.vocab)}")
        logger.info(f"最大序列长度: {max_length}")
    
    def load_vocab(self, vocab_path: str) -> Dict[str, int]:
        """加载词汇表"""
        with open(vocab_path, 'r', encoding='utf-8') as f:
            vocab = json.load(f)
        return vocab
    
    def load_data(self, data_path: str) -> List[Dict[str, Any]]:
        """加载JSONL数据"""
        data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if line.strip():
                    try:
                        item = json.loads(line)
                        # 验证必需字段
                        if 'tokens' in item and 'label' in item:
                            data.append(item)
                        elif 'input_ids' in item and 'label' in item:
                            data.append(item)
                        else:
                            logger.warning(f"第{line_num}行缺少必需字段: {item.keys()}")
                    except json.JSONDecodeError as e:
                        logger.error(f"第{line_num}行JSON解析错误: {e}")
        
        return data
    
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
    
    def process_sequence(self, token_ids: List[int]) -> Tuple[List[int], List[int], int]:
        """
        处理序列: 截断/填充，创建attention_mask，找到CLS位置
        
        Returns:
            processed_ids: 处理后的token IDs
            attention_mask: 注意力掩码
            cls_position: <CLS>位置
        """
        # 找到<CLS>位置
        try:
            cls_position = token_ids.index(self.cls_token_id)
        except ValueError:
            raise ValueError(f"序列中未找到<CLS>token (ID: {self.cls_token_id})")
        
        # 截断策略: 左截断保尾（保留<CLS>和后续部分）
        if len(token_ids) > self.max_length:
            # 计算需要保留的尾部长度
            tail_length = len(token_ids) - cls_position
            if tail_length <= self.max_length:
                # 从<CLS>位置开始截取
                token_ids = token_ids[cls_position:]
                cls_position = 0
            else:
                # 如果尾部太长，保留最后max_length个token
                token_ids = token_ids[-self.max_length:]
                # 重新查找<CLS>位置
                try:
                    cls_position = token_ids.index(self.cls_token_id)
                except ValueError:
                    # 如果<CLS>被截断了，在开头添加
                    token_ids = [self.cls_token_id] + token_ids[:-1]
                    cls_position = 0
        
        # 填充到max_length
        original_length = len(token_ids)
        if len(token_ids) < self.max_length:
            token_ids = token_ids + [self.pad_token_id] * (self.max_length - len(token_ids))
        
        # 创建attention_mask
        attention_mask = [1] * original_length + [0] * (self.max_length - original_length)
        
        return token_ids, attention_mask, cls_position
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        
        # 获取token IDs
        if 'input_ids' in item:
            token_ids = item['input_ids']
        elif 'tokens' in item:
            token_ids = self.tokens_to_ids(item['tokens'])
        else:
            raise ValueError(f"样本{idx}缺少input_ids或tokens字段")
        
        # 获取标签
        label = item['label']
        if not (0 <= label <= 9):
            raise ValueError(f"样本{idx}标签超出范围: {label}")
        
        # 处理序列
        processed_ids, attention_mask, cls_position = self.process_sequence(token_ids)
        
        return {
            'input_ids': torch.tensor(processed_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(label, dtype=torch.long),
            'cls_position': torch.tensor(cls_position, dtype=torch.long),
            'sample_id': idx
        }

def create_v7_dataloaders(
    data_path: str,
    vocab_path: str,
    batch_size: int = 16,
    max_length: int = 1024,
    train_split: float = 0.8,
    random_seed: int = 42,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader, Dict[str, Any]]:
    """
    创建V7训练和验证数据加载器
    
    Returns:
        train_dataloader: 训练数据加载器
        val_dataloader: 验证数据加载器
        dataset_info: 数据集信息
    """
    # 创建完整数据集
    full_dataset = V7ImageClassificationDataset(
        data_path=data_path,
        vocab_path=vocab_path,
        max_length=max_length
    )
    
    # 分层划分数据集（确保每类都有训练和验证样本）
    labels = [item['label'] for item in full_dataset.data]
    indices = list(range(len(full_dataset)))
    
    train_indices, val_indices = train_test_split(
        indices,
        test_size=1-train_split,
        stratify=labels,
        random_state=random_seed
    )
    
    # 创建子数据集
    train_subset = torch.utils.data.Subset(full_dataset, train_indices)
    val_subset = torch.utils.data.Subset(full_dataset, val_indices)
    
    # 创建数据加载器
    train_dataloader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    val_dataloader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    # 统计信息
    train_labels = [labels[i] for i in train_indices]
    val_labels = [labels[i] for i in val_indices]
    
    dataset_info = {
        'total_samples': len(full_dataset),
        'train_samples': len(train_indices),
        'val_samples': len(val_indices),
        'num_classes': 10,
        'vocab_size': len(full_dataset.vocab),
        'max_length': max_length,
        'train_class_distribution': {i: train_labels.count(i) for i in range(10)},
        'val_class_distribution': {i: val_labels.count(i) for i in range(10)}
    }
    
    logger.info(f"数据集划分完成:")
    logger.info(f"  训练集: {len(train_indices)} 样本")
    logger.info(f"  验证集: {len(val_indices)} 样本")
    logger.info(f"  类别分布: {dataset_info['train_class_distribution']}")
    
    return train_dataloader, val_dataloader, dataset_info

if __name__ == "__main__":
    # 测试数据处理器
    data_path = "../data/generated_sequences_super_enhanced/sequences_labels_fixed.jsonl"
    vocab_path = "../data/generated_sequences_super_enhanced/vocab.json"
    
    try:
        train_dl, val_dl, info = create_v7_dataloaders(
            data_path=data_path,
            vocab_path=vocab_path,
            batch_size=4
        )
        
        print("数据加载器测试成功!")
        print(f"数据集信息: {info}")
        
        # 测试一个batch
        batch = next(iter(train_dl))
        print(f"Batch keys: {batch.keys()}")
        print(f"Input IDs shape: {batch['input_ids'].shape}")
        print(f"Labels shape: {batch['labels'].shape}")
        print(f"CLS positions: {batch['cls_position']}")
        
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
