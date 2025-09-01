#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V7模型架构: GPT2WithCLSHead
专用于图像分类任务的GPT2模型，使用<CLS>位置进行分类
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2Model
from typing import Optional, Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)

class GPT2WithCLSHead(nn.Module):
    """
    基于GPT2的分类模型
    使用<CLS>位置的表示进行图像分类
    """
    
    def __init__(self, config: GPT2Config, num_classes: int = 10):
        super().__init__()
        self.config = config
        self.num_classes = num_classes
        
        # GPT2主干网络
        self.transformer = GPT2Model(config)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(config.n_embd, config.n_embd // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(config.n_embd // 2, num_classes)
        )
        
        # 注意力池化（可选）
        self.use_attention_pooling = getattr(config, 'use_attention_pooling', True)
        if self.use_attention_pooling:
            self.attention_pool = nn.MultiheadAttention(
                embed_dim=config.n_embd,
                num_heads=1,
                dropout=0.1,
                batch_first=True
            )
            self.cls_query = nn.Parameter(torch.randn(1, 1, config.n_embd))
        
        # 初始化权重
        self.init_weights()
    
    def init_weights(self):
        """初始化模型权重"""
        # 初始化分类头
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
        
        # 初始化注意力池化
        if self.use_attention_pooling:
            torch.nn.init.normal_(self.cls_query, mean=0.0, std=0.02)
    
    def find_cls_position(self, input_ids: torch.Tensor, cls_token_id: int) -> torch.Tensor:
        """
        找到<CLS>token的位置
        
        Args:
            input_ids: [batch_size, seq_len]
            cls_token_id: <CLS>token的ID
            
        Returns:
            cls_positions: [batch_size] 每个样本的<CLS>位置
        """
        batch_size = input_ids.size(0)
        cls_positions = []
        
        for i in range(batch_size):
            cls_pos = (input_ids[i] == cls_token_id).nonzero(as_tuple=True)[0]
            if len(cls_pos) == 0:
                raise ValueError(f"样本 {i} 中未找到<CLS>token (ID: {cls_token_id})")
            elif len(cls_pos) > 1:
                logger.warning(f"样本 {i} 中找到多个<CLS>token，使用第一个")
            cls_positions.append(cls_pos[0].item())
        
        return torch.tensor(cls_positions, device=input_ids.device)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        cls_token_id: int = 4,  # <CLS>的默认token ID
        return_dict: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            labels: [batch_size] 分类标签 (0-9)
            cls_token_id: <CLS>token的ID
            return_dict: 是否返回字典格式
            
        Returns:
            输出字典包含: loss, logits, hidden_states等
        """
        # GPT2主干网络前向传播
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        hidden_states = transformer_outputs.last_hidden_state  # [batch_size, seq_len, hidden_size]
        
        # 找到<CLS>位置
        cls_positions = self.find_cls_position(input_ids, cls_token_id)
        
        # 提取<CLS>位置的表示
        batch_size = hidden_states.size(0)
        cls_representations = []
        
        for i in range(batch_size):
            cls_pos = cls_positions[i]
            cls_repr = hidden_states[i, cls_pos, :]  # [hidden_size]
            cls_representations.append(cls_repr)
        
        cls_representations = torch.stack(cls_representations)  # [batch_size, hidden_size]
        
        # 注意力池化（可选）
        if self.use_attention_pooling:
            # 使用注意力池化聚合序列信息
            cls_query = self.cls_query.expand(batch_size, -1, -1)  # [batch_size, 1, hidden_size]
            
            # 注意力池化
            pooled_output, attention_weights = self.attention_pool(
                query=cls_query,
                key=hidden_states,
                value=hidden_states,
                key_padding_mask=attention_mask == 0 if attention_mask is not None else None
            )
            
            # 结合<CLS>表示和池化输出
            final_representation = cls_representations + pooled_output.squeeze(1)
        else:
            final_representation = cls_representations
        
        # 分类预测
        logits = self.classifier(final_representation)  # [batch_size, num_classes]
        
        # 计算损失
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
        
        if not return_dict:
            output = (logits,) + transformer_outputs[1:]
            return ((loss,) + output) if loss is not None else output
        
        return {
            'loss': loss,
            'logits': logits,
            'hidden_states': transformer_outputs.last_hidden_state,
            'attentions': transformer_outputs.attentions,
            'cls_positions': cls_positions,
            'cls_representations': cls_representations
        }
    
    def get_cls_representations(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cls_token_id: int = 4
    ) -> torch.Tensor:
        """
        获取<CLS>位置的表示向量（用于特征提取）
        
        Returns:
            cls_representations: [batch_size, hidden_size]
        """
        with torch.no_grad():
            outputs = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                cls_token_id=cls_token_id,
                return_dict=True
            )
            return outputs['cls_representations']

class V7ModelConfig(GPT2Config):
    """V7模型专用配置"""
    
    def __init__(
        self,
        vocab_size: int = 516,
        n_positions: int = 1024,
        n_embd: int = 384,
        n_layer: int = 6,
        n_head: int = 8,
        num_classes: int = 10,
        use_attention_pooling: bool = True,
        classifier_dropout: float = 0.1,
        **kwargs
    ):
        super().__init__(
            vocab_size=vocab_size,
            n_positions=n_positions,
            n_embd=n_embd,
            n_layer=n_layer,
            n_head=n_head,
            **kwargs
        )
        
        # V7特有配置
        self.num_classes = num_classes
        self.use_attention_pooling = use_attention_pooling
        self.classifier_dropout = classifier_dropout
        self.task_type = "image_classification"
        
        # 特殊token配置
        self.pad_token_id = 0    # <PAD>
        self.unk_token_id = 1    # <UNK>
        self.img_token_id = 2    # <IMG>
        self.img_end_token_id = 3  # </IMG>
        self.cls_token_id = 4    # <CLS>
        self.eos_token_id = 5    # <EOS>

def create_v7_model(vocab_size: int = 516, num_classes: int = 10) -> GPT2WithCLSHead:
    """
    创建V7模型实例
    
    Args:
        vocab_size: 词汇表大小
        num_classes: 分类类别数
        
    Returns:
        配置好的GPT2WithCLSHead模型
    """
    config = V7ModelConfig(
        vocab_size=vocab_size,
        num_classes=num_classes,
        use_attention_pooling=True,
        classifier_dropout=0.1
    )
    
    model = GPT2WithCLSHead(config, num_classes=num_classes)
    
    logger.info(f"创建V7模型: {sum(p.numel() for p in model.parameters()):,} 参数")
    logger.info(f"词汇表大小: {vocab_size}, 分类类别: {num_classes}")
    
    return model

if __name__ == "__main__":
    # 测试模型创建
    model = create_v7_model()
    
    # 测试前向传播
    batch_size = 2
    seq_len = 100
    
    # 模拟输入数据
    input_ids = torch.randint(0, 516, (batch_size, seq_len))
    input_ids[:, 50] = 4  # 设置<CLS>位置
    attention_mask = torch.ones(batch_size, seq_len)
    labels = torch.randint(0, 10, (batch_size,))
    
    # 前向传播测试
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels
    )
    
    print(f"模型测试成功!")
    print(f"Loss: {outputs['loss']:.4f}")
    print(f"Logits shape: {outputs['logits'].shape}")
    print(f"CLS positions: {outputs['cls_positions']}")
