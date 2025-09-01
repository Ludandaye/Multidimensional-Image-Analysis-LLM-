#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V7配置管理系统
管理V7训练的所有配置参数
"""

import yaml
import json
import os
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)

@dataclass
class V7ModelConfig:
    """V7模型配置"""
    vocab_size: int = 516
    n_embd: int = 384
    n_layer: int = 6
    n_head: int = 8
    n_positions: int = 1024
    num_classes: int = 10
    use_attention_pooling: bool = True
    classifier_dropout: float = 0.1
    
    # 特殊token IDs
    pad_token_id: int = 0
    unk_token_id: int = 1
    img_token_id: int = 2
    img_end_token_id: int = 3
    cls_token_id: int = 4
    eos_token_id: int = 5

@dataclass
class V7TrainingConfig:
    """V7训练配置"""
    batch_size: int = 16
    num_epochs: int = 25
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    warmup_steps: int = 100
    
    # 数据配置
    train_split: float = 0.8
    val_split: float = 0.2
    max_length: int = 1024
    num_workers: int = 4
    
    # 优化配置
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    mixed_precision: bool = True
    gradient_checkpointing: bool = False

@dataclass
class V7DataConfig:
    """V7数据配置"""
    train_data_path: str = "data/generated_sequences_super_enhanced/sequences_labels_fixed.jsonl"
    vocab_path: str = "data/generated_sequences_super_enhanced/vocab.json"
    codebook_path: str = "unified_codebook/unified_codebook.csv"
    kmeans_model_path: str = "unified_codebook/kmeans_model.pkl"
    
    # 图像预处理配置
    image_size: int = 32
    patch_size: int = 4
    stride: int = 4
    use_codebook_encoding: bool = True

@dataclass
class V7OutputConfig:
    """V7输出配置"""
    output_dir: str = "outputs/v7_models"
    checkpoint_dir: str = "outputs/v7_checkpoints"
    log_dir: str = "outputs/v7_logs"
    
    save_steps: int = 500
    logging_steps: int = 50
    evaluation_steps: int = 100
    save_total_limit: int = 3

@dataclass
class V7Config:
    """V7完整配置"""
    model: V7ModelConfig
    training: V7TrainingConfig
    data: V7DataConfig
    output: V7OutputConfig
    
    # 运行配置
    device: str = "auto"
    random_seed: int = 42
    experiment_name: str = "v7_training"
    
    def __post_init__(self):
        """配置后处理"""
        # 确保输出目录存在
        os.makedirs(self.output.output_dir, exist_ok=True)
        os.makedirs(self.output.checkpoint_dir, exist_ok=True)
        os.makedirs(self.output.log_dir, exist_ok=True)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return asdict(self)
    
    def save(self, config_path: str):
        """保存配置到文件"""
        config_dict = self.to_dict()
        
        if config_path.endswith('.yaml') or config_path.endswith('.yml'):
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
        elif config_path.endswith('.json'):
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)
        else:
            raise ValueError("配置文件必须是.yaml或.json格式")
        
        logger.info(f"配置已保存到: {config_path}")
    
    @classmethod
    def from_yaml(cls, config_path: str) -> 'V7Config':
        """从YAML文件加载配置"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        
        return cls(
            model=V7ModelConfig(**config_dict.get('model', {})),
            training=V7TrainingConfig(**config_dict.get('training', {})),
            data=V7DataConfig(**config_dict.get('data', {})),
            output=V7OutputConfig(**config_dict.get('output', {})),
            device=config_dict.get('device', 'auto'),
            random_seed=config_dict.get('random_seed', 42),
            experiment_name=config_dict.get('experiment_name', 'v7_training')
        )
    
    @classmethod
    def from_json(cls, config_path: str) -> 'V7Config':
        """从JSON文件加载配置"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        
        return cls(
            model=V7ModelConfig(**config_dict.get('model', {})),
            training=V7TrainingConfig(**config_dict.get('training', {})),
            data=V7DataConfig(**config_dict.get('data', {})),
            output=V7OutputConfig(**config_dict.get('output', {})),
            device=config_dict.get('device', 'auto'),
            random_seed=config_dict.get('random_seed', 42),
            experiment_name=config_dict.get('experiment_name', 'v7_training')
        )
    
    def validate(self) -> bool:
        """验证配置的有效性"""
        errors = []
        
        # 检查数据文件
        if not os.path.exists(self.data.train_data_path):
            errors.append(f"训练数据文件不存在: {self.data.train_data_path}")
        
        if not os.path.exists(self.data.vocab_path):
            errors.append(f"词汇表文件不存在: {self.data.vocab_path}")
        
        if self.data.use_codebook_encoding:
            if not os.path.exists(self.data.codebook_path):
                errors.append(f"码本文件不存在: {self.data.codebook_path}")
            
            if not os.path.exists(self.data.kmeans_model_path):
                errors.append(f"KMeans模型文件不存在: {self.data.kmeans_model_path}")
        
        # 检查参数范围
        if not (0.0 < self.training.learning_rate < 1.0):
            errors.append(f"学习率超出合理范围: {self.training.learning_rate}")
        
        if not (1 <= self.training.batch_size <= 128):
            errors.append(f"批次大小超出合理范围: {self.training.batch_size}")
        
        if not (1 <= self.training.num_epochs <= 1000):
            errors.append(f"训练轮数超出合理范围: {self.training.num_epochs}")
        
        if errors:
            for error in errors:
                logger.error(error)
            return False
        
        logger.info("配置验证通过")
        return True

def create_default_v7_config() -> V7Config:
    """创建默认的V7配置"""
    return V7Config(
        model=V7ModelConfig(),
        training=V7TrainingConfig(),
        data=V7DataConfig(),
        output=V7OutputConfig()
    )

def load_v7_config(config_path: Optional[str] = None) -> V7Config:
    """
    加载V7配置
    
    Args:
        config_path: 配置文件路径，如果为None则使用默认配置
        
    Returns:
        V7Config实例
    """
    if config_path is None:
        logger.info("使用默认V7配置")
        return create_default_v7_config()
    
    if not os.path.exists(config_path):
        logger.warning(f"配置文件不存在: {config_path}，使用默认配置")
        return create_default_v7_config()
    
    try:
        if config_path.endswith('.yaml') or config_path.endswith('.yml'):
            config = V7Config.from_yaml(config_path)
        elif config_path.endswith('.json'):
            config = V7Config.from_json(config_path)
        else:
            raise ValueError("配置文件必须是.yaml或.json格式")
        
        logger.info(f"配置加载成功: {config_path}")
        return config
        
    except Exception as e:
        logger.error(f"配置加载失败: {e}，使用默认配置")
        return create_default_v7_config()

if __name__ == "__main__":
    # 测试配置系统
    print("=== V7配置系统测试 ===")
    
    # 创建默认配置
    config = create_default_v7_config()
    print("默认配置创建成功")
    
    # 保存配置
    config.save("test_v7_config.yaml")
    config.save("test_v7_config.json")
    print("配置保存成功")
    
    # 加载配置
    loaded_config = load_v7_config("test_v7_config.yaml")
    print("配置加载成功")
    
    # 验证配置
    is_valid = loaded_config.validate()
    print(f"配置验证: {'通过' if is_valid else '失败'}")
    
    # 清理测试文件
    for test_file in ["test_v7_config.yaml", "test_v7_config.json"]:
        if os.path.exists(test_file):
            os.remove(test_file)
    
    print("V7配置系统测试完成！")
