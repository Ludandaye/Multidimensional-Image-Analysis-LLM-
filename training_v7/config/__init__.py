"""
V7配置模块
管理V7训练系统的所有配置
"""

from .v7_config import (
    V7Config,
    V7ModelConfig,
    V7TrainingConfig, 
    V7DataConfig,
    V7OutputConfig,
    load_v7_config,
    create_default_v7_config
)

__all__ = [
    'V7Config',
    'V7ModelConfig',
    'V7TrainingConfig',
    'V7DataConfig', 
    'V7OutputConfig',
    'load_v7_config',
    'create_default_v7_config'
]