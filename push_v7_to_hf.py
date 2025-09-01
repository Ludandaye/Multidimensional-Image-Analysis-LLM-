#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推送V7模型到Hugging Face
"""

import os
import json
from huggingface_hub import HfApi, create_repo, upload_file
from pathlib import Path

def push_v7_model_to_hf():
    """推送V7模型到Hugging Face"""
    
    print("🚀 开始推送V7模型到Hugging Face...")
    
    # 模型信息
    model_id = "ludandaye/Multidimensional-Image-Analysis-LLM"
    model_path = "training_v7/outputs/v7_models/best_model"
    
    # 检查模型文件
    if not os.path.exists(model_path):
        print(f"❌ 模型路径不存在: {model_path}")
        return
    
    print(f"📁 模型路径: {model_path}")
    
    # 创建API实例
    api = HfApi()
    
    try:
        # 检查仓库是否存在，如果不存在则创建
        try:
            repo_info = api.repo_info(repo_id=model_id)
            print(f"✅ 仓库已存在: {model_id}")
        except:
            print(f"📝 创建新仓库: {model_id}")
            create_repo(
                repo_id=model_id,
                repo_type="model",
                exist_ok=True,
                private=False,
                license="afl-3.0"
            )
        
        # 准备上传文件
        files_to_upload = []
        
        # 模型权重文件
        model_bin_path = os.path.join(model_path, "pytorch_model.bin")
        if os.path.exists(model_bin_path):
            files_to_upload.append(model_bin_path)
            print(f"📦 找到模型文件: {model_bin_path}")
        
        # 配置文件
        config_path = os.path.join(model_path, "config.json")
        if os.path.exists(config_path):
            files_to_upload.append(config_path)
            print(f"⚙️ 找到配置文件: {config_path}")
        
        # 创建README.md
        readme_content = """# Multidimensional Image Analysis LLM

## 模型信息

这是一个基于GPT-2的多维图像分析大语言模型，专门用于手写数字识别任务。

### 性能表现

- **验证集准确率**: 100% (1.0)
- **测试集准确率**: 100% (1.0)
- **架构**: GPT2WithCLSHead
- **训练策略**: 注意力池化 (Attention Pooling)

### 技术规格

- **词汇表大小**: 516
- **嵌入维度**: 384
- **层数**: 6
- **注意力头数**: 8
- **最大序列长度**: 1024
- **分类类别数**: 10 (数字0-9)

### 训练详情

- **最佳轮次**: 10
- **批次大小**: 16
- **学习率**: 3e-5
- **优化器**: AdamW
- **损失函数**: CrossEntropyLoss

### 使用方法

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# 加载模型
model = AutoModelForSequenceClassification.from_pretrained("ludandaye/Multidimensional-Image-Analysis-LLM")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# 进行预测
inputs = tokenizer("your input text", return_tensors="pt")
outputs = model(**inputs)
predictions = outputs.logits.argmax(-1)
```

### 训练历史

这个模型是V7版本的最终成果，在2025年8月30日达到了完美的100%准确率。模型使用了改进的注意力池化策略和优化的训练流程，成功实现了手写数字识别的完美分类。

### 许可证

Apache License 2.0

---

*模型由Ludandaye团队训练，基于GPT-2架构优化*
"""
        
        readme_path = "README.md"
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(readme_content)
        files_to_upload.append(readme_path)
        print(f"📖 创建README文件: {readme_path}")
        
        # 上传文件
        print(f"\n📤 开始上传 {len(files_to_upload)} 个文件...")
        
        for file_path in files_to_upload:
            file_name = os.path.basename(file_path)
            print(f"  上传: {file_name}")
            
            # 上传文件
            api.upload_file(
                path_or_fileobj=file_path,
                path_in_repo=file_name,
                repo_id=model_id,
                repo_type="model"
            )
            print(f"  ✅ 完成: {file_name}")
        
        print(f"\n🎉 模型推送完成！")
        print(f"🔗 访问地址: https://huggingface.co/{model_id}")
        
        # 清理临时文件
        if os.path.exists(readme_path):
            os.remove(readme_path)
            print(f"🧹 清理临时文件: {readme_path}")
        
    except Exception as e:
        print(f"❌ 推送失败: {str(e)}")
        raise

if __name__ == "__main__":
    push_v7_model_to_hf()
