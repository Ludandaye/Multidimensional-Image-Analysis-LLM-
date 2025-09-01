#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复训练数据格式
解决多个<CLS>token的问题
"""

import json
import os
from typing import List, Dict, Any

def fix_sequence_format(tokens_str: str) -> str:
    """
    修复token序列格式
    确保只有一个<CLS>token
    """
    token_list = tokens_str.split()
    
    # 找到所有<CLS>位置
    cls_positions = [i for i, token in enumerate(token_list) if token == '<CLS>']
    
    if len(cls_positions) == 0:
        # 如果没有<CLS>，在</IMG>后添加一个
        img_end_pos = -1
        for i, token in enumerate(token_list):
            if token == '</IMG>':
                img_end_pos = i
                break
        
        if img_end_pos >= 0:
            # 在</IMG>后插入<CLS>
            token_list.insert(img_end_pos + 1, '<CLS>')
        else:
            # 如果没有</IMG>，在<EOS>前插入<CLS>
            eos_pos = -1
            for i, token in enumerate(token_list):
                if token == '<EOS>':
                    eos_pos = i
                    break
            
            if eos_pos >= 0:
                token_list.insert(eos_pos, '<CLS>')
            else:
                # 如果没有<EOS>，在末尾添加<CLS>和<EOS>
                token_list.extend(['<CLS>', '<EOS>'])
    
    elif len(cls_positions) > 1:
        # 如果有多个<CLS>，只保留第一个
        for i in reversed(cls_positions[1:]):  # 从后往前删除，避免索引变化
            token_list.pop(i)
    
    return ' '.join(token_list)

def fix_data_file(input_path: str, output_path: str) -> Dict[str, Any]:
    """
    修复整个数据文件
    
    Returns:
        修复统计信息
    """
    stats = {
        'total_samples': 0,
        'fixed_samples': 0,
        'no_cls_samples': 0,
        'multiple_cls_samples': 0,
        'normal_samples': 0
    }
    
    with open(input_path, 'r', encoding='utf-8') as infile, \
         open(output_path, 'w', encoding='utf-8') as outfile:
        
        for line_num, line in enumerate(infile, 1):
            if not line.strip():
                continue
            
            try:
                data = json.loads(line)
                original_tokens = data['tokens']
                
                # 统计原始<CLS>数量
                cls_count = original_tokens.count('<CLS>')
                stats['total_samples'] += 1
                
                if cls_count == 0:
                    stats['no_cls_samples'] += 1
                elif cls_count > 1:
                    stats['multiple_cls_samples'] += 1
                else:
                    stats['normal_samples'] += 1
                
                # 修复格式
                if cls_count != 1:
                    fixed_tokens = fix_sequence_format(original_tokens)
                    data['tokens'] = fixed_tokens
                    stats['fixed_samples'] += 1
                    
                    print(f"修复样本{line_num}: {cls_count}个<CLS> -> 1个<CLS>")
                
                # 写入修复后的数据
                outfile.write(json.dumps(data, ensure_ascii=False) + '\n')
                
            except json.JSONDecodeError as e:
                print(f"第{line_num}行JSON解析错误: {e}")
                continue
    
    return stats

def main():
    """主函数"""
    input_file = "data/generated_sequences_super_enhanced/sequences_labels_fixed.jsonl"
    output_file = "data/generated_sequences_super_enhanced/sequences_labels_v7_fixed.jsonl"
    
    print("🔧 开始修复数据格式...")
    print(f"输入文件: {input_file}")
    print(f"输出文件: {output_file}")
    
    # 检查输入文件
    if not os.path.exists(input_file):
        print(f"❌ 输入文件不存在: {input_file}")
        return
    
    # 修复数据
    stats = fix_data_file(input_file, output_file)
    
    # 显示统计信息
    print("\n📊 修复统计:")
    print(f"  总样本数: {stats['total_samples']}")
    print(f"  正常样本: {stats['normal_samples']}")
    print(f"  无<CLS>样本: {stats['no_cls_samples']}")
    print(f"  多<CLS>样本: {stats['multiple_cls_samples']}")
    print(f"  已修复样本: {stats['fixed_samples']}")
    
    # 验证修复结果
    print("\n🔍 验证修复结果...")
    with open(output_file, 'r', encoding='utf-8') as f:
        verification_stats = {'total': 0, 'correct': 0, 'errors': 0}
        
        for line in f:
            if line.strip():
                data = json.loads(line)
                tokens = data['tokens']
                cls_count = tokens.count('<CLS>')
                
                verification_stats['total'] += 1
                if cls_count == 1:
                    verification_stats['correct'] += 1
                else:
                    verification_stats['errors'] += 1
                    print(f"  ⚠️ 仍有问题的样本: {cls_count}个<CLS>")
    
    print(f"✅ 验证完成:")
    print(f"  总样本: {verification_stats['total']}")
    print(f"  正确格式: {verification_stats['correct']}")
    print(f"  仍有错误: {verification_stats['errors']}")
    
    if verification_stats['errors'] == 0:
        print("\n🎉 数据修复成功！所有样本都有且仅有一个<CLS>token")
        print(f"可以使用修复后的数据文件: {output_file}")
    else:
        print(f"\n⚠️ 仍有{verification_stats['errors']}个样本存在问题")

if __name__ == "__main__":
    main()
