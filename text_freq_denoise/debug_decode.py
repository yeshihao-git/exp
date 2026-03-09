#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
调试文本解码问题
"""

import torch
from text_embedding import CharacterEmbedding
from text_decoder import TextDecoder
from text_noise import add_character_noise


def test_basic_decoding():
    """测试基本的解码功能"""
    print("=== 测试基本解码功能 ===")
    print()
    
    # 创建嵌入模型
    embedding_model = CharacterEmbedding(embedding_dim=32)
    
    # 测试简单文本
    test_text = "Hello world!"
    print(f"原始文本: {test_text}")
    
    # 编码
    embedding_tensor = embedding_model.encode(test_text)
    print(f"嵌入张量形状: {embedding_tensor.shape}")
    
    # 创建解码器
    decoder = TextDecoder(embedding_model)
    
    # 解码
    decoded_text = decoder.decode(embedding_tensor, method='nearest')
    print(f"解码文本: {decoded_text}")
    print(f"是否一致: {test_text == decoded_text}")
    print()
    
    # 测试带噪声的文本
    noisy_text, stats = add_character_noise(test_text, noise_prob=0.2)
    print(f"噪声文本: {noisy_text}")
    print(f"噪声统计: {stats}")
    
    # 编码噪声文本
    noisy_embedding = embedding_model.encode(noisy_text)
    
    # 解码噪声文本
    decoded_noisy = decoder.decode(noisy_embedding, method='nearest')
    print(f"解码噪声文本: {decoded_noisy}")
    print()


def test_embedding_distances():
    """测试嵌入距离"""
    print("=== 测试嵌入距离 ===")
    print()
    
    embedding_model = CharacterEmbedding(embedding_dim=32)
    all_embeddings = embedding_model.get_embeddings()
    
    print(f"所有嵌入形状: {all_embeddings.shape}")
    
    # 测试几个字符
    test_chars = ['H', 'e', 'l', 'o']
    
    for char in test_chars:
        char_idx = ord(char)
        char_embedding = embedding_model.encode(char)
        
        # 计算到所有字符的距离
        distances = torch.cdist(char_embedding, all_embeddings)
        best_idx = torch.argmin(distances, dim=1)[0]  # 获取第一个维度的最小值
        best_dist = distances[0, best_idx].item()
        best_char = chr(best_idx.item())
        
        print(f"字符 '{char}':")
        print(f"  原始索引: {char_idx}")
        print(f"  最近索引: {best_idx.item()} -> '{best_char}'")
        print(f"  距离: {best_dist:.6f}")
        print()


def test_full_pipeline():
    """测试完整流程"""
    print("=== 测试完整流程 ===")
    print()
    
    from text_pipeline import TextFrequencyDenoisingPipeline
    
    # 创建流程
    pipeline = TextFrequencyDenoisingPipeline(
        embedding_dim=32,
        cutoff_freq=5,
        filter_type='gaussian',
        adaptive=True
    )
    
    # 测试短文本
    test_text = "Baby products are essential for parenting."
    print(f"原始文本: {test_text}")
    
    # 处理
    result = pipeline.process(
        test_text,
        noise_type='character',
        noise_prob=0.2,
        return_details=False
    )
    
    print(f"噪声文本: {result['noisy_text']}")
    print(f"去噪文本: {result['denoised_text']}")
    print(f"噪声准确率: {result['accuracy_noisy']:.2%}")
    print(f"去噪准确率: {result['accuracy_denoised']:.2%}")
    print(f"提升: {result['improvement']:+.2%}")
    print()


if __name__ == "__main__":
    test_basic_decoding()
    test_embedding_distances()
    test_full_pipeline()
