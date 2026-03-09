#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文本频域去噪端到端流程

功能：整合噪声添加、嵌入编码、频域去噪、文本解码
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from text_noise import add_character_noise, add_spelling_noise
from text_embedding import CharacterEmbedding
from freq_denoise_text import TextSpectralDenoiser
from text_decoder import TextDecoder, calculate_accuracy, highlight_differences


class TextFrequencyDenoisingPipeline:
    """文本频域去噪流程"""
    
    def __init__(self, embedding_dim=32, cutoff_freq=5, filter_type='gaussian', adaptive=True):
        """
        参数:
            embedding_dim: 嵌入维度
            cutoff_freq: 截止频率
            filter_type: 滤波器类型
            adaptive: 是否自适应
        """
        self.embedding_dim = embedding_dim
        
        # 初始化嵌入模型
        self.embedding_model = CharacterEmbedding(embedding_dim=embedding_dim)
        
        # 初始化去噪器
        self.denoiser = TextSpectralDenoiser(
            cutoff_freq=cutoff_freq,
            filter_type=filter_type,
            adaptive=adaptive
        )
        
        # 初始化解码器
        self.decoder = TextDecoder(self.embedding_model)
    
    def process(self, text, noise_type='character', noise_prob=0.2, return_details=False):
        """
        端到端处理文本
        
        参数:
            text: 原始文本
            noise_type: 'character' 或 'spelling'
            noise_prob: 噪声概率
            return_details: 是否返回详细信息
        
        返回:
            result: 处理结果字典
        """
        # 1. 添加噪声
        if noise_type == 'character':
            noisy_text, noise_stats = add_character_noise(text, noise_prob)
        elif noise_type == 'spelling':
            noisy_text = add_spelling_noise(text, noise_prob)
            noise_stats = {'type': 'spelling', 'prob': noise_prob}
        else:
            raise ValueError(f"Unknown noise type: {noise_type}")
        
        # 2. 文本嵌入
        original_embedding = self.embedding_model.encode(text)
        noisy_embedding = self.embedding_model.encode(noisy_text)
        
        # 3. 频域去噪
        clean_embedding, fft_before, fft_after, filter_mask = self.denoiser(
            noisy_embedding, return_spectrum=True
        )
        
        # 4. 文本解码
        denoised_text = self.decoder.decode(clean_embedding, method='nearest')
        
        # 5. 计算准确率
        accuracy_noisy = calculate_accuracy(text, noisy_text)[0]
        accuracy_denoised = calculate_accuracy(text, denoised_text)[0]
        improvement = accuracy_denoised - accuracy_noisy
        
        # 构建结果
        result = {
            'original_text': text,
            'noisy_text': noisy_text,
            'denoised_text': denoised_text,
            'noise_stats': noise_stats,
            'accuracy_noisy': accuracy_noisy,
            'accuracy_denoised': accuracy_denoised,
            'improvement': improvement
        }
        
        if return_details:
            result.update({
                'original_embedding': original_embedding,
                'noisy_embedding': noisy_embedding,
                'clean_embedding': clean_embedding,
                'fft_before': fft_before,
                'fft_after': fft_after,
                'filter_mask': filter_mask
            })
        
        return result
    
    def batch_process(self, texts, noise_prob=0.2):
        """
        批量处理多个文本
        
        参数:
            texts: 文本列表
            noise_prob: 噪声概率
        
        返回:
            results: 结果列表
        """
        results = []
        for text in texts:
            result = self.process(text, noise_type='character', noise_prob=noise_prob)
            results.append(result)
        return results


def print_result_summary(result):
    """打印结果摘要"""
    print("=" * 80)
    print("文本频域去噪结果")
    print("=" * 80)
    print()
    
    print(f"原始文本 ({len(result['original_text'])} 字符):")
    print(f"  {result['original_text']}")
    print()
    
    print(f"噪声文本 ({len(result['noisy_text'])} 字符):")
    print(f"  {result['noisy_text']}")
    print()
    
    print(f"去噪文本 ({len(result['denoised_text'])} 字符):")
    print(f"  {result['denoised_text']}")
    print()
    
    print("性能指标:")
    print(f"  噪声准确率: {result['accuracy_noisy']:.2%}")
    print(f"  去噪准确率: {result['accuracy_denoised']:.2%}")
    print(f"  提升: {result['improvement']:+.2%}")
    print()
    
    if 'fft_before' in result and 'fft_after' in result:
        print("频域分析:")
        print(f"  FFT维度数量: {len(result['fft_before'])}")
        print(f"  滤波器形状: {result['filter_mask'].shape}")
        print()
    
    # 高亮差异
    diff_str = highlight_differences(result['noisy_text'], result['denoised_text'])
    print(diff_str)
    print()


def visualize_spectrum(fft_before_list, fft_after_list, filter_mask, save_path=None):
    """
    可视化频域分析
    
    参数:
        fft_before_list: 去噪前的FFT列表
        fft_after_list: 去噪后的FFT列表
        filter_mask: 滤波器掩码
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    
    # 1. 去噪前频谱（平均所有维度）
    avg_before = torch.mean(torch.stack([torch.abs(f) for f in fft_before_list]), dim=0).numpy()
    freqs = np.arange(-len(avg_before)//2, len(avg_before)//2)
    axes[0].plot(freqs, avg_before)
    axes[0].set_title('Noisy Spectrum (Before Denoising)')
    axes[0].set_xlabel('Frequency')
    axes[0].set_ylabel('Magnitude')
    axes[0].grid(True)
    
    # 2. 滤波器
    axes[1].plot(freqs, filter_mask.numpy())
    axes[1].set_title('Low-pass Filter Mask')
    axes[1].set_xlabel('Frequency')
    axes[1].set_ylabel('Filter Response')
    axes[1].grid(True)
    axes[1].fill_between(freqs, 0, filter_mask.numpy(), alpha=0.3)
    
    # 3. 去噪后频谱
    avg_after = torch.mean(torch.stack([torch.abs(f) for f in fft_after_list]), dim=0).numpy()
    axes[2].plot(freqs, avg_after)
    axes[2].set_title('Denoised Spectrum (After Denoising)')
    axes[2].set_xlabel('Frequency')
    axes[2].set_ylabel('Magnitude')
    axes[2].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"频域可视化已保存: {save_path}")
    
    plt.close()


if __name__ == "__main__":
    print("=== 文本频域去噪流程测试 ===")
    
    # 创建流程
    pipeline = TextFrequencyDenoisingPipeline(
        embedding_dim=32,
        cutoff_freq=5,
        filter_type='gaussian',
        adaptive=True
    )
    
    # 测试文本
    test_text = "The quick brown fox jumps over the lazy dog."
    
    # 处理文本
    result = pipeline.process(
        test_text,
        noise_type='character',
        noise_prob=0.2,
        return_details=True
    )
    
    # 打印结果
    print_result_summary(result)
    
    # 可视化频域
    visualize_spectrum(
        result['fft_before'],
        result['fft_after'],
        result['filter_mask'],
        save_path='text_freq_denoise/spectrum_analysis.png'
    )
