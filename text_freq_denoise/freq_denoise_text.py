#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文本频域去噪模块

功能：对文本嵌入张量进行频域去噪
"""

import torch
import torch.nn as nn
import numpy as np


def create_lowpass_filter(seq_len, cutoff_freq, filter_type='gaussian'):
    """
    创建一维低通滤波器
    
    参数:
        seq_len: 序列长度
        cutoff_freq: 截止频率
        filter_type: 滤波器类型 ('gaussian', 'ideal', 'butterworth')
    
    返回:
        filter_mask: (seq_len,) 低通滤波器掩码
    """
    # 创建频率轴（已移位，中心在0）
    freqs = np.arange(-seq_len // 2, seq_len // 2)
    
    if filter_type == 'gaussian':
        # 高斯滤波器：exp(-(f^2) / (2 * sigma^2))
        sigma = cutoff_freq
        filter_mask = np.exp(-(freqs ** 2) / (2 * sigma ** 2))
        
    elif filter_type == 'ideal':
        # 理想低通滤波器
        filter_mask = np.abs(freqs) <= cutoff_freq
        
    elif filter_type == 'butterworth':
        # 巴特沃斯滤波器
        n = 2  # 阶数
        filter_mask = 1 / (1 + (np.abs(freqs) / cutoff_freq) ** (2 * n))
    
    else:
        raise ValueError(f"Unknown filter type: {filter_type}")
    
    return torch.from_numpy(filter_mask).float()


class TextSpectralDenoiser(nn.Module):
    """文本频域去噪器"""
    
    def __init__(self, cutoff_freq=5, filter_type='gaussian', adaptive=True):
        """
        参数:
            cutoff_freq: 截止频率
            filter_type: 滤波器类型
            adaptive: 是否自适应调整截止频率
        """
        super(TextSpectralDenoiser, self).__init__()
        self.cutoff_freq = cutoff_freq
        self.filter_type = filter_type
        self.adaptive = adaptive
        
    def forward(self, embedding_tensor, return_spectrum=False):
        """
        对嵌入张量进行频域去噪
        
        参数:
            embedding_tensor: (seq_len, embedding_dim) 嵌入张量
            return_spectrum: 是否返回频域信息
        
        返回:
            clean_tensor: 去噪后的嵌入张量
            (可选) fft_before: 去噪前的FFT
            (可选) fft_after: 去噪后的FFT
            (可选) filter_mask: 滤波器掩码
        """
        seq_len, embedding_dim = embedding_tensor.shape
        
        # 自适应调整截止频率
        if self.adaptive:
            cutoff_freq = self.adaptive_cutoff_freq(seq_len)
        else:
            cutoff_freq = self.cutoff_freq
        
        # 创建低通滤波器
        filter_mask = create_lowpass_filter(seq_len, cutoff_freq, self.filter_type)
        filter_mask = filter_mask.to(embedding_tensor.device)
        
        if return_spectrum:
            fft_before_list = []
            fft_after_list = []
        
        # 对每个嵌入维度独立进行FFT
        clean_channels = []
        for d in range(embedding_dim):
            channel = embedding_tensor[:, d]
            
            # FFT
            fft = torch.fft.fft(channel)
            fft_shifted = torch.fft.fftshift(fft)
            
            if return_spectrum:
                fft_before_list.append(fft_shifted)
            
            # 频域滤波
            filtered = fft_shifted * filter_mask
            
            if return_spectrum:
                fft_after_list.append(filtered)
            
            # IFFT
            ifft_result = torch.fft.ifft(torch.fft.ifftshift(filtered))
            clean_channel = torch.real(ifft_result)
            
            clean_channels.append(clean_channel)
        
        # 堆叠所有通道
        clean_tensor = torch.stack(clean_channels, dim=1)
        
        if return_spectrum:
            return clean_tensor, fft_before_list, fft_after_list, filter_mask
        else:
            return clean_tensor
    
    def adaptive_cutoff_freq(self, seq_len):
        """
        自适应计算截止频率
        
        参数:
            seq_len: 序列长度
        
        返回:
            cutoff_freq: 截止频率
        """
        # 基于序列长度的自适应
        # 短序列使用较小的截止频率
        # 长序列使用较大的截止频率
        if seq_len < 50:
            return max(2, self.cutoff_freq // 2)
        elif seq_len < 200:
            return self.cutoff_freq
        else:
            return min(20, self.cutoff_freq * 2)


def batch_frequency_denoise(embedding_batch, cutoff_freq=5, filter_type='gaussian'):
    """
    批量频域去噪
    
    参数:
        embedding_batch: (batch_size, seq_len, embedding_dim)
        cutoff_freq: 截止频率
        filter_type: 滤波器类型
    
    返回:
        clean_batch: 去噪后的批次
    """
    batch_size, seq_len, embedding_dim = embedding_batch.shape
    
    # 创建滤波器
    filter_mask = create_lowpass_filter(seq_len, cutoff_freq, filter_type)
    filter_mask = filter_mask.to(embedding_batch.device)
    
    # 批量处理
    clean_batch = torch.zeros_like(embedding_batch)
    
    for b in range(batch_size):
        denoiser = TextSpectralDenoiser(cutoff_freq, filter_type, adaptive=False)
        clean_batch[b] = denoiser(embedding_batch[b])
    
    return clean_batch


if __name__ == "__main__":
    print("=== 文本频域去噪测试 ===")
    
    # 创建测试嵌入张量
    seq_len = 100
    embedding_dim = 32
    test_tensor = torch.randn(seq_len, embedding_dim)
    
    print(f"\n测试张量形状: {test_tensor.shape}")
    
    # 测试去噪
    denoiser = TextSpectralDenoiser(cutoff_freq=5, filter_type='gaussian', adaptive=True)
    clean_tensor, fft_before, fft_after, filter_mask = denoiser(test_tensor, return_spectrum=True)
    
    print(f"去噪后张量形状: {clean_tensor.shape}")
    print(f"滤波器形状: {filter_mask.shape}")
    print(f"去噪前FFT数量: {len(fft_before)}")
    print(f"去噪后FFT数量: {len(fft_after)}")
    
    # 计算差异
    diff = torch.abs(test_tensor - clean_tensor).mean()
    print(f"\n平均差异: {diff:.6f}")
