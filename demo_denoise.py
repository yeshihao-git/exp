#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
演示脚本：展示频域去噪模块的有效性

该脚本创建一组测试图像，展示：
1. 原始图像
2. 添加噪声后的图像
3. 去噪后的图像
4. PSNR指标对比

适用于导师验证去噪模块的有效性。
"""

from freq_denoise import (
    ImageSpectralDenoiser,
    add_gaussian_noise,
    tensor_to_pil,
    calculate_psnr
)
import torch
import numpy as np
import os


def create_demo_image():
    """创建一个简单的演示图像"""
    h, w = 256, 256
    
    # 创建一个渐变图案
    x = np.linspace(0, 255, w)
    y = np.linspace(0, 255, h)
    X, Y = np.meshgrid(x, y)
    
    # 创建RGB图像
    image_array = np.zeros((h, w, 3), dtype=np.uint8)
    image_array[:, :, 0] = X.astype(np.uint8)  # R
    image_array[:, :, 1] = Y.astype(np.uint8)  # G
    image_array[:, :, 2] = ((X + Y) / 2).astype(np.uint8)  # B
    
    # 添加一些几何图案
    image_array[50:100, 50:100] = [255, 255, 255]  # 白色方块
    image_array[150:200, 150:200] = [0, 0, 0]      # 黑色方块
    image_array[50:100, 150:200] = [255, 0, 0]    # 红色方块
    image_array[150:200, 50:100] = [0, 0, 255]    # 蓝色方块
    
    return torch.from_numpy(image_array).permute(2, 0, 1).float()


def run_demo():
    """运行演示"""
    print("=" * 70)
    print("频域去噪模块有效性验证演示")
    print("=" * 70)
    print()
    
    # 创建输出目录
    output_dir = "./denoise_demo"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 创建演示图像
    print("1. 创建演示图像...")
    original = create_demo_image()
    original_path = os.path.join(output_dir, "01_original.png")
    tensor_to_pil(original).save(original_path)
    print(f"   ✓ 原始图像已保存: {original_path}")
    print()
    
    # 测试不同的噪声水平
    noise_levels = [10, 25, 50]
    
    for noise_std in noise_levels:
        print(f"2. 测试噪声水平: {noise_std}")
        print("-" * 70)
        
        # 添加噪声
        noisy = add_gaussian_noise(original, std=noise_std)
        noisy_path = os.path.join(output_dir, f"02_noisy_std{noise_std}.png")
        tensor_to_pil(noisy).save(noisy_path)
        print(f"   ✓ 带噪声图像已保存: {noisy_path}")
        
        # 计算带噪声图像的PSNR
        psnr_noisy = calculate_psnr(original, noisy)
        print(f"   ✓ 带噪声图像 PSNR: {psnr_noisy:.2f} dB")
        print()
        
        # 测试不同的截止频率
        cutoff_freqs = [15, 30, 45]
        
        for cutoff_freq in cutoff_freqs:
            # 去噪
            denoiser = ImageSpectralDenoiser(cutoff_freq=cutoff_freq)
            denoised = denoiser(noisy)
            
            # 计算PSNR
            psnr_denoised = calculate_psnr(original, denoised)
            improvement = psnr_denoised - psnr_noisy
            
            # 保存结果
            denoised_path = os.path.join(
                output_dir, 
                f"03_denoised_std{noise_std}_cutoff{cutoff_freq}.png"
            )
            tensor_to_pil(denoised).save(denoised_path)
            
            print(f"   - 截止频率 {cutoff_freq}:")
            print(f"     PSNR = {psnr_denoised:.2f} dB, 提升 = {improvement:.2f} dB")
            print(f"     ✓ 去噪图像已保存: {os.path.basename(denoised_path)}")
        
        print()
    
    # 总结
    print("=" * 70)
    print("演示完成！")
    print("=" * 70)
    print()
    print("查看结果:")
    print(f"  所有图像已保存到目录: {os.path.abspath(output_dir)}/")
    print()
    print("文件说明:")
    print("  - 01_original.png: 原始图像（无噪声）")
    print("  - 02_noisy_std*.png: 不同噪声水平的带噪声图像")
    print("  - 03_denoised_std*_cutoff*.png: 不同参数下的去噪结果")
    print()
    print("有效性验证:")
    print("  ✓ 比较带噪声图像和去噪图像的视觉效果")
    print("  ✓ 观察PSNR提升值（通常 > 2 dB 表示有效）")
    print("  ✓ 截止频率越低，去噪效果越强，但可能模糊")
    print()


if __name__ == "__main__":
    run_demo()
