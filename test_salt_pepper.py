#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
椒盐噪声下的频域去噪测试

测试脚本：在椒盐噪声下验证频域去噪算法的效果
"""

from freq_denoise import (
    ImageSpectralDenoiser,
    add_salt_pepper_noise,
    tensor_to_pil,
    pil_to_tensor,
    calculate_psnr,
    visualize_spectrum_combined,
    visualize_filter_mask
)
from PIL import Image
import torch

def test_salt_pepper_denoising():
    """测试椒盐噪声下的频域去噪"""
    print("=" * 70)
    print("椒盐噪声下的频域去噪测试")
    print("=" * 70)
    print()
    
    # 加载原始图像
    print("加载原始图像...")
    original_pil = Image.open('baby_test/baby_original.png').convert('RGB')
    original_tensor = pil_to_tensor(original_pil)
    
    # 测试不同椒盐噪声强度
    salt_pepper_tests = [
        (0.01, 0.01, "轻度"),
        (0.02, 0.02, "中度"),
        (0.05, 0.05, "重度"),
    ]
    
    for salt_prob, pepper_prob, intensity in salt_pepper_tests:
        print(f"\n{'=' * 70}")
        print(f"测试椒盐噪声强度: {intensity} (salt={salt_prob}, pepper={pepper_prob})")
        print(f"{'=' * 70}")
        print()
        
        # 添加椒盐噪声
        print(f"添加椒盐噪声...")
        noisy_tensor = add_salt_pepper_noise(original_tensor, salt_prob=salt_prob, pepper_prob=pepper_prob)
        
        # 保存噪声图像
        noisy_path = f"baby_test/baby_saltpepper_{intensity}_noisy.png"
        tensor_to_pil(noisy_tensor).save(noisy_path)
        print(f"✓ 保存噪声图像: {noisy_path}")
        
        # 计算噪声图像的PSNR
        psnr_noisy = calculate_psnr(original_tensor, noisy_tensor)
        print(f"✓ 噪声图像 PSNR: {psnr_noisy:.2f} dB")
        print()
        
        # 测试不同的截止频率
        cutoff_freqs = [15, 30, 50]
        
        for cutoff_freq in cutoff_freqs:
            print(f"截止频率 = {cutoff_freq}")
            print("-" * 70)
            
            # 频域去噪
            denoiser = ImageSpectralDenoiser(cutoff_freq=cutoff_freq)
            denoised_tensor, fft_before, fft_after, filter_mask = denoiser(
                noisy_tensor, return_spectrum=True
            )
            
            # 计算PSNR
            psnr_denoised = calculate_psnr(original_tensor, denoised_tensor)
            improvement = psnr_denoised - psnr_noisy
            
            print(f"  PSNR = {psnr_denoised:.2f} dB, 提升 = {improvement:.2f} dB")
            
            # 保存去噪图像
            denoised_path = f"baby_test/baby_saltpepper_{intensity}_denoised_cutoff{cutoff_freq}.png"
            tensor_to_pil(denoised_tensor).save(denoised_path)
            
            # 保存频域图像
            spectrum_path = f"baby_test/baby_saltpepper_{intensity}_spectrum_cutoff{cutoff_freq}.png"
            visualize_spectrum_combined(fft_after, spectrum_path)
            
            # 保存滤波器
            filter_path = f"baby_test/baby_saltpepper_{intensity}_filter_cutoff{cutoff_freq}.png"
            visualize_filter_mask(filter_mask, filter_path)
            
            print(f"  ✓ 去噪图像: {denoised_path}")
            print(f"  ✓ 频域图像: {spectrum_path}")
            print(f"  ✓ 滤波器: {filter_path}")
            print()
    
    # 总结
    print("=" * 70)
    print("测试完成！")
    print("=" * 70)
    print()
    print("查看结果:")
    print("  所有图像已保存到目录: baby_test/")
    print()
    print("文件说明:")
    print("  - baby_saltpepper_*_noisy.png: 添加椒盐噪声后的图像")
    print("  - baby_saltpepper_*_denoised_cutoff*.png: 不同截止频率下的去噪结果")
    print("  - baby_saltpepper_*_spectrum_cutoff*.png: 去噪后的频域图像")
    print("  - baby_saltpepper_*_filter_cutoff*.png: 低通滤波器掩码")
    print()
    print("注意事项:")
    print("  ⚠️ 椒盐噪声是高频噪声，但低通滤波器可能无法完全去除")
    print("  ⚠️ 建议使用中值滤波器更好地去除椒盐噪声")
    print("  ⚠️ 低通滤波器会平滑图像，可能导致细节丢失")
    print()


if __name__ == "__main__":
    test_salt_pepper_denoising()
