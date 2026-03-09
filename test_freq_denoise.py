"""
测试脚本：验证 freq_denoise.py 中的图像去噪功能
"""

from freq_denoise import (
    add_gaussian_noise,
    create_gaussian_lowpass_filter,
    ImageSpectralDenoiser,
    tensor_to_pil,
    pil_to_tensor,
    calculate_psnr,
    demo_image_denoising
)
import torch
import numpy as np
from PIL import Image
import os


def test_basic_functions():
    """测试基础功能"""
    print("=" * 60)
    print("测试1: 基础函数测试")
    print("=" * 60)
    
    # 创建测试图像 (RGB, 3x64x64)
    test_image = torch.ones(3, 64, 64) * 128
    
    # 测试添加噪声
    noisy_image = add_gaussian_noise(test_image, std=10)
    print(f"✓ 添加噪声: 原始图像均值={test_image.mean():.2f}, 噪声图像均值={noisy_image.mean():.2f}")
    
    # 测试滤波器创建
    filter_mask = create_gaussian_lowpass_filter(64, 64, cutoff_freq=30)
    print(f"✓ 创建低通滤波器: 形状={filter_mask.shape}")
    
    # 测试去噪器
    denoiser = ImageSpectralDenoiser(cutoff_freq=30)
    denoised_image = denoiser(noisy_image)
    print(f"✓ 图像去噪: 输出形状={denoised_image.shape}")
    
    # 测试PSNR计算
    psnr = calculate_psnr(test_image, denoised_image)
    print(f"✓ PSNR计算: {psnr:.2f} dB")
    
    # 测试PIL转换
    pil_img = tensor_to_pil(denoised_image)
    tensor_img = pil_to_tensor(pil_img)
    print(f"✓ PIL转换: 形状={tensor_img.shape}")
    
    print()


def test_denoise_synthetic_image():
    """测试合成图像的去噪"""
    print("=" * 60)
    print("测试2: 合成图像去噪测试")
    print("=" * 60)
    
    # 创建一个渐变测试图像
    h, w = 128, 128
    x = np.linspace(0, 255, w)
    y = np.linspace(0, 255, h)
    X, Y = np.meshgrid(x, y)
    
    # 创建RGB渐变图像
    test_array = np.zeros((h, w, 3), dtype=np.uint8)
    test_array[:, :, 0] = X.astype(np.uint8)  # R通道
    test_array[:, :, 1] = Y.astype(np.uint8)  # G通道
    test_array[:, :, 2] = (X + Y) / 2        # B通道
    
    # 转换为Tensor
    test_image = torch.from_numpy(test_array).permute(2, 0, 1).float()
    
    # 添加噪声
    noise_std = 30
    noisy_image = add_gaussian_noise(test_image, std=noise_std)
    
    # 去噪
    denoiser = ImageSpectralDenoiser(cutoff_freq=25)
    denoised_image = denoiser(noisy_image)
    
    # 计算PSNR
    psnr_noisy = calculate_psnr(test_image, noisy_image)
    psnr_denoised = calculate_psnr(test_image, denoised_image)
    
    print(f"✓ 原始图像 vs 噪声图像 PSNR: {psnr_noisy:.2f} dB")
    print(f"✓ 原始图像 vs 去噪图像 PSNR: {psnr_denoised:.2f} dB")
    print(f"✓ PSNR提升: {psnr_denoised - psnr_noisy:.2f} dB")
    
    # 保存结果
    output_dir = "./test_output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    tensor_to_pil(test_image).save(os.path.join(output_dir, "test_original.png"))
    tensor_to_pil(noisy_image).save(os.path.join(output_dir, "test_noisy.png"))
    tensor_to_pil(denoised_image).save(os.path.join(output_dir, "test_denoised.png"))
    print(f"✓ 测试图像已保存到 {output_dir}/")
    
    print()


def test_different_noise_levels():
    """测试不同噪声水平下的去噪效果"""
    print("=" * 60)
    print("测试3: 不同噪声水平去噪测试")
    print("=" * 60)
    
    # 创建测试图像
    test_image = torch.ones(3, 64, 64) * 128
    
    noise_levels = [10, 25, 50, 75]
    cutoff_freq = 30
    denoiser = ImageSpectralDenoiser(cutoff_freq=cutoff_freq)
    
    print(f"噪声水平\t噪声PSNR\t去噪PSNR\t提升")
    print("-" * 60)
    
    for noise_std in noise_levels:
        noisy_image = add_gaussian_noise(test_image, std=noise_std)
        denoised_image = denoiser(noisy_image)
        
        psnr_noisy = calculate_psnr(test_image, noisy_image)
        psnr_denoised = calculate_psnr(test_image, denoised_image)
        improvement = psnr_denoised - psnr_noisy
        
        print(f"{noise_std}\t\t{psnr_noisy:.2f}\t\t{psnr_denoised:.2f}\t\t{improvement:.2f}")
    
    print()


def test_different_cutoff_freqs():
    """测试不同截止频率下的去噪效果"""
    print("=" * 60)
    print("测试4: 不同截止频率去噪测试")
    print("=" * 60)
    
    # 创建测试图像
    test_image = torch.ones(3, 64, 64) * 128
    
    noise_std = 30
    noisy_image = add_gaussian_noise(test_image, std=noise_std)
    
    cutoff_freqs = [10, 20, 30, 40, 50]
    
    print(f"截止频率\t去噪PSNR")
    print("-" * 60)
    
    for cutoff_freq in cutoff_freqs:
        denoiser = ImageSpectralDenoiser(cutoff_freq=cutoff_freq)
        denoised_image = denoiser(noisy_image)
        
        psnr_denoised = calculate_psnr(test_image, denoised_image)
        print(f"{cutoff_freq}\t\t{psnr_denoised:.2f}")
    
    print()


def test_real_image_demo():
    """测试真实图像的去噪（如果有测试图像）"""
    print("=" * 60)
    print("测试5: 真实图像去噪演示")
    print("=" * 60)
    
    # 创建一个简单的测试图像用于演示
    test_image = torch.zeros(3, 128, 128)
    test_image[0, :, :] = torch.linspace(0, 255, 128).repeat(128, 1)
    test_image[1, :, :] = torch.linspace(0, 255, 128).repeat(128, 1).t()
    test_image[2, :, :] = (test_image[0] + test_image[1]) / 2
    
    # 保存原始图像
    output_dir = "./demo_output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    original_path = os.path.join(output_dir, "demo_original.png")
    tensor_to_pil(test_image).save(original_path)
    
    print(f"✓ 创建测试图像: {original_path}")
    
    # 运行演示
    demo_image_denoising(
        input_path=original_path,
        output_dir=output_dir,
        noise_std=25,
        cutoff_freq=30,
        save_all=True
    )
    
    print()


if __name__ == "__main__":
    print("\n")
    print("*" * 60)
    print("频域去噪模块测试套件")
    print("*" * 60)
    print()
    
    # 运行所有测试
    test_basic_functions()
    test_denoise_synthetic_image()
    test_different_noise_levels()
    test_different_cutoff_freqs()
    test_real_image_demo()
    
    print("*" * 60)
    print("所有测试完成！")
    print("*" * 60)
    print()
    print("提示:")
    print("  - 查看测试输出: ./test_output/")
    print("  - 查看演示输出: ./demo_output/")
    print("  - 使用方法: python freq_denoise.py --input your_image.jpg")
    print()
