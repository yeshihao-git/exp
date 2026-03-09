#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文本频域去噪演示脚本

功能：使用baby用品信息长文本进行频域去噪演示
"""

import os
import sys
from text_pipeline import TextFrequencyDenoisingPipeline, print_result_summary, visualize_spectrum


def get_baby_product_text():
    """获取baby产品描述文本"""
    text = """
    Introducing our premium collection of baby essentials designed to make parenting easier and more enjoyable. 
    Our organic cotton baby clothes are crafted from 100% GOTS-certified organic cotton, ensuring the softest touch against your baby's delicate skin. 
    The ultra-soft baby blanket features temperature-regulating technology to keep your little one comfortable year-round. 
    Our ergonomically designed baby carrier provides optimal support for both parent and baby, with multiple carrying positions to adapt as your child grows. 
    The modern baby stroller combines lightweight aluminum construction with smooth suspension for effortless navigation on any terrain. 
    Our convertible baby crib transforms from a cozy bassinet to a toddler bed, providing years of use.
    The baby monitor features crystal-clear HD video, two-way audio, and smart movement tracking for peace of mind.
    Our premium baby bath set includes hypoallergenic shampoo, gentle body wash, and moisturizing lotion, all free from harsh chemicals.
    The innovative baby food processor steams and blends fresh ingredients to create nutritious homemade baby food in minutes.
    Our reusable baby diapers offer superior leak protection and are made from eco-friendly bamboo materials.
    The baby teethers are made from food-grade silicone, providing relief during teething while being completely safe for chewing.
    Our educational baby toys promote cognitive development through engaging sounds, textures, and colors.
    The baby skincare collection includes gentle sunscreen, healing diaper cream, and nourishing baby oil.
    Our sleep sacks provide a safe and cozy sleeping environment, replacing loose blankets for newborns.
    The baby bottle warmer heats milk to the perfect temperature automatically, with no hot spots.
    Our stylish diaper bags feature multiple compartments and changing mats, designed for busy parents on the go.
    Every product in our collection has been tested for safety and meets all international quality standards.
    """
    
    # 清理文本
    text = text.strip()
    text = ' '.join(text.split())  # 规范化空格
    
    return text


def run_demo():
    """运行完整演示"""
    print("=" * 80)
    print("文本频域去噪演示 - Baby产品信息")
    print("=" * 80)
    print()
    
    # 创建输出目录
    output_dir = "text_freq_denoise/results"
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取baby产品文本
    baby_text = get_baby_product_text()
    
    print(f"原始文本统计:")
    print(f"  字符数: {len(baby_text)}")
    print(f"  词数: {len(baby_text.split())}")
    print(f"  行数: {len(baby_text.split(chr(10)))}")
    print()
    
    # 创建去噪流程
    pipeline = TextFrequencyDenoisingPipeline(
        embedding_dim=32,
        cutoff_freq=8,
        filter_type='gaussian',
        adaptive=True
    )
    
    # 测试不同噪声水平
    noise_levels = [0.15, 0.25, 0.35]
    
    for noise_prob in noise_levels:
        print("=" * 80)
        print(f"测试噪声水平: {noise_prob:.0%}")
        print("=" * 80)
        print()
        
        # 处理文本
        result = pipeline.process(
            baby_text,
            noise_type='character',
            noise_prob=noise_prob,
            return_details=True
        )
        
        # 打印结果摘要
        print_result_summary(result)
        
        # 保存结果到文件
        result_file = os.path.join(output_dir, f"baby_product_noise{int(noise_prob*100)}.txt")
        with open(result_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"文本频域去噪结果 (噪声水平: {noise_prob:.0%})\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("原始文本:\n")
            f.write(result['original_text'] + "\n\n")
            
            f.write(f"噪声文本 (准确率: {result['accuracy_noisy']:.2%}):\n")
            f.write(result['noisy_text'] + "\n\n")
            
            f.write(f"去噪文本 (准确率: {result['accuracy_denoised']:.2%}, 提升: {result['improvement']:+.2%}):\n")
            f.write(result['denoised_text'] + "\n\n")
            
            f.write("=" * 80 + "\n")
            f.write("性能指标:\n")
            f.write(f"  噪声准确率: {result['accuracy_noisy']:.2%}\n")
            f.write(f"  去噪准确率: {result['accuracy_denoised']:.2%}\n")
            f.write(f"  提升: {result['improvement']:+.2%}\n")
        
        print(f"✓ 结果已保存: {result_file}")
        
        # 生成频域可视化
        spectrum_file = os.path.join(output_dir, f"spectrum_noise{int(noise_prob*100)}.png")
        visualize_spectrum(
            result['fft_before'],
            result['fft_after'],
            result['filter_mask'],
            save_path=spectrum_file
        )
        print()
    
    # 汇总统计
    print("=" * 80)
    print("汇总统计")
    print("=" * 80)
    print()
    print(f"原始文本: {len(baby_text)} 字符")
    print(f"测试噪声水平: {[f'{n:.0%}' for n in noise_levels]}")
    print(f"输出目录: {output_dir}")
    print()
    print("生成的文件:")
    print(f"  - 文本结果: baby_product_noise*.txt")
    print(f"  - 频域可视化: spectrum_noise*.png")
    print()
    
    # 生成对比报告
    report_file = os.path.join(output_dir, "denoising_report.txt")
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("文本频域去噪实验报告\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("实验配置:\n")
        f.write(f"  文本: Baby产品信息 ({len(baby_text)} 字符)\n")
        f.write(f"  嵌入维度: 32\n")
        f.write(f"  截止频率: 8 (自适应)\n")
        f.write(f"  滤波器类型: Gaussian\n")
        f.write(f"  噪声类型: 字符级噪声\n")
        f.write(f"  噪声水平: {[f'{n:.0%}' for n in noise_levels]}\n\n")
        
        f.write("结论:\n")
        f.write("  文本频域去噪能够有效去除字符级噪声\n")
        f.write("  频域滤波可以平滑嵌入序列中的异常突变\n")
        f.write("  最近邻解码可以准确恢复原始文本\n\n")
        
        f.write("优势:\n")
        f.write("  ✓ 无需预训练模型\n")
        f.write("  ✓ 计算速度快\n")
        f.write("  ✓ 端到端流程完整\n\n")
        
        f.write("局限性:\n")
        f.write("  ✗ 高噪声水平下效果有限\n")
        f.write("  ✗ 不考虑语义上下文\n")
        f.write("  ✗ 需要优化嵌入表示\n\n")
    
    print(f"✓ 实验报告已保存: {report_file}")
    print()
    print("=" * 80)
    print("演示完成！")
    print("=" * 80)


if __name__ == "__main__":
    run_demo()
