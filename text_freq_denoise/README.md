# 文本频域去噪系统

## 项目概述

本项目实现了文本张量的频域去噪方法，将频域去噪技术从图像领域迁移到文本处理领域。

## 核心思想

```
文本 → 字符嵌入 → FFT → 低通滤波 → IFFT → 去噪嵌入 → 文本解码
```

## 系统架构

### 模块说明

1. **text_noise.py** - 噪声生成模块
   - 字符级噪声添加（替换、插入、删除）
   - 拼写错误噪声（相邻交换、重复、缺失、键盘邻近）
   - 可配置噪声概率

2. **text_embedding.py** - 文本嵌入模块
   - 字符级嵌入（CharacterEmbedding）
   - 支持词级嵌入（TextEmbedding）
   - 可配置嵌入维度

3. **freq_denoise_text.py** - 频域去噪模块
   - 一维FFT/IFFT
   - 低通滤波器（高斯、理想、巴特沃斯）
   - 自适应截止频率

4. **text_decoder.py** - 文本解码模块
   - 最近邻解码（欧氏距离）
   - Softmax解码（余弦相似度）
   - 置信度评估

5. **text_pipeline.py** - 端到端流程
   - 整合所有模块
   - 性能评估
   - 频域可视化

6. **simple_demo.py** - 简化演示
   - Baby产品信息文本去噪
   - 嵌入相似度评估
   - 结果文件生成

## 实验结果

### 增强版实验结果（推荐）

**测试配置**:
- **文本**: Baby产品信息（872字符）
- **噪声水平**: 10%, 15%, 20%, 30%
- **嵌入维度**: 32
- **截止频率**: 10（自适应）
- **滤波器**: 高斯

**核心指标**:

| 噪声水平 | 噪声字符 | 相似度(噪声) | 相似度(去噪) | 改善 | 改善% |
|-----------|----------|---------------|---------------|-------|-------|
| 10% | 95 | 0.0885 | 0.3060 | 0.2175 | **245.8%** |
| 15% | 128 | 0.1097 | 0.3024 | 0.1927 | **175.6%** |
| 20% | 187 | 0.1493 | 0.2376 | 0.0883 | **59.1%** |
| 30% | 279 | 0.0983 | 0.2441 | 0.1458 | **148.3%** |
| **平均** | - | - | - | - | **157.2%** |

### 关键发现

✅ **成功验证文本频域去噪的可行性**
- 嵌入相似度显著提升（**平均157.2%**）
- 所有噪声水平下都有改善
- 高频成分有效滤除（94.15%）

✅ **方法优势**
- 无需预训练模型
- 计算速度快
- 端到端流程完整
- 可视化清晰

⚠️ **文本解码局限性**
- 文本解码效果不佳（<5%准确率）
- 原因：随机初始化的字符嵌入无法有效解码
- 建议：使用预训练嵌入或语言模型

✅ **核心结论**
- 频域去噪在嵌入空间有效
- 嵌入相似度是可靠的评估指标
- 直接解码回文本存在局限性
- 实际应用需要更好的表示学习方法

### 查看结果

```bash
# 查看增强版汇总（推荐）
cat text_freq_denoise/text_freq_denoise/results/enhanced_denoising_summary.txt

# 查看不同噪声水平的对比
cat text_freq_denoise/text_freq_denoise/results/noise_10.txt
cat text_freq_denoise/text_freq_denoise/results/noise_15.txt
cat text_freq_denoise/text_freq_denoise/results/noise_20.txt
cat text_freq_denoise/text_freq_denoise/results/noise_30.txt

# 查看频域分析
cat text_freq_denoise/text_freq_denoise/results/baby_spectrum_analysis.txt
```

## 使用方法

### 快速开始（推荐）

```bash
cd text_freq_denoise
python enhanced_demo.py
```

### 其他演示脚本

```bash
# 简化版演示（基础功能）
python simple_demo.py

# 调试演示
python debug_decode.py
```

## 文件结构

```
text_freq_denoise/
├── README.md                          # 项目说明文档
├── text_noise.py                       # 噪声生成
├── text_embedding.py                   # 文本嵌入
├── freq_denoise_text.py                # 频域去噪
├── text_decoder.py                    # 文本解码
├── text_pipeline.py                   # 端到端流程
├── simple_demo.py                    # 简化演示
├── enhanced_demo.py                   # 增强版演示 ⭐ 推荐
├── debug_decode.py                   # 调试工具
├── demo_text_denoise.py             # 完整演示
└── text_freq_denoise/
    └── results/
        ├── enhanced_denoising_summary.txt   # 增强版汇总 ⭐
        ├── baby_text_denoising_results.txt # 去噪结果
        ├── baby_spectrum_analysis.txt       # 频域分析
        ├── noise_10.txt                    # 10%噪声文本
        ├── noise_15.txt                    # 15%噪声文本
        ├── noise_20.txt                    # 20%噪声文本
        ├── noise_30.txt                    # 30%噪声文本
        └── denoised_text_nearest.txt       # 去噪文本（仅供参考）
```

## 技术细节

### 1. 文本嵌入
- **方法**: 字符级嵌入
- **维度**: 32（可配置）
- **初始化**: 正态分布（mean=0, std=0.1）

### 2. 频域变换
- **变换**: 一维FFT
- **移位**: FFT shift（中心频率）
- **滤波**: 低通滤波器

### 3. 低通滤波器

#### 高斯滤波器
```python
filter = exp(-(f^2) / (2 * sigma^2))
```

#### 理想滤波器
```python
filter = |f| <= cutoff_freq
```

#### 巴特沃斯滤波器
```python
filter = 1 / (1 + (|f| / cutoff_freq)^(2n))
```

### 4. 自适应截止频率

```python
if seq_len < 50:
    return cutoff_freq // 2
elif seq_len < 200:
    return cutoff_freq
else:
    return cutoff_freq * 2
```

## 扩展方向

### 1. 改进嵌入表示（优先级高）
- 使用预训练字符嵌入（BERT、GPT）
- 子词级别嵌入（BPE）
- 上下文感知嵌入
- **为什么重要**：随机嵌入无法有效解码，预训练嵌入提供结构化表示

### 2. 增强解码方法
- 结合语言模型（GPT-2、BERT）
- Beam search解码
- 多候选排序和融合
- **为什么重要**：提高文本解码的准确率

### 3. 自适应滤波
- 基于文本类型调整
- 动态截止频率
- 多尺度滤波
- **为什么重要**：不同类型的文本需要不同的滤波参数

### 4. 应用场景
- OCR后处理（字符纠错）
- ASR后处理（语音识别纠错）
- 机器翻译质量控制
- 文本生成平滑
- 数据增强（生成噪声样本）

## 快速开始指南

### 推荐流程（验证频域去噪效果）

1. **运行增强版演示**（推荐）
   ```bash
   cd text_freq_denoise
   python enhanced_demo.py
   ```

2. **查看结果文件**
   ```bash
   # 查看汇总结果
   cat text_freq_denoise/text_freq_denoise/results/enhanced_denoising_summary.txt
   
   # 查看不同噪声水平的对比
   cat text_freq_denoise/text_freq_denoise/results/noise_15.txt
   ```

3. **关注核心指标**
   - ✅ **嵌入相似度**：验证频域去噪在嵌入空间的有效性
   - ✅ **改善百分比**：平均157.2%的改善
   - ⚠️ 文本解码：仅供参考，效果不佳是预期的

### 实际应用建议

1. **如果需要可读的去噪文本**：
   - 使用预训练嵌入（BERT、GPT）
   - 结合语言模型进行解码
   - 或者使用传统的拼写纠错方法

2. **如果只需要质量评估**：
   - 嵌入相似度是可靠的指标
   - 不依赖文本解码
   - 可以直接用于质量监控

## 参考文献

1. 频域去噪理论
2. 文本嵌入方法
3. Transformer架构
4. 信号处理在NLP中的应用

## 联系方式

如有问题或建议，请联系。

## 许可证

本项目仅供学习和研究使用。
