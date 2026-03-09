#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文本噪声生成模块

功能：在文本中添加字符级噪声
"""

import random
import string


def add_character_noise(text, noise_prob=0.2):
    """
    添加字符级噪声
    
    噪声类型：
    1. 字符替换：随机替换为其他字符
    2. 字符插入：随机插入新字符
    3. 字符删除：随机删除字符
    
    参数:
        text: 原始文本
        noise_prob: 噪声概率（每个字符被扰动的概率）
    
    返回:
        noisy_text: 添加噪声后的文本
        noise_stats: 噪声统计信息
    """
    if not text:
        return text, {"total_chars": 0, "noisy_chars": 0}
    
    chars = list(text)
    original_chars = len(chars)
    noisy_count = 0
    
    # 支持的字符集（ASCII可打印字符）
    printable_chars = string.ascii_letters + string.digits + string.punctuation + ' \n\t'
    
    i = 0
    while i < len(chars):
        if random.random() < noise_prob:
            noisy_count += 1
            noise_type = random.choice(['replace', 'replace', 'insert', 'delete'])
            
            if noise_type == 'replace' and chars[i] != ' ' and chars[i] != '\n':
                old_char = chars[i]
                new_char = random.choice([c for c in printable_chars if c != old_char and c != ' '])
                chars[i] = new_char
                
            elif noise_type == 'insert':
                new_char = random.choice([c for c in printable_chars if c not in [' ', '\n', '\t']])
                chars.insert(i, new_char)
                i += 1
                
            elif noise_type == 'delete' and len(chars) > 1:
                del chars[i]
                i -= 1
        
        i += 1
    
    noisy_text = ''.join(chars)
    
    noise_stats = {
        "total_chars": original_chars,
        "noisy_chars": noisy_count,
        "noise_ratio": noisy_count / original_chars if original_chars > 0 else 0
    }
    
    return noisy_text, noise_stats


def add_spelling_noise(text, error_prob=0.15):
    """
    添加拼写错误噪声（更真实的错误）
    
    错误类型：
    1. 相邻字母交换：'teh' -> 'the'
    2. 字符重复：'letetr' -> 'letter'
    3. 字符缺失：'lter' -> 'letter'
    4. 键盘邻近错误：'t' -> 'y', 'g', 'r', 'f', 'b'
    
    参数:
        text: 原始文本
        error_prob: 每个单词出错概率
    
    返回:
        noisy_text: 添加拼写错误的文本
    """
    words = text.split()
    
    for i, word in enumerate(words):
        if len(word) > 2 and random.random() < error_prob:
            error_type = random.choice(['swap', 'duplicate', 'missing', 'keyboard'])
            
            if error_type == 'swap' and len(word) > 2:
                j = random.randint(0, len(word) - 2)
                word = word[:j] + word[j+1] + word[j] + word[j+2:]
                
            elif error_type == 'duplicate' and len(word) > 1:
                j = random.randint(0, len(word) - 1)
                word = word[:j] + word[j] + word[j:]
                
            elif error_type == 'missing' and len(word) > 2:
                j = random.randint(0, len(word) - 1)
                word = word[:j] + word[j+1:]
                
            elif error_type == 'keyboard':
                keyboard_map = {
                    'q': 'was', 'w': 'qeas', 'e': 'wrsd', 'r': 'etfd', 't': 'ryfg',
                    'y': 'tugh', 'u': 'yijh', 'i': 'uokj', 'o': 'ipkl', 'p': 'ol',
                    'a': 'qszw', 's': 'awxdz', 'd': 'sxecf', 'f': 'dcrvg', 'g': 'ftvbr',
                    'h': 'gbyn', 'j': 'hubm', 'k': 'jinl', 'l': 'kom', 'z': 'asx',
                    'x': 'zsdc', 'c': 'xdfv', 'v': 'cfgb', 'b': 'vghn', 'n': 'bhjm',
                    'm': 'njk'
                }
                j = random.randint(0, len(word) - 1)
                char = word[j].lower()
                if char in keyboard_map:
                    new_char = random.choice(keyboard_map[char])
                    if word[j].isupper():
                        new_char = new_char.upper()
                    word = word[:j] + new_char + word[j+1:]
            
            words[i] = word
    
    noisy_text = ' '.join(words)
    return noisy_text


def generate_noisy_text_variants(text, num_variants=3, noise_prob=0.2):
    """
    生成多个噪声变体
    
    参数:
        text: 原始文本
        num_variants: 生成变体数量
        noise_prob: 噪声概率
    
    返回:
        variants: 噪声变体列表
    """
    variants = []
    for i in range(num_variants):
        if i % 2 == 0:
            noisy_text, stats = add_character_noise(text, noise_prob)
        else:
            noisy_text = add_spelling_noise(text, noise_prob)
        variants.append((noisy_text, stats))
    
    return variants


if __name__ == "__main__":
    test_text = "Hello, this is a test sentence for text denoising."
    
    print("=== 文本噪声生成测试 ===")
    print(f"\n原始文本: {test_text}")
    print(f"文本长度: {len(test_text)} 字符")
    
    noisy_text, stats = add_character_noise(test_text, noise_prob=0.3)
    print(f"\n添加噪声后: {noisy_text}")
    print(f"噪声统计: {stats}")
    
    spelling_text = add_spelling_noise(test_text, error_prob=0.3)
    print(f"\n拼写错误: {spelling_text}")
