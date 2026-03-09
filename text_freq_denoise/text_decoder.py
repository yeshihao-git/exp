#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文本解码模块

功能：将嵌入张量解码回文本
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from text_embedding import CharacterEmbedding


class TextDecoder(nn.Module):
    """文本解码器"""
    
    def __init__(self, embedding_model):
        """
        参数:
            embedding_model: 文本嵌入模型实例
        """
        super(TextDecoder, self).__init__()
        self.embedding_model = embedding_model
        
        # 获取所有字符的嵌入
        if hasattr(embedding_model, 'embedding_type'):
            self.embedding_type = embedding_model.embedding_type
            self.all_embeddings = embedding_model.get_embeddings()
        elif hasattr(embedding_model, 'max_chars'):  # CharacterEmbedding
            self.all_embeddings = embedding_model.get_embeddings()  # (max_chars, embedding_dim)
            self.embedding_type = 'char'
        else:
            self.all_embeddings = embedding_model.get_embeddings()
            self.embedding_type = 'word'
    
    def decode(self, clean_tensor, method='nearest'):
        """
        将去噪后的嵌入张量解码为文本
        
        参数:
            clean_tensor: (seq_len, embedding_dim) 去噪后的嵌入张量
            method: 解码方法 ('nearest', 'softmax', 'beam')
        
        返回:
            decoded_text: 解码后的文本
        """
        if self.embedding_type == 'char':
            return self._decode_char(clean_tensor, method)
        else:
            return self._decode_word(clean_tensor, method)
    
    def _decode_char(self, clean_tensor, method='nearest'):
        """字符级解码"""
        seq_len, embedding_dim = clean_tensor.shape
        decoded_chars = []
        
        if method == 'nearest':
            # 欧氏距离：找最近的字符
            # clean_tensor: (seq_len, embedding_dim)
            # all_embeddings: (max_chars, embedding_dim)
            
            for i in range(seq_len):
                char_embedding = clean_tensor[i:i+1, :]  # (1, embedding_dim)
                distances = torch.cdist(char_embedding, self.all_embeddings)  # (1, max_chars)
                best_idx = torch.argmin(distances, dim=1)[0]  # scalar
                
                # 检查索引是否在有效范围内
                idx_val = best_idx.item()
                if 0 <= idx_val < 128:
                    char = chr(idx_val)
                else:
                    # 如果索引超出范围，使用0（空字符）
                    char = chr(0)
                
                decoded_chars.append(char)
        
        elif method == 'softmax':
            # 基于相似度的softmax解码
            for i in range(seq_len):
                char_embedding = clean_tensor[i:i+1, :]
                similarities = F.cosine_similarity(char_embedding, self.all_embeddings, dim=1)
                probs = F.softmax(similarities * 10, dim=0)
                best_idx = torch.argmax(probs)
                
                idx_val = best_idx.item()
                if 0 <= idx_val < 128:
                    char = chr(idx_val)
                else:
                    char = chr(0)
                
                decoded_chars.append(char)
        
        decoded_text = ''.join(decoded_chars)
        return decoded_text
    
    def _decode_word(self, clean_tensor, method='nearest'):
        """词级解码"""
        if hasattr(self.embedding_model, 'idx_to_word'):
            idx_to_word = self.embedding_model.idx_to_word
        else:
            # 字符级模型的词级解码
            return self._decode_char(clean_tensor, method)
        
        seq_len, embedding_dim = clean_tensor.shape
        decoded_words = []
        
        clean_expanded = clean_tensor.unsqueeze(0)
        
        if method == 'nearest':
            distances = torch.cdist(clean_expanded, self.all_embeddings)
            best_indices = torch.argmin(distances, dim=2).squeeze(0)
            
            for idx in best_indices:
                word = idx_to_word.get(idx.item(), '<unk>')
                decoded_words.append(word)
        
        decoded_text = ' '.join(decoded_words)
        return decoded_text
    
    def decode_with_confidence(self, clean_tensor):
        """
        解码并返回置信度
        
        参数:
            clean_tensor: (seq_len, embedding_dim)
        
        返回:
            decoded_text: 解码文本
            confidences: (seq_len,) 每个位置的置信度
        """
        seq_len, embedding_dim = clean_tensor.shape
        decoded_chars = []
        confidences = []
        
        clean_expanded = clean_tensor.unsqueeze(0)
        
        # 计算到所有字符嵌入的距离
        distances = torch.cdist(clean_expanded, self.all_embeddings)  # (1, seq_len, max_chars)
        
        for i in range(seq_len):
            dists = distances[0, i, :]  # (max_chars,)
            best_idx = torch.argmin(dists)
            best_dist = dists[best_idx]
            
            # 置信度：基于距离的倒数（距离越小，置信度越高）
            confidence = 1.0 / (1.0 + best_dist.item())
            confidences.append(confidence)
            
            char = chr(best_idx.item())
            decoded_chars.append(char)
        
        decoded_text = ''.join(decoded_chars)
        return decoded_text, confidences


def calculate_accuracy(original_text, decoded_text):
    """
    计算解码准确率
    
    参数:
        original_text: 原始文本
        decoded_text: 解码文本
    
    返回:
        accuracy: 字符级准确率
        correct_chars: 正确字符数
        total_chars: 总字符数
    """
    # 对齐长度
    min_len = min(len(original_text), len(decoded_text))
    correct = sum(1 for i in range(min_len) if original_text[i] == decoded_text[i])
    total = max(len(original_text), len(decoded_text))
    
    accuracy = correct / total if total > 0 else 1.0
    return accuracy, correct, total


def highlight_differences(original_text, decoded_text):
    """
    高亮显示原始文本和解码文本的差异
    
    参数:
        original_text: 原始文本
        decoded_text: 解码文本
    
    返回:
        diff_str: 差异高亮字符串
    """
    diff_lines = []
    diff_lines.append("原始文本: " + original_text)
    diff_lines.append("解码文本: " + decoded_text)
    diff_lines.append("\n差异标记:")
    
    min_len = min(len(original_text), len(decoded_text))
    
    # 构建差异标记
    original_marked = []
    decoded_marked = []
    
    for i in range(min_len):
        if original_text[i] == decoded_text[i]:
            original_marked.append(original_text[i])
            decoded_marked.append(decoded_text[i])
        else:
            original_marked.append(f'[{original_text[i]}]')
            decoded_marked.append(f'[{decoded_text[i]}]')
    
    # 处理长度差异
    if len(original_text) > min_len:
        original_marked.append(f' [+{len(original_text) - min_len}]')
    elif len(decoded_text) > min_len:
        decoded_marked.append(f' [+{len(decoded_text) - min_len}]')
    
    diff_lines.append("  " + ''.join(original_marked))
    diff_lines.append("  " + ''.join(decoded_marked))
    
    return '\n'.join(diff_lines)


if __name__ == "__main__":
    print("=== 文本解码测试 ===")
    
    # 创建嵌入模型
    embedding_model = CharacterEmbedding(embedding_dim=32)
    
    # 创建解码器
    decoder = TextDecoder(embedding_model)
    
    # 测试解码
    test_text = "Hello world!"
    embedding_tensor = embedding_model.encode(test_text)
    
    print(f"\n原始文本: {test_text}")
    print(f"嵌入张量形状: {embedding_tensor.shape}")
    
    # 解码
    decoded_text = decoder.decode(embedding_tensor, method='nearest')
    print(f"解码文本: {decoded_text}")
    
    # 计算准确率
    accuracy, correct, total = calculate_accuracy(test_text, decoded_text)
    print(f"\n准确率: {accuracy:.2%} ({correct}/{total})")
    
    # 测试带置信度的解码
    decoded_text, confidences = decoder.decode_with_confidence(embedding_tensor)
    print(f"\n带置信度的解码:")
    print(f"文本: {decoded_text}")
    print(f"平均置信度: {sum(confidences)/len(confidences):.3f}")
