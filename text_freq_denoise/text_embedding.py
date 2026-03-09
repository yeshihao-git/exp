#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文本嵌入模块

功能：将文本转换为嵌入张量
"""

import torch
import torch.nn as nn
import string


class CharacterEmbedding(nn.Module):
    """字符级嵌入"""
    
    def __init__(self, embedding_dim=32, max_chars=128):
        """
        参数:
            embedding_dim: 嵌入维度
            max_chars: 支持的最大字符数（ASCII 0-127）
        """
        super(CharacterEmbedding, self).__init__()
        self.embedding_dim = embedding_dim
        self.max_chars = max_chars
        
        # 字符到索引的映射
        self.char_to_idx = {chr(i): i for i in range(max_chars)}
        
        # 嵌入层
        self.embedding = nn.Embedding(max_chars, embedding_dim)
        
        # 初始化嵌入权重（正态分布）
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)
    
    def encode(self, text):
        """
        将文本编码为嵌入张量
        
        参数:
            text: 输入文本字符串
        
        返回:
            embedding_tensor: (seq_len, embedding_dim)
        """
        # 字符映射为索引
        char_indices = []
        for char in text:
            if char in self.char_to_idx:
                char_indices.append(self.char_to_idx[char])
            else:
                # 未知字符使用0
                char_indices.append(0)
        
        # 转换为张量
        indices_tensor = torch.tensor(char_indices, dtype=torch.long)
        
        # 获取嵌入
        embedding_tensor = self.embedding(indices_tensor)
        
        return embedding_tensor
    
    def get_embeddings(self):
        """
        获取所有字符的嵌入矩阵
        
        返回:
            embeddings: (max_chars, embedding_dim)
        """
        indices = torch.arange(self.max_chars)
        return self.embedding(indices)


class TextEmbedding(nn.Module):
    """文本嵌入（支持字符和单词级别）"""
    
    def __init__(self, embedding_type='char', embedding_dim=32, max_vocab_size=10000):
        """
        参数:
            embedding_type: 'char' 或 'word'
            embedding_dim: 嵌入维度
            max_vocab_size: 最大词汇表大小（仅用于word级别）
        """
        super(TextEmbedding, self).__init__()
        self.embedding_type = embedding_type
        
        if embedding_type == 'char':
            self.embedding = CharacterEmbedding(embedding_dim)
        elif embedding_type == 'word':
            self.char_to_word = {}
            self.word_to_idx = {'<pad>': 0, '<unk>': 1}
            self.idx_to_word = {0: '<pad>', 1: '<unk>'}
            self.next_idx = 2
            self.embedding = nn.Embedding(max_vocab_size, embedding_dim)
            nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)
    
    def encode(self, text):
        """
        编码文本
        
        参数:
            text: 输入文本
        
        返回:
            embedding_tensor: (seq_len, embedding_dim)
        """
        if self.embedding_type == 'char':
            return self.embedding.encode(text)
        elif self.embedding_type == 'word':
            # 简单词级别编码（按空格分割）
            words = text.split()
            indices = []
            for word in words:
                if word not in self.word_to_idx:
                    self.word_to_idx[word] = self.next_idx
                    self.idx_to_word[self.next_idx] = word
                    self.next_idx += 1
                indices.append(self.word_to_idx[word])
            
            indices_tensor = torch.tensor(indices, dtype=torch.long)
            return self.embedding(indices_tensor)
    
    def get_vocab_size(self):
        """获取词汇表大小"""
        if self.embedding_type == 'char':
            return self.embedding.max_chars
        else:
            return len(self.word_to_idx)
    
    def get_embeddings(self):
        """获取嵌入矩阵"""
        if self.embedding_type == 'char':
            return self.embedding.get_embeddings()
        else:
            indices = torch.arange(self.get_vocab_size())
            return self.embedding(indices)


if __name__ == "__main__":
    print("=== 文本嵌入测试 ===")
    
    # 测试字符级嵌入
    char_embedding = CharacterEmbedding(embedding_dim=32)
    test_text = "Hello world!"
    
    print(f"\n测试文本: {test_text}")
    embedding_tensor = char_embedding.encode(test_text)
    print(f"嵌入张量形状: {embedding_tensor.shape}")
    print(f"嵌入张量: {embedding_tensor}")
    
    # 测试获取所有字符嵌入
    all_embeddings = char_embedding.get_embeddings()
    print(f"\n所有字符嵌入形状: {all_embeddings.shape}")
