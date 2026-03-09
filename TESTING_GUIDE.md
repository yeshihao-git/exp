# MENTOR多任务损失模块测试指南

## 📊 可用的测试Commit

| Commit Hash | 描述 | 启用模块 | 权重配置 |
|-------------|------|----------|----------|
| `cc26619` | 基准（无多任务损失） | 无 | aux_align=0, aux_cl=0, aux_mask=0 |
| `7d51a3d` | 仅图对比学习 | 图对比学习 | aux_align=0, aux_cl=0.001, aux_mask=0 |
| `ca0dd3f` | 仅对齐模块 | 对齐损失 | aux_align=0.1, aux_cl=0, aux_mask=0 |
| `97f9344` | 仅特征掩码 | 特征掩码 | aux_align=0, aux_cl=0, aux_mask=1.5 |
| `cfc95c5` | 图对比学习+特征掩码 | 图对比学习+特征掩码 | aux_align=0, aux_cl=0.001, aux_mask=1.5 |
| `b188bd0` | 所有三个模块 | 对齐+图对比+特征掩码 | aux_align=0.1, aux_cl=0.001, aux_mask=1.5 |

---

## 🚀 快速切换命令

```bash
# 切换到基准（无多任务损失）
git checkout cc26619

# 切换到仅图对比学习
git checkout 7d51a3d

# 切换到仅对齐模块
git checkout ca0dd3f

# 切换到仅特征掩码
git checkout 97f9344

# 切换到图对比学习+特征掩码组合
git checkout cfc95c5

# 切换到所有三个模块
git checkout b188bd0
```

---

## 🎯 运行测试

```bash
# 示例：在baby数据集上测试图对比学习+特征掩码组合
cd ./MIG-GT
git checkout cfc95c5
python main.py --dataset baby --method mig_gt
```

---

## 📝 模块说明

### 1. 对齐损失 (Align Loss)
- **功能**: 多模态(ID/图像/文本)表示的分布对齐
- **实现**: 对齐不同模态的均值和方差
- **权重**: 0.1

### 2. 图对比学习损失 (Graph Contrastive Loss)
- **功能**: 基于InfoNCE的图增强对比学习
- **实现**: 使用两个视图对比学习用户和物品表示
- **权重**: 0.001
- **温度**: 0.2

### 3. 特征掩码损失 (Feature Masking Loss)
- **功能**: 通过Dropout增强特征表示的鲁棒性
- **实现**: Dropout后的特征与MLP变换特征的一致性约束
- **权重**: 1.5
- **Dropout率**: 0.5

---

## 📈 实验建议

1. **基准测试**: 先运行 `cc26619` 获得基线性能
2. **单模块测试**: 分别测试 `7d51a3d`, `ca0dd3f`, `97f9344` 评估单个模块的作用
3. **组合测试**: 运行 `cfc95c5` 测试模块组合的协同效果
4. **全量测试**: 运行 `b188bd0` 测试所有模块同时启用

---

## 🔍 对比分析

建议记录以下指标进行对比：
- Recall@10, Recall@20
- Precision@10, Precision@20
- NDCG@10, NDCG@20
- 训练时间
- 收敛速度
