# 特征掩码辅助任务

## 1. 问题定义

给定用户嵌入集合 $\mathcal{U} \in \mathbb{R}^{N \times D}$ 和物品嵌入集合 $\mathcal{V} \in \mathbb{R}^{M \times D}$，其中 $N$ 和 $M$ 分别为用户数和物品数，$D$ 为嵌入维度。

## 2. 特征掩码操作

对于用户表示 $\mathbf{u} \in \mathbb{R}^{N \times D}$ 和物品表示 $\mathbf{v} \in \mathbb{R}^{M \times D}$，应用随机掩码：

$$
\mathbf{\tilde{u}} = \mathbf{u} \odot \mathbf{m}, \quad \mathbf{\tilde{v}} = \mathbf{v} \odot \mathbf{m}$$

其中，$\mathbf{m} \in \{0, 1\}^{D}$ 是掩码向量，每个元素独立以概率 $p_{drop}$ 取值为1（保留）或0（丢弃），即：

$$
P(m_j = 1) = 1 - p_{drop}, \quad P(m_j = 0) = p_{drop}, \quad \forall j \in \{1, \dots, D\}
$$

## 3. 余弦相似度损失

对每个用户 $i$ 和物品 $j$，计算掩码前后表示的余弦相似度损失：

$$
\mathcal{L}_{user}^{(i)} = 1 - \text{cosine}(\mathbf{\tilde{u}}_i, \mathbf{u}_i)$$

$$
\mathcal{L}_{item}^{(j)} = 1 - \text{cosine}(\mathbf{\tilde{v}}_j, \mathbf{v}_j)$$

其中，余弦相似度定义为：

$$
\text{cosine}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \cdot \|\mathbf{b}\|}
$$

## 4. 目标表示分离

目标表示被detach（不参与梯度更新），以稳定训练：

$$
\mathbf{u}_{\text{target}} = \text{detach}(\mathbf{u}), \quad \mathbf{v}_{\text{target}} = \text{detach}(\mathbf{v})
$$

## 5. 可选投影层

引入可学习的投影函数 $f_{\theta}: \mathbb{R}^{D} \rightarrow \mathbb{R}^{K}$，将表示映射到投影空间：

$$
\mathbf{u}_{\text{proj}} = f_{\theta}(\mathbf{u}_{\text{target}}), \quad \mathbf{v}_{\text{proj}} = f_{\theta}(\mathbf{v}_{\text{target}})
$$

## 6. 总体目标函数

特征掩码一致性损失 $\mathcal{L}_{\text{mask}}$ 定义为：

$$
\mathcal{L}_{\text{mask}} = \lambda_{\text{mask}} \left[ \frac{1}{N} \sum_{i=1}^{N} \mathcal{L}_{user}^{(i)} + \frac{1}{M} \sum_{j=1}^{M} \mathcal{L}_{item}^{(j)} \right]
$$

可简化为：

$$
\mathcal{L}_{\text{mask}} = \lambda_{\text{mask}} \left[ 1 - \frac{1}{N} \sum_{i=1}^{N} \frac{\mathbf{\tilde{u}}_i \cdot \mathbf{u}_i}{\|\mathbf{\tilde{u}}_i\| \cdot \|\mathbf{u}_i\|} + 1 - \frac{1}{M} \sum_{j=1}^{M} \frac{\mathbf{\tilde{v}}_j \cdot \mathbf{v}_j}{\|\mathbf{\tilde{v}}_j\| \cdot \|\mathbf{v}_j\|} \right]
$$

## 7. 完整训练目标函数

结合主损失（BPR损失 $\mathcal{L}_{\text{BPR}}$）和其他辅助任务损失（如图对比学习损失 $\mathcal{L}_{\text{CL}}$），总目标函数为：

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BPR}} + \lambda_{\text{CL}} \cdot \mathcal{L}_{\text{CL}} + \lambda_{\text{mask}} \cdot \mathcal{L}_{\text{mask}}
$$

其中：
- $\lambda_{\text{CL}}$：图对比学习辅助任务权重
- $\lambda_{\text{mask}}$：特征掩码辅助任务权重
- $p_{drop}$：通常设为 0.5（50%的特征被随机丢弃）

## 8. 核心原理

特征掩码辅助任务的核心思想是：通过随机丢弃部分特征，强迫模型学习对特征扰动的鲁棒性，提升表示的稳定性和泛化能力。

**一致性学习**：模型学习"即使部分特征被丢弃，生成的表示仍应与原始表示保持一致"

这意味着：
1. 模型不能依赖单一特征
2. 必须学习分布式表示
3. 每个维度都有意义，不能冗余

## 9. 与对比学习的协同

- **对比学习**：跨视图学习（不同模态/表示）
- **特征掩码**：同视图内学习（同一模态的扰动）
- **互补作用**：两者结合提升表示质量

## 10. 符号说明

| 符号 | 含义 |
|------|------|
| $\mathbf{u}, \mathbf{v}$ | 用户、物品原始表示 |
| $\mathbf{\tilde{u}}, \mathbf{\tilde{v}}$ | 掩码后的用户、物品表示 |
| $\mathbf{m}$ | 伯努利掩码向量 |
| $p_{drop}$ | Dropout率（默认0.5） |
| $\lambda_{\text{mask}}$ | 特征掩码损失权重（实验中为1.5） |
| $f_{\theta}$ | 可学习的投影函数（可选） |
| $N, M$ | 用户数、物品数 |
| $D$ | 嵌入维度 |

## 11. 实验参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| $p_{drop}$ | 0.5 | Dropout率，50%的特征被随机丢弃 |
| $\lambda_{\text{mask}}$ | 1.5 | 特征掩码损失权重 |
| detach_targets | True | 是否detach目标表示 |
| projection | None | 投影函数（本实验未使用） |
