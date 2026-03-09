import os
import json
import glob
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

RESULT_DIR = "experiments/grid_aux_exp"
OUTPUT_DIR = "experiments/grid_aux_exp/plots"

# 网格配置
AUX_CL_WEIGHTS = [0.0005, 0.001, 0.002]  # 0.5x, 1x, 2x
AUX_MASK_WEIGHTS = [0.75, 1.5, 3.0]      # 0.5x, 1x, 2x
CL_LABELS = ['0.5x', '1x', '2x']
MASK_LABELS = ['0.5x', '1x', '2x']

# 目标指标
METRICS = ['recall@10', 'recall@20', 'ndcg@10', 'ndcg@20']

def load_results(exp_dir):
    """加载实验结果"""
    result_files = glob.glob(os.path.join(exp_dir, "*.json"))
    results = {}

    for file_path in result_files:
        if ".tmp" in file_path:
            continue

        try:
            with open(file_path, 'r') as f:
                data = json.load(f)

            # 解析实验名称
            exp_name = os.path.basename(exp_dir)
            cl_mult = exp_name.split('_')[1].replace('cl', '').replace('mask', '')
            mask_mult = exp_name.split('_')[2].replace('mask', '')

            # 提取测试集指标
            if 'test_results_dict' in data:
                test_metrics = {}
                for metric in METRICS:
                    if metric in data['test_results_dict']:
                        test_metrics[metric] = data['test_results_dict'][metric]
                results[exp_name] = test_metrics

        except Exception as e:
            print(f"无法读取文件 {file_path}: {e}")

    return results

def organize_results_grid(results):
    """将结果组织成3×3网格"""
    grid_data = {metric: np.zeros((3, 3)) for metric in METRICS}

    for exp_name, metrics in results.items():
        # 解析实验名称
        cl_mult_str = exp_name.split('_')[1].replace('cl', '').replace('mask', '')
        mask_mult_str = exp_name.split('_')[2].replace('mask', '')

        try:
            cl_idx = CL_LABELS.index(cl_mult_str)
            mask_idx = MASK_LABELS.index(mask_mult_str)
        except ValueError:
            continue

        # 填充网格数据
        for metric in METRICS:
            if metric in metrics:
                grid_data[metric][cl_idx, mask_idx] = metrics[metric]

    return grid_data

def plot_heatmaps(grid_data):
    """绘制热力图"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for idx, (metric, ax) in enumerate(zip(METRICS, axes)):
        data = grid_data[metric]

        # 绘制热力图
        im = ax.imshow(data, cmap='YlOrRd', aspect='auto', vmin=data.min(), vmax=data.max())

        # 设置坐标轴
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(MASK_LABELS, fontsize=12)
        ax.set_yticklabels(CL_LABELS, fontsize=12)

        # 添加数值标注
        for i in range(3):
            for j in range(3):
                text = ax.text(j, i, f'{data[i, j]:.4f}',
                              ha="center", va="center", color="black", fontsize=10)

        # 设置标题和标签
        ax.set_title(f'Test {metric}', fontsize=14, fontweight='bold')
        ax.set_xlabel('aux_mask_weight', fontsize=12)
        if idx % 2 == 0:
            ax.set_ylabel('aux_cl_weight', fontsize=12)

        # 添加色条
        cbar = plt.colorbar(im, ax=ax)
        cbar.ax.tick_params(labelsize=10)

    plt.suptitle('Auxiliary Task Weight Grid Search (3×3)', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()

    # 保存图片
    heatmap_path = os.path.join(OUTPUT_DIR, 'grid_search_heatmaps.png')
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    print(f"✓ 热力图已保存: {heatmap_path}")

    plt.close()

def plot_line_comparison(grid_data):
    """绘制折线图对比"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    # 1. 固定mask=1.0x，变化cl权重
    mask_fixed_idx = 1  # mask=1.0x的索引
    cl_colors = ['#e74c3c', '#3498db', '#2ecc71']
    mask_colors = ['#f39c12', '#9b59b6', '#1abc9c']

    for idx, (metric, ax) in enumerate(zip(METRICS, axes)):
        data = grid_data[metric]

        # 固定mask=1.0x，绘制cl权重曲线
        ax.plot(CL_LABELS, data[:, mask_fixed_idx], 
                marker='o', linewidth=2.5, markersize=10, color=cl_colors[0],
                label=f'mask={MASK_LABELS[mask_fixed_idx]}')

        # 固定cl=1.0x，绘制mask权重曲线
        ax.plot(MASK_LABELS, data[1, :],
                marker='s', linewidth=2.5, markersize=10, color=mask_colors[1],
                label=f'cl={CL_LABELS[1]}', linestyle='--')

        ax.set_xlabel('Weight Multiplier', fontsize=12)
        ax.set_ylabel(f'{metric}', fontsize=12)
        ax.set_title(f'Test {metric} Comparison', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Auxiliary Task Weight Line Comparison', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()

    # 保存图片
    line_path = os.path.join(OUTPUT_DIR, 'line_comparison.png')
    plt.savefig(line_path, dpi=300, bbox_inches='tight')
    print(f"✓ 折线对比图已保存: {line_path}")

    plt.close()

def plot_3d_surface(grid_data, metric='recall@20'):
    """绘制3D图"""
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    data = grid_data[metric]
    X, Y = np.meshgrid(range(3), range(3))

    # 绘制3D表面
    surf = ax.plot_surface(X, Y, data, cmap='viridis', alpha=0.8)

    # 设置坐标轴
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(MASK_LABELS, fontsize=11)
    ax.set_yticklabels(CL_LABELS, fontsize=11)
    ax.set_xlabel('aux_mask_weight', fontsize=12)
    ax.set_ylabel('aux_cl_weight', fontsize=12)
    ax.set_zlabel(f'{metric}', fontsize=12)

    ax.set_title(f'3D Surface - {metric}', fontsize=14, fontweight='bold')

    # 保存图片
    surf_path = os.path.join(OUTPUT_DIR, f'3d_surface_{metric.replace("@", "_")}.png')
    plt.savefig(surf_path, dpi=300, bbox_inches='tight')
    print(f"✓ 3D图已保存: {surf_path}")

    plt.close()

def print_summary_table(grid_data):
    """打印总结表格"""
    print("\n" + "="*100)
    print("3×3网格搜索实验结果总结")
    print("="*100)

    # 为每个指标创建一个表格
    for metric in METRICS:
        print(f"\nTest {metric}:")
        print(f"\n   cl_weight\\mask_weight | {' | '.join(MASK_LABELS)}")
        print("   " + "-"*65)

        for cl_idx, cl_label in enumerate(CL_LABELS):
            row_values = []
            for mask_idx, mask_label in enumerate(MASK_LABELS):
                value = grid_data[metric][cl_idx, mask_idx]
                row_values.append(f"{value:.4f}")

            print(f"   {cl_label:<10} | {' | '.join(row_values)}")

    # 找出最优配置
    print("\n" + "="*100)
    print("最优配置分析:")
    print("="*100)

    for metric in METRICS:
        data = grid_data[metric]
        flat_idx = np.unravel_index(data.argmax(), data.shape)
        best_cl_idx, best_mask_idx = flat_idx

        print(f"\nTest {metric} 最优配置:")
        print(f"   aux_cl_weight: {AUX_CL_WEIGHTS[best_cl_idx]} ({CL_LABELS[best_cl_idx]})")
        print(f"   aux_mask_weight: {AUX_MASK_WEIGHTS[best_mask_idx]} ({MASK_LABELS[best_mask_idx]})")
        print(f"   value: {data[best_cl_idx, best_mask_idx]:.4f}")

    print("\n" + "="*100)

def main():
    print("========================================")
    print("3×3网格搜索性能可视化")
    print("========================================")
    print()

    # 加载实验结果
    print("步骤1: 加载实验结果...")
    results = load_results(RESULT_DIR)

    if not results:
        print(f"\n错误: 未找到实验结果")
        print(f"请确认实验目录 {RESULT_DIR} 中有结果文件")
        print(f"当前实验配置: {len(AUX_CL_WEIGHTS)} × {len(AUX_MASK_WEIGHTS)} = {len(AUX_CL_WEIGHTS) * len(AUX_MASK_WEIGHTS)} 个实验")
        return

    print(f"✓ 成功加载 {len(results)} 个实验结果")

    # 组织网格数据
    print("\n步骤2: 组织网格数据...")
    grid_data = organize_results_grid(results)

    # 打印总结表格
    print("\n步骤3: 打印总结表格...")
    print_summary_table(grid_data)

    # 生成可视化
    print("\n步骤4: 生成可视化...")

    # 1. 热力图
    print("   生成热力图...")
    plot_heatmaps(grid_data)

    # 2. 折线图
    print("   生成折线对比图...")
    plot_line_comparison(grid_data)

    # 3. 3D图（只为recall@20和ndcg@20）
    print("   生成3D图...")
    plot_3d_surface(grid_data, 'recall@20')
    plot_3d_surface(grid_data, 'ndcg@20')

    print(f"\n========================================")
    print(f"所有可视化已保存到: {OUTPUT_DIR}")
    print(f"========================================")

if __name__ == "__main__":
    main()
