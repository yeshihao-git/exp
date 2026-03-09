import os
import json
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

# 设置中文字体
rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
rcParams['axes.unicode_minus'] = False

# 实验目录
RESULT_DIR = "experiments/comprehensive_aux_weight_exp"

# 实验配置
EXPERIMENTS = [
    {"name": "exp_cl0.5_mask0.5", "cl_weight": 0.0005, "mask_weight": 0.75},
    {"name": "exp_cl0.5_mask1.0", "cl_weight": 0.0005, "mask_weight": 1.5},
    {"name": "exp_cl0.5_mask2.0", "cl_weight": 0.0005, "mask_weight": 3.0},
    {"name": "exp_cl1.0_mask0.5", "cl_weight": 0.001, "mask_weight": 0.75},
    {"name": "exp_cl1.0_mask1.0", "cl_weight": 0.001, "mask_weight": 1.5},
    {"name": "exp_cl1.0_mask2.0", "cl_weight": 0.001, "mask_weight": 3.0},
    {"name": "exp_cl2.0_mask0.5", "cl_weight": 0.002, "mask_weight": 0.75},
    {"name": "exp_cl2.0_mask1.0", "cl_weight": 0.002, "mask_weight": 1.5},
    {"name": "exp_cl2.0_mask2.0", "cl_weight": 0.002, "mask_weight": 3.0},
]

# 需要绘制的指标
METRICS = ["recall@10", "recall@20", "ndcg@10", "ndcg@20"]

# 收集结果
results = []

for exp in EXPERIMENTS:
    exp_dir = os.path.join(RESULT_DIR, exp["name"])
    
    if not os.path.exists(exp_dir):
        print(f"⚠ 警告: {exp_dir} 不存在，跳过")
        continue
    
    # 读取所有JSON文件
    json_files = [f for f in os.listdir(exp_dir) if f.endswith('.json')]
    
    if not json_files:
        print(f"⚠ 警告: {exp_dir} 中没有JSON文件，跳过")
        continue
    
    # 使用第一个JSON文件（应该只有一个）
    json_file = os.path.join(exp_dir, json_files[0])
    
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        test_results = data.get("test_results_dict", {})
        
        result = {
            "name": exp["name"],
            "cl_weight": exp["cl_weight"],
            "mask_weight": exp["mask_weight"],
            "metrics": {}
        }
        
        for metric in METRICS:
            result["metrics"][metric] = test_results.get(metric, 0.0)
        
        results.append(result)
        print(f"✓ 读取成功: {exp['name']}")
        
    except Exception as e:
        print(f"✗ 读取失败: {exp['name']}, 错误: {e}")

if not results:
    print("\n❌ 没有找到任何有效的实验结果")
    exit(1)

print(f"\n共收集到 {len(results)} 个实验结果\n")

# 打印结果表格
print("=" * 100)
print(f"{'实验名称':<20} {'aux_cl_weight':<15} {'aux_mask_weight':<15} {'Recall@10':<12} {'Recall@20':<12} {'NDCG@10':<12} {'NDCG@20':<12}")
print("=" * 100)

for res in results:
    print(f"{res['name']:<20} {res['cl_weight']:<15.6f} {res['mask_weight']:<15.2f} "
          f"{res['metrics']['recall@10']:<12.6f} {res['metrics']['recall@20']:<12.6f} "
          f"{res['metrics']['ndcg@10']:<12.6f} {res['metrics']['ndcg@20']:<12.6f}")
print("=" * 100)

# 找出最佳配置
for metric in METRICS:
    best_res = max(results, key=lambda x: x['metrics'][metric])
    print(f"\n🏆 {metric} 最佳配置: {best_res['name']} "
          f"(cl={best_res['cl_weight']:.6f}, mask={best_res['mask_weight']:.2f}), "
          f"值={best_res['metrics'][metric]:.6f}")

# 绘制折线图
print("\n生成折线图...")

# 设置图表大小
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Auxiliary Task Weights Impact on Performance (Baby Dataset)', fontsize=16, fontweight='bold')

# 按aux_cl_weight分组绘制
cl_weights = sorted(list(set([r['cl_weight'] for r in results])))
colors = plt.cm.Set1(np.linspace(0, 1, len(cl_weights)))

metric_idx = 0
for i in range(2):
    for j in range(2):
        ax = axes[i, j]
        metric = METRICS[metric_idx]
        
        # 对每个aux_cl_weight，绘制aux_mask_weight对性能的影响
        for idx, cl_weight in enumerate(cl_weights):
            mask_weights = []
            values = []
            
            for res in results:
                if res['cl_weight'] == cl_weight:
                    mask_weights.append(res['mask_weight'])
                    values.append(res['metrics'][metric])
            
            # 按mask_weight排序
            sorted_pairs = sorted(zip(mask_weights, values), key=lambda x: x[0])
            mask_weights = [p[0] for p in sorted_pairs]
            values = [p[1] for p in sorted_pairs]
            
            ax.plot(mask_weights, values, marker='o', markersize=8, linewidth=2,
                   label=f'CL={cl_weight:.4f}', color=colors[idx])
        
        ax.set_xlabel('aux_mask_weight', fontsize=12, fontweight='bold')
        ax.set_ylabel(metric.upper(), fontsize=12, fontweight='bold')
        ax.set_title(f'{metric.upper()} Performance', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=10)
        
        metric_idx += 1

plt.tight_layout()

# 保存图表
output_path = os.path.join(RESULT_DIR, "aux_weight_performance_curves.png")
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ 折线图已保存到: {output_path}")

# 另外绘制一张组合图（所有指标在同一图中）
fig2, ax2 = plt.subplots(figsize=(12, 7))

for metric in METRICS:
    # 计算每个实验的平均性能
    for cl_weight in cl_weights:
        mask_weights = []
        values = []
        
        for res in results:
            if res['cl_weight'] == cl_weight:
                mask_weights.append(res['mask_weight'])
                values.append(res['metrics'][metric])
        
        sorted_pairs = sorted(zip(mask_weights, values), key=lambda x: x[0])
        mask_weights = [p[0] for p in sorted_pairs]
        values = [p[1] for p in sorted_pairs]
        
        ax2.plot(mask_weights, values, marker='o', markersize=6, linewidth=2,
                label=f'{metric} (CL={cl_weight:.4f})')

ax2.set_xlabel('aux_mask_weight', fontsize=13, fontweight='bold')
ax2.set_ylabel('Performance', fontsize=13, fontweight='bold')
ax2.set_title('All Metrics vs aux_mask_weight (Baby Dataset)', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend(loc='best', fontsize=9, ncol=2)

output_path2 = os.path.join(RESULT_DIR, "aux_weight_all_metrics.png")
plt.savefig(output_path2, dpi=300, bbox_inches='tight')
print(f"✓ 组合折线图已保存到: {output_path2}")

print("\n✅ 分析完成！")
print(f"\n实验目录: {RESULT_DIR}")
print(f"结果图表:")
print(f"  1. {output_path}")
print(f"  2. {output_path2}")
