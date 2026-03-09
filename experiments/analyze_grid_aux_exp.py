import os
import json
import glob
import pandas as pd
import numpy as np
import argparse

RESULT_DIR = "experiments/aux_weight_exp"

def load_results(exp_dir):
    """加载实验结果"""
    result_files = glob.glob(os.path.join(exp_dir, "*.json"))
    results = []

    for file_path in result_files:
        if ".tmp" in file_path:
            continue

        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                results.append(data)
        except Exception as e:
            print(f"无法读取文件 {file_path}: {e}")

    return results

def extract_best_metrics(results):
    """提取最佳指标"""
    if not results:
        return None

    best_result = None
    best_valid_score = -float('inf')

    for result in results:
        if 'test_results_dict' in result:
            test_score = result['test_results_dict'].get('recall@20', -float('inf'))
            if test_score > best_valid_score:
                best_valid_score = test_score
                best_result = result

    return best_result

def collect_experiments():
    """收集所有实验结果"""
    experiments = []

    # 网格搜索配置
    aux_cl_weights = [0.0005, 0.001, 0.002]
    aux_mask_weights = [0.75, 1.5, 3.0]

    for cl_weight in aux_cl_weights:
        for mask_weight in aux_mask_weights:
            # 计算倍数
            cl_mult = round(cl_weight / 0.001, 1)
            mask_mult = round(mask_weight / 1.5, 1)

            exp_name = f"exp_cl{cl_mult}_mask{mask_mult}"
            exp_dir = os.path.join(RESULT_DIR, exp_name)

            results = load_results(exp_dir)
            best_result = extract_best_metrics(results)

            if best_result:
                experiment_data = {
                    "实验": exp_name,
                    "aux_cl_weight": cl_weight,
                    "aux_mask_weight": mask_weight,
                    "cl倍数": cl_mult,
                    "mask倍数": mask_mult,
                }

                # 提取测试集指标
                if 'test_results_dict' in best_result:
                    for key, value in best_result['test_results_dict'].items():
                        experiment_data[f"Test_{key}"] = value

                # 提取训练信息
                if 'best_epoch' in best_result:
                    experiment_data["最佳Epoch"] = best_result['best_epoch']

                experiments.append(experiment_data)
                print(f"✓ {exp_name}: Test_Recall@20={experiment_data.get('Test_recall@20', 'N/A'):.4f}")
            else:
                print(f"✗ {exp_name}: 未找到有效结果")

    return experiments

def print_comparison_table(experiments, test_only=True):
    """打印对比表格"""
    if not experiments:
        print("没有可用的实验数据")
        return

    df = pd.DataFrame(experiments)

    if test_only:
        # 只选择测试集指标列
        key_metrics = ["实验", "aux_cl_weight", "aux_mask_weight", "cl倍数", "mask倍数", "最佳Epoch",
                      "Test_recall@10", "Test_recall@20",
                      "Test_ndcg@10", "Test_ndcg@20"]
    else:
        # 选择所有指标列
        key_metrics = ["实验", "aux_cl_weight", "aux_mask_weight", "cl倍数", "mask倍数", "最佳Epoch",
                      "Test_precision@10", "Test_precision@20",
                      "Test_recall@10", "Test_recall@20",
                      "Test_ndcg@10", "Test_ndcg@20"]

    available_columns = [col for col in key_metrics if col in df.columns]
    df_table = df[available_columns]

    print("\n" + "="*100)
    print("网格搜索实验结果对比表（仅测试集4指标）")
    print("="*100)
    print(df_table.to_string(index=False))
    print("="*100)

def print_detailed_analysis(experiments):
    """打印详细分析"""
    if len(experiments) < 2:
        return

    # 按cl倍数和mask倍数排序
    df = pd.DataFrame(experiments)

    print("\n" + "="*100)
    print("详细分析")
    print("="*100)

    # 1. 找出整体最优配置
    best_test_recall20 = df.loc[df['Test_recall@20'].idxmax()]
    best_test_ndcg20 = df.loc[df['Test_ndcg@20'].idxmax()]

    print(f"\n1. 最佳Test Recall@20配置:")
    print(f"   实验: {best_test_recall20['实验']}")
    print(f"   aux_cl_weight: {best_test_recall20['aux_cl_weight']} ({best_test_recall20['cl倍数']}x)")
    print(f"   aux_mask_weight: {best_test_recall20['aux_mask_weight']} ({best_test_recall20['mask倍数']}x)")
    print(f"   value: {best_test_recall20['Test_recall@20']:.4f}")

    print(f"\n2. 最佳Test NDCG@20配置:")
    print(f"   实验: {best_test_ndcg20['实验']}")
    print(f"   aux_cl_weight: {best_test_ndcg20['aux_cl_weight']} ({best_test_ndcg20['cl倍数']}x)")
    print(f"   aux_mask_weight: {best_test_ndcg20['aux_mask_weight']} ({best_test_ndcg20['mask倍数']}x)")
    print(f"   value: {best_test_ndcg20['Test_ndcg@20']:.4f}")

    # 2. 网格搜索热力图数据
    print("\n3. Test Recall@20网格搜索热力图:")
    print("\n   cl倍数\\mask倍数 | 0.5x   | 1.0x   | 2.0x")
    print("   " + "-"*55)

    cl_mults = [0.5, 1.0, 2.0]
    mask_mults = [0.5, 1.0, 2.0]

    for cl_mult in cl_mults:
        row_data = []
        for mask_mult in mask_mults:
            exp = df[(df['cl倍数'] == cl_mult) & (df['mask倍数'] == mask_mult)]
            if len(exp) > 0:
                row_data.append(f"{exp.iloc[0]['Test_recall@20']:.4f}")
            else:
                row_data.append("N/A")
        row_str = " | ".join([f"{d:<10}" for d in row_data])
        print(f"   {cl_mult}x               | {row_str}")

    print("\n4. Test NDCG@20网格搜索热力图:")
    print("\n   cl倍数\\mask倍数 | 0.5x   | 1.0x   | 2.0x")
    print("   " + "-"*55)

    for cl_mult in cl_mults:
        row_data = []
        for mask_mult in mask_mults:
            exp = df[(df['cl倍数'] == cl_mult) & (df['mask倍数'] == mask_mult)]
            if len(exp) > 0:
                row_data.append(f"{exp.iloc[0]['Test_ndcg@20']:.4f}")
            else:
                row_data.append("N/A")
        row_str = " | ".join([f"{d:<10}" for d in row_data])
        print(f"   {cl_mult}x               | {row_str}")

    # 3. 辅助任务独立贡献分析
    print("\n5. 辅助任务独立贡献分析:")
    print("\n   5.1 固定mask=1.5x，调整cl权重:")
    mask_fixed_df = df[df['mask倍数'] == 1.0].sort_values('cl倍数')
    print("\n   实验        | cl倍数 | Recall@20 | NDCG@20")
    print("   " + "-"*55)
    for _, exp in mask_fixed_df.iterrows():
        print(f"   {exp['实验']:<12} | {exp['cl倍数']:<7} | {exp['Test_recall@20']:<10} | {exp['Test_ndcg@20']:<10}")

    print("\n   5.2 固定cl=1.0x，调整mask权重:")
    cl_fixed_df = df[df['cl倍数'] == 1.0].sort_values('mask倍数')
    print("\n   实验        | mask倍数 | Recall@20 | NDCG@20")
    print("   " + "-"*55)
    for _, exp in cl_fixed_df.iterrows():
        print(f"   {exp['实验']:<12} | {exp['mask倍数']:<9} | {exp['Test_recall@20']:<10} | {exp['Test_ndcg@20']:<10}")

    print("="*100)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-only", action="store_true", help="只显示测试集结果")
    args = parser.parse_args()

    print("========================================")
    print("辅助任务权重网格搜索 - 结果分析")
    print("========================================")
    print()

    # 收集实验结果
    print("步骤1: 收集实验结果...")
    experiments = collect_experiments()

    if not experiments:
        print("\n错误: 未找到任何有效的实验结果")
        print(f"请确认实验目录 {RESULT_DIR} 中有结果文件")
        return

    print()

    # 打印对比表格
    print("步骤2: 打印对比表格...")
    print_comparison_table(experiments, test_only=args.test_only)

    # 打印详细分析
    print("步骤3: 打印详细分析...")
    print_detailed_analysis(experiments)

    print()

if __name__ == "__main__":
    main()
