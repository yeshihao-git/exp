#!/bin/bash

# 辅助任务权重网格搜索实验脚本
# 目标：探索aux_cl_weight和aux_mask_weight的不同组合

# 基础配置
DATASET="baby"
METHOD="mig_gt"
GPU="0"
SEED=42
RESULT_DIR="experiments/grid_aux_exp"

# 快速测试配置
NUM_EPOCHS=50
PATIENCE=30
VALIDATION_FREQ=10

# 网格搜索配置
# 图对比学习权重: [0.0005, 0.001, 0.002] (0.5x, 1x, 2x)
# 特征掩码权重: [0.75, 1.5, 3.0] (0.5x, 1x, 2x)
AUX_CL_WEIGHTS=(0.0005 0.001 0.002)
AUX_MASK_WEIGHTS=(0.75 1.5 3.0)

# 创建结果目录
mkdir -p $RESULT_DIR

# 基础命令模板
BASE_CMD="python main.py \
    --dataset $DATASET \
    --method $METHOD \
    --gpu $GPU \
    --seed $SEED \
    --result_dir $RESULT_DIR"

echo "========================================="
echo "辅助任务权重网格搜索实验"
echo "数据集: $DATASET"
echo "方法: $METHOD"
echo "网格大小: 3 x 3 = 9 个实验"
echo "========================================="

# 网格搜索
exp_count=0
total_exps=${#AUX_CL_WEIGHTS[*]}*${#AUX_MASK_WEIGHTS[*]}

for cl_weight in "${AUX_CL_WEIGHTS[@]}"; do
    for mask_weight in "${AUX_MASK_WEIGHTS[@]}"; do
        exp_count=$((exp_count + 1))
        
        # 计算倍数
        cl_mult=$(python3 -c "print(round($cl_weight / 0.001, 1))")
        mask_mult=$(python3 -c "print(round($mask_weight / 1.5, 1))")
        
        # 实验名称
        exp_name="exp_cl${cl_mult}_mask${mask_mult}"
        
        echo ""
        echo "【实验 $exp_count/$total_exps】$exp_name"
        echo "  aux_cl_weight = $cl_weight (${cl_mult}x)"
        echo "  aux_mask_weight = $mask_weight (${mask_mult}x)"
        
        # 运行实验
        $BASE_CMD \
            --aux_cl_weight $cl_weight \
            --aux_mask_weight $mask_weight \
            --num_epochs $NUM_EPOCHS \
            --patience $PATIENCE \
            --validation_freq $VALIDATION_FREQ \
            --result_dir $RESULT_DIR/$exp_name
        
        if [ $? -eq 0 ]; then
            echo "✓ $exp_name 完成"
        else
            echo "✗ $exp_name 失败"
        fi
    done
done

echo ""
echo "========================================="
echo "所有实验完成！"
echo "========================================="
echo ""
echo "实验目录: $RESULT_DIR"
echo ""
echo "运行以下命令分析结果（仅测试集4指标）："
echo "  python experiments/analyze_grid_aux_exp.py"
echo ""
