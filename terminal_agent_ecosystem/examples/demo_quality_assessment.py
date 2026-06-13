"""清洗质量评估演示

展示智能体如何评估数据清洗后的质量。
"""

import asyncio
import sys

import pandas as pd
import numpy as np

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.agents.intelligent_data_cleaning_agent import (
    IntelligentDataCleaningAgent,
    DataQualityReport
)


async def demonstrate_quality_assessment():
    """演示质量评估机制"""
    print("\n" + "=" * 70)
    print("清洗质量评估机制详解")
    print("=" * 70)

    agent = IntelligentDataCleaningAgent("quality_demo")
    await agent.initialize()

    # ========== 1. 质量分数计算公式 ==========
    print("\n[1] 质量分数计算公式")
    print("-" * 50)
    print("""
质量分数 = 100
         - 缺失值扣分 (最多-30分)
         - 重复值扣分 (最多-20分)
         - 异常值扣分 (最多-20分)
         + 模式置信度加分 (最多+10分)

最终范围: [0, 100]
""")

    # ========== 2. 详细扣分规则 ==========
    print("\n[2] 详细扣分规则")
    print("-" * 50)

    # 创建测试数据
    test_data = pd.DataFrame({
        '完美列': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        '有缺失值': [1, 2, None, 4, 5, None, 7, 8, 9, 10],  # 20%缺失
        '有异常值': [1, 2, 3, 100, 5, 6, 7, 200, 9, 10],     # 100和200是异常
        '有重复值': [1, 1, 1, 2, 2, 3, 3, 3, 3, 3],          # 多个重复
    })

    # 添加重复行
    test_data = pd.concat([test_data, test_data.iloc[[0, 1]]], ignore_index=True)

    print("\n测试数据:")
    print(test_data)

    # 评估质量
    report = await agent.assess_quality_intelligent(test_data)

    print("\n质量报告详情:")
    print(f"  总行数: {report.total_rows}")
    print(f"  总列数: {report.total_columns}")
    print(f"\n质量分数: {report.quality_score:.2f}")

    # ========== 3. 缺失值扣分详解 ==========
    print("\n\n[3] 缺失值扣分详解")
    print("-" * 50)

    total_cells = test_data.size
    total_missing = sum(report.missing_values.values())
    missing_percentage = (total_missing / total_cells) * 100

    print(f"总单元格数: {total_cells}")
    print(f"缺失值总数: {total_missing}")
    print(f"缺失率: {missing_percentage:.2f}%")
    print(f"扣分规则: 缺失率 × 1.5 = {missing_percentage:.2f} × 1.5 = {missing_percentage * 1.5:.2f}分")
    print(f"实际扣分: {min(missing_percentage * 1.5, 30):.2f}分 (最多扣30分)")

    print("\n每列缺失值:")
    for col, count in report.missing_values.items():
        pct = (count / len(test_data)) * 100
        print(f"  {col}: {count}个 ({pct:.1f}%)")

    # ========== 4. 重复值扣分详解 ==========
    print("\n\n[4] 重复值扣分详解")
    print("-" * 50)

    duplicate_percentage = (report.duplicate_rows / len(test_data)) * 100

    print(f"重复行数: {report.duplicate_rows}")
    print(f"重复率: {duplicate_percentage:.2f}%")
    print(f"扣分规则: 重复率 × 2 = {duplicate_percentage:.2f} × 2 = {duplicate_percentage * 2:.2f}分")
    print(f"实际扣分: {min(duplicate_percentage * 2, 20):.2f}分 (最多扣20分)")

    # ========== 5. 异常值扣分详解 ==========
    print("\n\n[5] 异常值扣分详解 (基于学习模式)")
    print("-" * 50)

    total_outliers = sum(report.outliers.values())
    outlier_percentage = (total_outliers / total_cells) * 100

    print(f"异常值总数: {total_outliers}")
    print(f"异常率: {outlier_percentage:.2f}%")
    print(f"扣分规则: 异常率 × 1 = {outlier_percentage:.2f} × 1 = {outlier_percentage:.2f}分")
    print(f"实际扣分: {min(outlier_percentage * 1, 20):.2f}分 (最多扣20分)")

    print("\n每列异常值检测 (基于学习模式):")
    for col, count in report.outliers.items():
        pattern = report.column_patterns[col]
        if pattern['data_type'] == 'numeric':
            normal_range = pattern['pattern'].get('normal_range', {})
            print(f"  {col}: {count}个异常值")
            print(f"    正常范围: [{normal_range.get('lower', 'N/A'):.2f}, {normal_range.get('upper', 'N/A'):.2f}]")

    # ========== 6. 模式置信度加分 ==========
    print("\n\n[6] 模式置信度加分")
    print("-" * 50)

    print("每列学习到的模式置信度:")
    confidence_scores = []
    for col, pattern in report.column_patterns.items():
        conf = pattern.get('confidence', 0)
        data_type = pattern.get('data_type', 'unknown')
        confidence_scores.append(conf)
        print(f"  {col}: {conf:.2f} (类型: {data_type})")

    avg_confidence = np.mean(confidence_scores)
    print(f"\n平均置信度: {avg_confidence:.2f}")
    print(f"加分规则: 平均置信度 × 10 = {avg_confidence:.2f} × 10 = {avg_confidence * 10:.2f}分")
    print(f"实际加分: {min(avg_confidence * 10, 10):.2f}分 (最多加10分)")

    # ========== 7. 完整计算过程 ==========
    print("\n\n[7] 完整计算过程")
    print("-" * 50)

    missing_deduction = min(missing_percentage * 1.5, 30)
    duplicate_deduction = min(duplicate_percentage * 2, 20)
    outlier_deduction = min(outlier_percentage * 1, 20)
    confidence_bonus = min(avg_confidence * 10, 10)

    print(f"""
基础分数:     100.00
缺失值扣分:   -{missing_deduction:.2f}  (缺失率{missing_percentage:.2f}% × 1.5)
重复值扣分:   -{duplicate_deduction:.2f}  (重复率{duplicate_percentage:.2f}% × 2)
异常值扣分:   -{outlier_deduction:.2f}  (异常率{outlier_percentage:.2f}% × 1)
模式置信度加分: +{confidence_bonus:.2f}  (平均置信度{avg_confidence:.2f} × 10)
────────────────────────────────
最终质量分数: {report.quality_score:.2f}
""")

    # ========== 8. 清洗前后对比 ==========
    print("\n\n[8] 清洗前后质量对比")
    print("-" * 50)

    print("清洗前质量报告:")
    print(f"  质量分数: {report.quality_score:.2f}")
    print(f"  问题: {len(report.issues)}个")
    for issue in report.issues[:5]:
        print(f"    - {issue}")

    # 执行清洗
    cleaned_data = await agent.learn_and_clean(test_data)
    cleaned_report = await agent.assess_quality_intelligent(cleaned_data)

    print("\n清洗后质量报告:")
    print(f"  质量分数: {cleaned_report.quality_score:.2f}")
    print(f"  问题: {len(cleaned_report.issues)}个")

    improvement = cleaned_report.quality_score - report.quality_score
    print(f"\n质量提升: +{improvement:.2f}分 ({improvement/report.quality_score*100:.1f}%)")

    # ========== 9. 不同数据集的质量评估 ==========
    print("\n\n[9] 不同数据集的质量评估示例")
    print("-" * 50)

    datasets = [
        ("完美数据", pd.DataFrame({
            'col1': list(range(100)),
            'col2': [f"text_{i}" for i in range(100)],
        })),
        ("50%缺失", pd.DataFrame({
            'col1': [i if i % 2 == 0 else None for i in range(100)],
            'col2': [f"text_{i}" if i % 2 == 0 else None for i in range(100)],
        })),
        ("大量异常值", pd.DataFrame({
            'col1': [i if i < 80 else i * 100 for i in range(100)],
            'col2': [f"text_{i}" for i in range(100)],
        })),
        ("大量重复", pd.DataFrame({
            'col1': [1] * 50 + [2] * 50,
            'col2': ['a'] * 50 + ['b'] * 50,
        })),
    ]

    print(f"\n{'数据集':<15} {'质量分数':>10} {'缺失率':>10} {'异常率':>10}")
    print("-" * 50)

    for name, data in datasets:
        r = await agent.assess_quality_intelligent(data)
        missing = sum(r.missing_values.values()) / data.size * 100
        outlier = sum(r.outliers.values()) / data.size * 100
        print(f"{name:<15} {r.quality_score:>10.1f} {missing:>9.1f}% {outlier:>9.1f}%")


async def main():
    await demonstrate_quality_assessment()

    print("\n\n" + "=" * 70)
    print("总结")
    print("=" * 70)
    print("""
质量评估核心机制:

1. 缺失值扣分 (最多-30分)
   - 公式: 缺失率 × 1.5
   - 鼓励数据完整性

2. 重复值扣分 (最多-20分)
   - 公式: 重复率 × 2
   - 鼓励数据唯一性

3. 异常值扣分 (最多-20分)
   - 公式: 异常率 × 1
   - 基于学习的模式识别异常

4. 模式置信度加分 (最多+10分)
   - 公式: 平均置信度 × 10
   - 奖励数据一致性

智能特点:
- 异常值检测基于学习模式，不是固定规则
- 模式置信度反映数据的一致性和可预测性
- 分数范围严格限制在 [0, 100]
""")


if __name__ == "__main__":
    asyncio.run(main())
