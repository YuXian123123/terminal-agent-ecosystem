"""质量不合格数据处理详解

展示智能体如何处理质量不合格的数据：
1. 缺失值处理
2. 异常值处理
3. 重复值处理
4. 不同处理模式对比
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


async def demonstrate_missing_value_handling():
    """演示缺失值处理"""
    print("\n" + "=" * 70)
    print("[1] 缺失值处理机制")
    print("=" * 70)

    agent = IntelligentDataCleaningAgent("missing_demo")
    await agent.initialize()

    # 创建包含不同类型缺失值的数据
    data = pd.DataFrame({
        '数值列': [100, 200, np.nan, 400, 500, np.nan, 700, 800, 900, 1000],
        '文本列': ['A', 'B', None, 'A', 'B', None, 'A', 'C', 'B', 'A'],
        '日期列': ['2024-01-01', '2024-01-02', None, '2024-01-04', '2024-01-05',
                   None, '2024-01-07', '2024-01-08', '2024-01-09', '2024-01-10'],
    })

    print("\n原始数据 (含缺失值):")
    print(data)
    print(f"\n缺失值统计: {data.isnull().sum().to_dict()}")

    # 分析每列的模式
    print("\n学习每列的模式:")
    for col in data.columns:
        pattern_info = agent.pattern_learner.learn_from_data(data[col])
        data_type = pattern_info.get('data_type', 'unknown')
        confidence = pattern_info.get('confidence', 0)

        print(f"\n  {col}:")
        print(f"    数据类型: {data_type}")
        print(f"    置信度: {confidence:.2f}")

        if data_type == 'numeric':
            pattern = pattern_info.get('pattern', {})
            print(f"    均值: {pattern.get('mean', 'N/A'):.2f}")
            print(f"    中位数: {pattern.get('median', 'N/A'):.2f}")
            print(f"    标准差: {pattern.get('std', 'N/A'):.2f}")
        elif data_type == 'text':
            pattern = pattern_info.get('pattern', {})
            print(f"    平均长度: {pattern.get('avg_length', 0):.2f}")
            # 众数
            mode_val = data[col].mode()
            if len(mode_val) > 0:
                print(f"    众数: {mode_val.iloc[0]}")

    # 处理缺失值
    print("\n处理策略:")
    print("""
  数值列: 使用中位数填充 (更稳健，不受极端值影响)
  文本列: 使用众数填充 (最常见的值)
  日期列: 使用中位数日期填充
""")

    cleaned_data = await agent.infer_and_fill_missing(data, strategy="smart")

    print("处理后数据:")
    print(cleaned_data)
    print(f"\n缺失值统计: {cleaned_data.isnull().sum().to_dict()}")


async def demonstrate_outlier_handling():
    """演示异常值处理"""
    print("\n\n" + "=" * 70)
    print("[2] 异常值处理机制")
    print("=" * 70)

    agent = IntelligentDataCleaningAgent("outlier_demo")
    await agent.initialize()

    # 创建包含异常值的数据
    np.random.seed(42)
    normal_data = np.random.normal(100, 15, 97)  # 正常数据
    outliers = [500, 600, -200]  # 异常值

    data = pd.DataFrame({
        'sales': list(normal_data) + outliers,
    })

    print(f"\n原始数据统计:")
    print(f"  总数: {len(data)}")
    print(f"  均值: {data['sales'].mean():.2f}")
    print(f"  标准差: {data['sales'].std():.2f}")
    print(f"  最小值: {data['sales'].min():.2f}")
    print(f"  最大值: {data['sales'].max():.2f}")

    # 学习模式并检测异常
    pattern_info = agent.pattern_learner.learn_from_data(data['sales'])
    pattern = pattern_info.get('pattern', {})
    normal_range = pattern.get('normal_range', {})

    print(f"\n学习到的正常范围:")
    print(f"  下界: {normal_range.get('lower', 'N/A'):.2f}")
    print(f"  上界: {normal_range.get('upper', 'N/A'):.2f}")

    # 检测异常值
    anomalies = agent.pattern_learner.detect_anomalies(data['sales'], pattern_info)
    print(f"\n检测到异常值: {len(anomalies)}个")
    print(f"异常值: {data.loc[anomalies, 'sales'].tolist()}")

    # 比较不同处理模式
    print("\n" + "-" * 50)
    print("不同处理模式对比:")
    print("-" * 50)

    modes = ['auto', 'conservative', 'aggressive']

    for mode in modes:
        cleaned = await agent.learn_and_clean(data.copy(), learn_mode=mode)

        print(f"\n模式: {mode}")
        print(f"  原始异常值位置的处理结果:")

        for idx in anomalies:
            original = data.loc[idx, 'sales']
            cleaned_val = cleaned.loc[idx, 'sales']

            if mode == 'conservative':
                # 保守模式：裁剪到边界
                print(f"    索引{idx}: {original:.2f} -> {cleaned_val:.2f} (裁剪到边界)")
            elif mode == 'aggressive':
                # 激进模式：替换为中位数
                median = data['sales'].median()
                print(f"    索引{idx}: {original:.2f} -> {cleaned_val:.2f} (替换为中位数)")
            else:
                print(f"    索引{idx}: {original:.2f} -> {cleaned_val:.2f}")


async def demonstrate_duplicate_handling():
    """演示重复值处理"""
    print("\n\n" + "=" * 70)
    print("[3] 重复值处理机制")
    print("=" * 70)

    agent = IntelligentDataCleaningAgent("duplicate_demo")
    await agent.initialize()

    # 创建包含重复值的数据
    data = pd.DataFrame({
        'id': [1, 2, 3, 1, 2, 4, 5, 3],
        'name': ['A', 'B', 'C', 'A', 'B', 'D', 'E', 'C'],
        'value': [100, 200, 300, 100, 200, 400, 500, 300],
    })

    print("\n原始数据 (含重复):")
    print(data)

    # 检测重复
    duplicates = data.duplicated()
    print(f"\n完全重复的行: {duplicates.sum()}个")
    print(f"重复行索引: {duplicates[duplicates].index.tolist()}")

    # 基于特定列检测重复
    key_duplicates = data.duplicated(subset=['id'])
    print(f"\n基于'id'列的重复: {key_duplicates.sum()}个")

    # 处理重复值
    print("\n处理策略:")
    print("  1. 完全重复: 直接删除")
    print("  2. 部分重复: 根据业务规则决定")

    cleaned = data.drop_duplicates()
    print(f"\n去重后数据 ({len(data)} -> {len(cleaned)} 行):")
    print(cleaned)


async def demonstrate_processing_modes():
    """演示不同处理模式的区别"""
    print("\n\n" + "=" * 70)
    print("[4] 不同处理模式对比")
    print("=" * 70)

    agent = IntelligentDataCleaningAgent("mode_demo")
    await agent.initialize()

    # 创建测试数据
    data = pd.DataFrame({
        'price': [100, 120, 110, np.nan, 130, 10000, 95, np.nan, 115, 5000],
        'category': ['A', 'B', 'A', None, 'B', 'A', 'C', None, 'A', 'B'],
    })

    print("\n原始数据:")
    print(data)

    modes = ['auto', 'conservative', 'aggressive']

    print("\n" + "-" * 50)

    for mode in modes:
        cleaned = await agent.learn_and_clean(data.copy(), learn_mode=mode)

        # 评估清洗后质量
        report = await agent.assess_quality_intelligent(cleaned)

        print(f"\n模式: {mode}")
        print(f"  处理后数据:")
        print(f"    缺失值: {cleaned.isnull().sum().to_dict()}")
        print(f"  质量分数: {report.quality_score:.2f}")

        if mode == 'conservative':
            print("  特点: 异常值裁剪到边界，保留原始趋势")
        elif mode == 'aggressive':
            print("  特点: 异常值替换为中位数，数据更集中")


async def demonstrate_intelligent_vs_rule_based():
    """演示智能处理 vs 规则处理的区别"""
    print("\n\n" + "=" * 70)
    print("[5] 智能处理 vs 规则处理")
    print("=" * 70)

    agent = IntelligentDataCleaningAgent("compare_demo")
    await agent.initialize()

    # 创建偏态分布数据
    np.random.seed(42)
    # 右偏分布（大部分值较小，少数极大值）
    skewed_data = pd.DataFrame({
        'income': list(np.random.exponential(5000, 95)) + [500000, 600000, 800000, 1000000, 1500000],
    })

    print("\n偏态分布数据:")
    print(f"  中位数: {skewed_data['income'].median():.2f}")
    print(f"  均值: {skewed_data['income'].mean():.2f}")
    print(f"  标准差: {skewed_data['income'].std():.2f}")

    # 学习模式
    pattern_info = agent.pattern_learner.learn_from_data(skewed_data['income'])
    pattern = pattern_info.get('pattern', {})
    normal_range = pattern.get('normal_range', {})

    print(f"\n智能学习的正常范围:")
    print(f"  基于IQR: [{normal_range.get('lower', 0):.2f}, {normal_range.get('upper', 0):.2f}]")

    # 传统规则（3σ规则）
    mean = skewed_data['income'].mean()
    std = skewed_data['income'].std()
    rule_lower = mean - 3 * std
    rule_upper = mean + 3 * std

    print(f"\n传统规则（3σ）的范围:")
    print(f"  基于均值标准差: [{rule_lower:.2f}, {rule_upper:.2f}]")

    # 检测异常对比
    intelligent_anomalies = agent.pattern_learner.detect_anomalies(
        skewed_data['income'], pattern_info
    )

    rule_anomalies = skewed_data[
        (skewed_data['income'] < rule_lower) | (skewed_data['income'] > rule_upper)
    ].index.tolist()

    print(f"\n异常检测对比:")
    print(f"  智能方法: {len(intelligent_anomalies)}个异常")
    print(f"  传统规则: {len(rule_anomalies)}个异常")

    print("\n结论:")
    print("  智能方法使用IQR，对偏态分布更鲁棒")
    print("  传统规则对偏态分布容易误判")


async def demonstrate_full_cleaning_workflow():
    """演示完整清洗流程"""
    print("\n\n" + "=" * 70)
    print("[6] 完整清洗流程演示")
    print("=" * 70)

    agent = IntelligentDataCleaningAgent("workflow_demo")
    await agent.initialize()

    # 创建包含所有问题的数据
    data = pd.DataFrame({
        'age': [25, 30, np.nan, 35, 500, 40, np.nan, 45, 50, 300],
        'salary': [50000, 60000, np.nan, 70000, 80000, 1000000, 55000, np.nan, 65000, 75000],
        'name': ['Alice', 'Bob', 'Charlie', 'Alice', 'Eve', 'Frank', 'Bob', 'Grace', 'Heidi', 'Ivan'],
        'city': ['NYC', 'LA', 'SF', 'NYC', 'LA', 'SF', None, 'NYC', None, 'LA'],
    })

    print("\n原始数据 (多种问题):")
    print(data)

    # 评估原始数据质量
    before_report = await agent.assess_quality_intelligent(data)

    print(f"\n清洗前质量评估:")
    print(f"  质量分数: {before_report.quality_score:.2f}")
    print(f"  问题列表:")
    for issue in before_report.issues:
        print(f"    - {issue}")

    # 执行清洗
    cleaned = await agent.learn_and_clean(data)

    # 评估清洗后质量
    after_report = await agent.assess_quality_intelligent(cleaned)

    print(f"\n清洗后数据:")
    print(cleaned)

    print(f"\n清洗后质量评估:")
    print(f"  质量分数: {after_report.quality_score:.2f}")
    print(f"  剩余问题: {len(after_report.issues)}个")

    improvement = after_report.quality_score - before_report.quality_score
    print(f"\n质量提升: +{improvement:.2f}分 ({improvement/before_report.quality_score*100:.1f}%)")

    # 详细说明处理过程
    print("\n处理过程详解:")
    print("""
  1. 缺失值处理:
     - age列: 使用中位数填充
     - salary列: 使用中位数填充
     - city列: 使用众数填充

  2. 异常值处理:
     - age列: 500, 300 裁剪到正常范围或替换为中位数
     - salary列: 1000000 裁剪到正常范围或替换为中位数

  3. 学习模式:
     - 数值列: 学习均值、标准差、正常范围
     - 文本列: 学习众数、长度分布
""")


async def main():
    """主函数"""
    await demonstrate_missing_value_handling()
    await demonstrate_outlier_handling()
    await demonstrate_duplicate_handling()
    await demonstrate_processing_modes()
    await demonstrate_intelligent_vs_rule_based()
    await demonstrate_full_cleaning_workflow()

    print("\n\n" + "=" * 70)
    print("总结")
    print("=" * 70)
    print("""
质量不合格数据处理机制:

1. 缺失值处理
   - 数值列: 中位数填充 (稳健，不受极端值影响)
   - 文本列: 众数填充 (最常见的值)
   - 日期列: 中位数日期填充

2. 异常值处理
   - 保守模式: 裁剪到正常范围边界
   - 激进模式: 替换为中位数
   - 检测方法: IQR法 (对偏态分布更鲁棒)

3. 重复值处理
   - 完全重复: 直接删除
   - 部分重复: 根据关键字判断

4. 智能特点
   - 基于学习模式，而非固定规则
   - 自动适应不同数据分布
   - 支持多种处理模式
""")


if __name__ == "__main__":
    asyncio.run(main())
