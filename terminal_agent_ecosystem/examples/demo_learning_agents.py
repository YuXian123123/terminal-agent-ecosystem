"""学习智能体系统演示

展示智能体的学习和反思能力：
1. 数据清洗智能体 - 学习数据模式
2. 数据读取智能体 - 学习文件特征
3. 数据分析智能体 - 学习分析方法
"""

import asyncio
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import numpy as np

# 设置UTF-8编码
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.agents.learning_data_cleaning_agent import LearningDataCleaningAgent
from src.agents.learning_data_reader_agent import LearningDataReaderAgent
from src.agents.learning_data_analysis_agent import LearningDataAnalysisAgent


async def demo_learning_data_cleaning():
    """演示学习数据清洗智能体"""
    print("\n" + "=" * 60)
    print("[Demo] 学习数据清洗智能体演示")
    print("=" * 60)

    agent = LearningDataCleaningAgent("demo_cleaning_agent")
    await agent.initialize()

    # 创建测试数据（包含未见过的数据模式）
    print("\n[测试数据] 创建包含未见模式的客户数据...")
    data = pd.DataFrame({
        'customer_id': ['C001', 'C002', 'C003', 'C004', None],
        'account_balance': [1000.50, 2500.00, np.nan, 500.75, 999999.99],  # 异常高值
        'last_login': ['2024-01-01', '2024-01-02', 'invalid-date', '2024-01-04', None],
        'status': ['active', 'inactive', 'active', 'pending', 'active']
    })

    print("\n原始数据:")
    print(data)

    # 第一次清洗 - 学习阶段
    print("\n[第一次清洗] 智能体正在学习数据模式...")
    cleaned1 = await agent.learn_and_clean(data)
    print(f"清洗后数据形状: {cleaned1.shape}")

    # 记录经验
    exp_count = len(agent.memory.experiences)
    print(f"已记录 {exp_count} 条经验")

    # 第二次清洗 - 应用学习
    print("\n[第二次清洗] 应用学到的知识...")
    cleaned2 = await agent.learn_and_clean(data)

    # 获取学习报告
    print("\n[学习报告]")
    report = await agent.get_learning_report()
    print(f"  - 总经验数: {report['statistics']['total']}")
    print(f"  - 成功率: {report['statistics']['success_rate']:.1%}")
    print(f"  - 建议: {report['recommendations'][0]}")

    return agent


async def demo_learning_data_reader(tmp_dir: Path):
    """演示学习数据读取智能体"""
    print("\n" + "=" * 60)
    print("[Demo] 学习数据读取智能体演示")
    print("=" * 60)

    agent = LearningDataReaderAgent("demo_reader_agent")

    # 创建测试文件
    csv_file = tmp_dir / "customers.csv"
    pd.DataFrame({
        'id': [1, 2, 3],
        'name': ['Alice', 'Bob', 'Charlie'],
        'email': ['alice@example.com', 'bob@example.com', 'charlie@example.com']
    }).to_csv(csv_file, index=False)

    print(f"\n[测试文件] 创建了测试CSV文件")

    # 第一次读取 - 学习阶段
    print("\n[第一次读取] 学习CSV文件特征...")
    df1 = await agent.read_with_learning(str(csv_file))
    print(f"读取成功: {df1.shape[0]} 行, {df1.shape[1]} 列")

    # 检查建议参数
    print("\n[建议参数]")
    suggestions = await agent.suggest_read_params(str(csv_file))
    print(f"  - 策略: {suggestions['suggestion']}")
    print(f"  - 置信度: {suggestions['confidence']:.2f}")

    # 第二次读取相同格式 - 应用学习
    print("\n[第二次读取CSV] 应用学到的参数...")
    df3 = await agent.read_with_learning(str(csv_file))

    # 获取学习报告
    print("\n[学习报告]")
    report = await agent.get_learning_report()
    print(f"  - 总经验数: {report['statistics']['total']}")
    print(f"  - 读取统计: {report['read_stats']}")
    print(f"  - 建议: {report['recommendations'][0]}")

    return agent


async def demo_learning_data_analysis():
    """演示学习数据分析智能体"""
    print("\n" + "=" * 60)
    print("[Demo] 学习数据分析智能体演示")
    print("=" * 60)

    agent = LearningDataAnalysisAgent("demo_analysis_agent")
    await agent.initialize()

    # 创建测试数据
    print("\n[测试数据] 创建销售数据...")
    np.random.seed(42)
    data = pd.DataFrame({
        'product_id': [f'P{i:03d}' for i in range(1, 101)],
        'sales': np.random.normal(1000, 200, 100),
        'quantity': np.random.randint(10, 100, 100),
        'price': np.random.uniform(50, 500, 100),
        'category': np.random.choice(['Electronics', 'Clothing', 'Food', 'Books'], 100)
    })

    print(f"数据形状: {data.shape}")

    # 第一次分析 - 学习阶段
    print("\n[第一次分析] 学习数据分析方法...")
    result1 = await agent.analyze_data_with_learning(data)
    print(f"分析完成: {len(result1['summary'])} 列统计")

    # 相关性分析
    print("\n[相关性分析] 发现变量关系...")
    corr_result = await agent.correlation_analysis_with_learning(data)
    print(f"发现 {len(corr_result.strong_correlations)} 对强相关性")
    for insight in corr_result.insights[:3]:
        print(f"  - {insight}")

    # 分布分析
    print("\n[分布分析] 分析数据分布...")
    dist_result = await agent.distribution_analysis_with_learning(data)
    print(f"分析了 {len(dist_result)} 列")
    for col, result in list(dist_result.items())[:2]:
        print(f"  - {col}: {result.distribution_type}")

    # 获取学习报告
    print("\n[学习报告]")
    report = await agent.get_learning_report()
    print(f"  - 总经验数: {report['statistics']['total']}")
    print(f"  - 成功率: {report['statistics']['success_rate']:.1%}")
    print(f"  - 建议: {report['recommendations'][0]}")

    return agent


async def demo_reflection_mechanism():
    """演示反思机制"""
    print("\n" + "=" * 60)
    print("[Demo] 反思机制演示")
    print("=" * 60)

    agent = LearningDataCleaningAgent("demo_reflection_agent")
    await agent.initialize()

    # 模拟多次处理
    print("\n[多次处理] 创建不同的数据场景...")

    for i in range(5):
        edge_data = pd.DataFrame({
            'col1': [np.nan] * 10,  # 全是缺失值
            'col2': [''] * 10,      # 全是空字符串
        })

        try:
            cleaned = await agent.learn_and_clean(edge_data)
            print(f"  清洗 {i+1}: 成功")
        except Exception as e:
            print(f"  清洗 {i+1}: 失败 - {str(e)[:50]}")

    # 检查反思记录
    print(f"\n[反思状态]")
    print(f"  - 总经验: {len(agent.memory.experiences)}")
    print(f"  - 反思记录: {len(agent.memory.reflections)}")

    # 获取失败模式
    failure_patterns = agent.memory.get_failure_patterns("clean_data")
    print(f"  - 失败模式数: {len(failure_patterns)}")


async def demo_learning_across_sessions():
    """演示跨会话学习能力"""
    print("\n" + "=" * 60)
    print("[Demo] 跨会话学习演示")
    print("=" * 60)

    # 使用临时目录模拟持久化
    with tempfile.TemporaryDirectory() as tmpdir:
        memory_path = Path(tmpdir) / "experiences" / "persistent_agent"
        memory_path.mkdir(parents=True, exist_ok=True)

        # 第一会话
        print("\n[第一会话] 智能体学习处理数据...")
        agent1 = LearningDataCleaningAgent("persistent_agent")
        agent1.memory.memory_path = memory_path

        data = pd.DataFrame({
            'id': [1, 2, 3, 4, 5],
            'value': [10, 20, np.nan, 40, 50]
        })

        await agent1.learn_and_clean(data)
        exp_count_1 = len(agent1.memory.experiences)
        print(f"  第一会话经验数: {exp_count_1}")

        # 模拟新会话（新智能体实例，相同记忆路径）
        print("\n[第二会话] 新智能体实例，加载历史经验...")
        agent2 = LearningDataCleaningAgent("persistent_agent")
        agent2.memory.memory_path = memory_path
        # 重新加载记忆
        agent2.memory._load_memories()

        exp_count_2 = len(agent2.memory.experiences)
        print(f"  第二会话加载的经验数: {exp_count_2}")

        # 新智能体可以利用历史经验
        print("\n[应用历史经验] 新智能体使用过去学到的知识...")
        similar_data = pd.DataFrame({
            'id': [6, 7, 8],
            'value': [60, np.nan, 80]
        })

        # 从过去学习
        input_pattern = agent2._extract_data_pattern(similar_data)
        past_learning = agent2.learn_from_past("clean_data", input_pattern)

        print(f"  学习策略: {past_learning['strategy']}")
        print(f"  置信度: {past_learning['confidence']:.2f}")


async def main():
    """主演示函数"""
    print("\n" + "=" * 60)
    print("[Demo] 学习智能体系统完整演示")
    print("=" * 60)
    print("\n本演示展示智能体的核心能力:")
    print("1. 从每次任务中学习")
    print("2. 记忆成功的处理模式")
    print("3. 反思失败原因并改进")
    print("4. 持续优化处理策略")

    # 创建临时目录
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        # 运行各个演示
        await demo_learning_data_cleaning()
        await demo_learning_data_reader(tmp_path)
        await demo_learning_data_analysis()
        await demo_reflection_mechanism()
        await demo_learning_across_sessions()

    print("\n" + "=" * 60)
    print("[Demo] 演示完成!")
    print("=" * 60)
    print("\n关键特性总结:")
    print("  * 每个智能体都有独立的学习和反思能力")
    print("  * 自动记录成功和失败的经验")
    print("  * 从相似任务中学习最佳策略")
    print("  * 批量反思识别系统性问题")
    print("  * 经验持久化支持跨会话学习")


if __name__ == "__main__":
    asyncio.run(main())
