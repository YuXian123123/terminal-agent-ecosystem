"""基因化概率 NLU 系统测试

测试基于基因架构的概率 NLU：
1. 统一接口 - 所有学习单元都是 Gene
2. 经验学习 - 每次预测后从反馈学习
3. 越用越准 - 准确率随使用提升
"""

import asyncio
import sys
import random
from pathlib import Path

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.core.nlu.probabilistic.gene_nlu import GeneNLUSystem


async def test_gene_nlu():
    """测试基因化 NLU"""

    output = []
    output.append("=" * 70)
    output.append("基因化概率 NLU 系统测试")
    output.append("=" * 70)

    # 创建系统
    system = GeneNLUSystem()

    # ==================== 初始训练 ====================
    output.append("\n[1] 初始训练数据")

    training_data = [
        # (text, intent, entities)
        ("分析销售数据", "analyze", []),
        ("分析用户行为", "analyze", []),
        ("统计一下数据", "analyze", []),

        ("清洗数据", "clean", []),
        ("清理重复记录", "clean", []),
        ("去除异常值", "clean", []),

        ("读取文件", "read", []),
        ("加载配置", "read", []),
        ("导入数据", "read", []),

        ("生成报告", "report", []),
        ("创建报表", "report", []),
        ("导出分析报告", "report", []),

        ("查询用户", "query", []),
        ("搜索记录", "query", []),
        ("查找数据", "query", []),

        ("分析 sales.csv", "analyze", [{"type": "file", "value": "sales.csv", "start": 2, "end": 3}]),
        ("读取 data.json", "read", [{"type": "file", "value": "data.json", "start": 2, "end": 3}]),
    ]

    output.append(f"  训练样本数: {len(training_data)}")

    # 训练
    system.learn(training_data)
    output.append("  训练完成")

    # ==================== 初始测试 ====================
    output.append("\n" + "=" * 70)
    output.append("[2] 初始预测测试")

    test_texts = [
        "分析销售数据",
        "清洗一下数据",
        "读取那个文件",
        "生成月度报告",
        "查询用户信息",
        "统计一下有多少用户",
    ]

    correct_before = 0
    for text in test_texts:
        result = system.understand(text)
        output.append(f"\n  '{text}'")
        output.append(f"    意图: {result['intent']} (置信度: {result['confidence']:.2%})")

        # 简单判断是否正确（根据关键词）
        expected = {
            "分析": "analyze", "清洗": "clean", "读取": "read",
            "生成": "report", "查询": "query", "统计": "analyze"
        }
        for key, exp_intent in expected.items():
            if key in text:
                if result['intent'] == exp_intent:
                    correct_before += 1
                break

    accuracy_before = correct_before / len(test_texts)
    output.append(f"\n  初始准确率: {accuracy_before:.1%}")

    # ==================== 经验学习 ====================
    output.append("\n" + "=" * 70)
    output.append("[3] 经验学习（模拟用户反馈）")

    # 模拟用户反馈
    feedback_data = [
        ("帮我分析一下数据", "analyze"),
        ("把数据清洗一下", "clean"),
        ("加载那个配置文件", "read"),
        ("出一份报告", "report"),
        ("找一下用户张三", "query"),
        ("统计销售额", "analyze"),
        ("整理数据", "clean"),
        ("读取csv文件", "read"),
        ("制作报表", "report"),
        ("检索信息", "query"),
    ]

    output.append(f"  反馈样本数: {len(feedback_data)}")

    for text, correct_intent in feedback_data:
        # 先预测
        result = system.understand(text)

        # 再反馈
        system.feedback(text, correct_intent)

    stats = system.get_stats()
    output.append(f"\n  统计信息:")
    output.append(f"    总预测次数: {stats['total_predictions']}")
    output.append(f"    正确预测次数: {stats['correct_predictions']}")
    output.append(f"    当前准确率: {stats['accuracy']:.1%}")

    # ==================== 学习后测试 ====================
    output.append("\n" + "=" * 70)
    output.append("[4] 学习后预测测试")

    correct_after = 0
    for text in test_texts:
        result = system.understand(text)
        output.append(f"\n  '{text}'")
        output.append(f"    意图: {result['intent']} (置信度: {result['confidence']:.2%})")

        expected = {
            "分析": "analyze", "清洗": "clean", "读取": "read",
            "生成": "report", "查询": "query", "统计": "analyze"
        }
        for key, exp_intent in expected.items():
            if key in text:
                if result['intent'] == exp_intent:
                    correct_after += 1
                break

    accuracy_after = correct_after / len(test_texts)
    output.append(f"\n  学习后准确率: {accuracy_after:.1%}")

    # ==================== 对比 ====================
    output.append("\n" + "=" * 70)
    output.append("[5] 学习效果对比")

    output.append(f"\n  准确率变化:")
    output.append(f"    学习前: {accuracy_before:.1%}")
    output.append(f"    学习后: {accuracy_after:.1%}")
    output.append(f"    提升: {(accuracy_after - accuracy_before) * 100:.1f}%")

    stats = system.get_stats()
    output.append(f"\n  最终统计:")
    output.append(f"    意图数量: {stats['intent_count']}")
    output.append(f"    词汇表大小: {stats['vocabulary_size']}")
    output.append(f"    经验记录数: {stats['experience_count']}")

    # ==================== 泛化能力测试 ====================
    output.append("\n" + "=" * 70)
    output.append("[6] 泛化能力测试（未见过的表达）")

    unseen_texts = [
        ("算一下平均数", "analyze"),
        ("把重复的去掉", "clean"),
        ("载入文件", "read"),
        ("出个报表", "report"),
        ("找用户信息", "query"),
    ]

    correct_unseen = 0
    for text, expected_intent in unseen_texts:
        result = system.understand(text)
        output.append(f"\n  '{text}'")
        output.append(f"    预测: {result['intent']} (期望: {expected_intent})")

        if result['intent'] == expected_intent:
            correct_unseen += 1
            output.append(f"    ✓ 正确")
        else:
            output.append(f"    ✗ 错误")

    output.append(f"\n  泛化准确率: {correct_unseen}/{len(unseen_texts)} ({correct_unseen/len(unseen_texts):.1%}%)")

    # ==================== 总结 ====================
    output.append("\n" + "=" * 70)
    output.append("总结")
    output.append("=" * 70)
    output.append("""
基因化概率 NLU 系统特点:

1. 统一基因接口
   - 所有学习单元实现 Gene.exec(context) → result
   - 支持多种模式: forward/learn/update

2. 概率算法核心
   - PMI 分词: 基于字间互信息发现词边界
   - 自回归分类: P(intent|text) = P(intent) × ∏ P(token|intent)
   - Viterbi 实体: 概率序列标注

3. 经验学习系统
   - 记录每次预测和反馈
   - 在线更新概率参数
   - 定期批量重训练

4. 持续改进
   - 准确率随使用提升
   - 支持泛化到新表达
   - 学习率可调节

参考: python_gu_v1.0.5 基因编码系统架构
""")

    return "\n".join(output)


async def main():
    result = await test_gene_nlu()

    output_file = "gene_nlu_test_output.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(result)

    import os
    os.system(f"type {output_file}")


if __name__ == "__main__":
    asyncio.run(main())
