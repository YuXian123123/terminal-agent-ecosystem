"""知识黑洞引擎 NLU 系统测试

测试基于知识黑洞物理引擎的概率 NLU：
1. 三定律驱动知识组织
2. 分层黑洞架构
3. 物理动力学学习
"""

import asyncio
import sys
import os
from pathlib import Path

# Windows encoding fix - do this before any imports
if sys.platform == 'win32':
    import io
    # Only wrap if not already wrapped
    if not isinstance(sys.stdout, io.TextIOWrapper) or sys.stdout.encoding != 'utf-8':
        try:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        except (ValueError, AttributeError):
            pass  # Already wrapped or buffer not available

# Add project root to path
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.core.nlu.probabilistic.knowledge_blackhole_nlu import (
    KnowledgeBlackHoleNLUSystem,
    KnowledgeBlackHoleGene,
    LayeredBlackHoleNLU,
)


async def test_knowledge_blackhole_nlu():
    """测试知识黑洞 NLU"""

    output = []
    output.append("=" * 70)
    output.append("知识黑洞引擎 NLU 系统测试")
    output.append("=" * 70)

    # ==================== 初始训练 ====================
    output.append("\n[1] 初始训练数据")

    training_data = [
        # 分析意图
        ("分析这个数据文件", "analyze", []),
        ("统计销售数据", "analyze", []),
        ("计算平均值", "analyze", []),
        ("分析一下用户行为", "analyze", []),
        ("帮我分析这个报告", "analyze", []),

        # 清洗意图
        ("清洗数据", "clean", []),
        ("清理重复记录", "clean", []),
        ("处理缺失值", "clean", []),
        ("数据清洗一下", "clean", []),
        ("去除异常值", "clean", []),

        # 读取意图
        ("读取文件", "read", []),
        ("加载配置", "read", []),
        ("导入数据", "read", []),
        ("打开文件", "read", []),
        ("读取csv文件", "read", []),

        # 报告意图
        ("生成报告", "report", []),
        ("创建报表", "report", []),
        ("导出报告", "report", []),
        ("生成分析报告", "report", []),
        ("制作报表", "report", []),

        # 查询意图
        ("查询用户信息", "query", []),
        ("搜索记录", "query", []),
        ("查找数据", "query", []),
        ("检索信息", "query", []),
        ("查找符合条件的记录", "query", []),
    ]

    output.append(f"  训练样本数: {len(training_data)}")

    # ==================== 测试分层黑洞系统 ====================
    output.append("\n" + "=" * 70)
    output.append("[2] 分层知识黑洞系统")

    system = KnowledgeBlackHoleNLUSystem(use_layered=True)

    # 训练
    output.append("\n  训练中...")
    system.learn(training_data)

    # ==================== 初始测试 ====================
    output.append("\n" + "=" * 70)
    output.append("[3] 初始预测测试")

    test_texts = [
        "分析用户行为数据",
        "清洗一下这个文件",
        "读取配置文件",
        "生成月度报告",
        "查询销售额大于1000的记录",
        "帮我算一下平均数",  # 泛化测试
        "把重复的数据去掉",  # 泛化测试
    ]

    correct_before = 0
    expected = {
        "分析": "analyze", "清洗": "clean", "读取": "read",
        "生成": "report", "查询": "query", "算": "analyze", "去掉": "clean"
    }

    for text in test_texts:
        result = system.understand(text)
        output.append(f"\n  '{text}'")
        output.append(f"    意图: {result['intent']} (置信度: {result['confidence']:.2%})")
        output.append(f"    归一化置信度: {result['normalized_confidence']:.2%}")
        output.append(f"    熵: {result['entropy']:.3f} bits")

        # 概率分布
        output.append(f"    概率分布:")
        for intent, prob in list(result['probabilities'].items())[:3]:
            bar = "█" * int(prob * 20)
            output.append(f"      {intent}: {prob:.2%} {bar}")

        # 简单判断是否正确
        for key, exp_intent in expected.items():
            if key in text:
                if result['intent'] == exp_intent:
                    correct_before += 1
                break

    accuracy_before = correct_before / len(test_texts)
    output.append(f"\n  初始准确率: {accuracy_before:.1%}")

    # ==================== 经验学习 ====================
    output.append("\n" + "=" * 70)
    output.append("[4] 经验学习（模拟用户反馈）")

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
        system.feedback(text, correct_intent)

    stats = system.get_stats()
    output.append(f"\n  统计信息:")
    output.append(f"    知识点数: {stats['n_knowledge_points']}")
    output.append(f"    意图数: {stats['n_intents']}")
    output.append(f"    经验记录数: {stats['experience_count']}")

    # ==================== 学习后测试 ====================
    output.append("\n" + "=" * 70)
    output.append("[5] 学习后预测测试")

    correct_after = 0
    for text in test_texts:
        result = system.understand(text)
        output.append(f"\n  '{text}'")
        output.append(f"    意图: {result['intent']} (置信度: {result['confidence']:.2%})")

        for key, exp_intent in expected.items():
            if key in text:
                if result['intent'] == exp_intent:
                    correct_after += 1
                break

    accuracy_after = correct_after / len(test_texts)
    output.append(f"\n  学习后准确率: {accuracy_after:.1%}")

    # ==================== 对比 ====================
    output.append("\n" + "=" * 70)
    output.append("[6] 学习效果对比")

    output.append(f"\n  准确率变化:")
    output.append(f"    学习前: {accuracy_before:.1%}")
    output.append(f"    学习后: {accuracy_after:.1%}")
    output.append(f"    提升: {(accuracy_after - accuracy_before) * 100:.1f}%")

    # ==================== 泛化能力测试 ====================
    output.append("\n" + "=" * 70)
    output.append("[7] 泛化能力测试（未见过的表达）")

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

    # ==================== 对比简单黑洞基因 ====================
    output.append("\n" + "=" * 70)
    output.append("[8] 对比简单黑洞基因 vs 分层黑洞")

    # 简单黑洞
    simple_system = KnowledgeBlackHoleNLUSystem(use_layered=False)
    simple_system.learn(training_data)

    compare_texts = [
        "分析销售数据",
        "清洗数据文件",
        "读取csv文件",
    ]

    output.append("\n  对比结果:")
    output.append(f"  {'文本':<20} {'分层黑洞':<15} {'简单黑洞':<15}")
    output.append("  " + "-" * 50)

    for text in compare_texts:
        layered_result = system.understand(text)
        simple_result = simple_system.understand(text)

        layered_intent = layered_result['intent']
        simple_intent = simple_result['intent']

        output.append(f"  {text[:18]:<20} {layered_intent:<15} {simple_intent:<15}")

    # ==================== 总结 ====================
    output.append("\n" + "=" * 70)
    output.append("总结")
    output.append("=" * 70)
    output.append("""
知识黑洞引擎 NLU 系统特点:

1. 三定律驱动
   - 知识引力定律: F = G × m₁ × m₂ × semantic_similarity / r²
   - 自旋结构定律: L = r × p = 常数 (防止塌缩)
   - 熵梯度定律: dr/dt = -η × ∇S (知识点向有序方向移动)

2. 分层黑洞架构
   - r层 (实例层): 无限存储，处理具体实例
   - θ层 (概念层): 闭环结构，循环归纳
   - φ层 (元认知层): 非交换旋转，视角变换

3. 物理动力学学习
   - 无需反向传播
   - KDTree 优化 O(n log n)
   - 多时间尺度演化

4. 优势
   - 物理可解释性
   - 天然正则化
   - 层次化结构涌现
   - 支持在线学习

参考:
- 知识黑洞引擎数学推导与实现
- python_gu_v1.0.5 基因编码系统架构
""")

    return "\n".join(output)


async def main():
    result = await test_knowledge_blackhole_nlu()

    output_file = "knowledge_blackhole_nlu_test_output.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(result)

    import os
    os.system(f"type {output_file}")


if __name__ == "__main__":
    asyncio.run(main())
