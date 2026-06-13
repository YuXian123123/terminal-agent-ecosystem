"""概率 NLU 引擎测试

对比正则引擎和概率引擎的效果。
"""

import asyncio
import sys
import random
import time
from pathlib import Path

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.core.nlu import NLUAgent


async def test_probabilistic_nlu():
    """测试概率 NLU 引擎"""

    output = []
    output.append("=" * 70)
    output.append("概率自回归 NLU 引擎测试")
    output.append("=" * 70)

    # ==================== 准备训练数据 ====================
    output.append("\n[1] 准备训练数据")

    # 意图训练数据
    intent_training_data = [
        # 分析意图
        ("分析这个数据文件", "analyze"),
        ("统计销售数据", "analyze"),
        ("计算平均值", "analyze"),
        ("分析一下用户行为", "analyze"),
        ("帮我分析这个报告", "analyze"),
        ("统计一下有多少用户", "analyze"),

        # 清洗意图
        ("清洗数据", "clean"),
        ("清理重复记录", "clean"),
        ("处理缺失值", "clean"),
        ("数据清洗一下", "clean"),
        ("去除异常值", "clean"),

        # 读取意图
        ("读取文件", "read"),
        ("加载配置", "read"),
        ("导入数据", "read"),
        ("打开文件", "read"),
        ("读取csv文件", "read"),

        # 报告意图
        ("生成报告", "report"),
        ("创建报表", "report"),
        ("导出报告", "report"),
        ("生成分析报告", "report"),
        ("制作报表", "report"),

        # 查询意图
        ("查询用户信息", "query"),
        ("搜索记录", "query"),
        ("查找数据", "query"),
        ("检索信息", "query"),
        ("查找符合条件的记录", "query"),

        # 对话意图 (小说)
        ("他说道：你好", "dialogue"),
        ("她笑着问", "dialogue"),
        ("「你来了」", "dialogue"),
        ("他低声说道", "dialogue"),
        ("她回答：", "dialogue"),

        # 情感意图 (小说)
        ("她开心地笑了", "emotion"),
        ("他感到很悲伤", "emotion"),
        ("幸福的感觉", "emotion"),
        ("他很痛苦", "emotion"),
        ("她哭了", "emotion"),

        # 动作意图 (小说)
        ("他转身离开", "action"),
        ("她走过来", "action"),
        ("他抬头看", "action"),
        ("她伸手拿起", "action"),
        ("他跑出去", "action"),

        # 叙述意图 (小说)
        ("这是一个阳光明媚的早晨", "narrative"),
        ("故事发生在很久以前", "narrative"),
        ("房间里很安静", "narrative"),
        ("窗外下着雨", "narrative"),
    ]

    # 实体训练数据
    entity_training_data = [
        ("分析 sales.csv 文件", [(3, 12, "file")]),
        ("读取 data.json", [(3, 12, "file")]),
        ("处理 report.xlsx", [(3, 14, "file")]),
        ("2024-01-15 的数据", [(0, 10, "time")]),
        ("今天下午三点", [(0, 6, "time")]),
        ("100 行数据", [(0, 3, "number")]),
        ("价格大于 500", [(4, 7, "number")]),
        ("张三说道", [(0, 2, "person")]),
        ("李四看着她", [(0, 2, "person")]),
        ("在北京", [(1, 3, "location")]),
        ("来到上海", [(2, 4, "location")]),
    ]

    output.append(f"  意图训练数据: {len(intent_training_data)} 条")
    output.append(f"  实体训练数据: {len(entity_training_data)} 条")

    # ==================== 创建并训练概率引擎 ====================
    output.append("\n[2] 训练概率引擎")

    prob_agent = NLUAgent(
        agent_id="prob_nlu",
        name="概率理解专家",
        engine="probabilistic",
    )

    # 训练
    start_time = time.time()
    prob_agent.train_intent(intent_training_data, entity_training_data)
    train_time = time.time() - start_time

    output.append(f"  训练完成，耗时: {train_time:.3f}s")
    output.append(f"  支持的意图: {prob_agent.get_supported_intents()}")
    output.append(f"  支持的实体: {prob_agent.get_supported_entity_types()}")

    # ==================== 测试意图识别 ====================
    output.append("\n" + "=" * 70)
    output.append("[3] 意图识别测试")

    test_texts = [
        # 数据操作
        "分析用户行为数据",
        "清洗一下这个文件",
        "读取配置文件",
        "生成月度报告",
        "查询销售额大于1000的记录",

        # 小说文本
        "他看着她，轻声说道：「你来了」",
        "她感到一阵悲伤涌上心头",
        "他转身，快步走出了房间",
        "阳光透过窗户洒在地板上",

        # 新的表达方式（测试泛化）
        "帮我算一下平均数",
        "把重复的数据去掉",
        "载入那个文件",
        "出一个报表",
        "找一下用户张三的信息",
    ]

    correct_count = 0
    total_confidence = 0

    for text in test_texts:
        result = await prob_agent.understand(text)
        total_confidence += result.confidence

        # 简单验证
        is_correct = result.intent.name != "unknown" and result.confidence > 0.1
        if is_correct:
            correct_count += 1

        output.append(f"\n  '{text[:30]}...'")
        output.append(f"    意图: {result.intent.name} (置信度: {result.confidence:.2%})")

        if result.entities:
            entities_str = ", ".join(f"{e.entity_type}={e.value}" for e in result.entities[:3])
            output.append(f"    实体: {entities_str}")

    output.append(f"\n  统计:")
    output.append(f"    识别成功率: {correct_count}/{len(test_texts)} ({correct_count/len(test_texts)*100:.1f}%)")
    output.append(f"    平均置信度: {total_confidence/len(test_texts):.2%}")

    # ==================== 测试概率分布 ====================
    output.append("\n" + "=" * 70)
    output.append("[4] 概率分布分析")

    analysis_texts = [
        "分析销售数据并生成报告",
        "读取文件并清洗",
        "他说道：「你好」",
    ]

    for text in analysis_texts:
        explanation = prob_agent.get_confidence_explanation(text)

        output.append(f"\n  '{text}'")
        output.append(f"    预测意图: {explanation['predicted_intent']}")
        output.append(f"    置信度: {explanation['confidence']:.2%}")
        output.append(f"    熵: {explanation['entropy']:.3f} bits")

        output.append(f"    概率分布:")
        for intent, prob in sorted(explanation['probabilities'].items(), key=lambda x: -x[1])[:5]:
            bar = "█" * int(prob * 20)
            output.append(f"      {intent}: {prob:.2%} {bar}")

    # ==================== 测试在线学习 ====================
    output.append("\n" + "=" * 70)
    output.append("[5] 在线学习测试")

    # 测试未知文本
    unknown_text = "帮我整理一下这些资料"

    output.append(f"\n  学习前:")
    result_before = await prob_agent.understand(unknown_text)
    output.append(f"    '{unknown_text}'")
    output.append(f"    意图: {result_before.intent.name} ({result_before.confidence:.2%})")

    # 在线学习
    prob_agent.learn_from_feedback(unknown_text, "clean", [])

    output.append(f"\n  学习后:")
    result_after = await prob_agent.understand(unknown_text)
    output.append(f"    '{unknown_text}'")
    output.append(f"    意图: {result_after.intent.name} ({result_after.confidence:.2%})")

    output.append(f"\n  置信度提升: {result_after.confidence - result_before.confidence:.2%}")

    # ==================== 测试小说文本 ====================
    output.append("\n" + "=" * 70)
    output.append("[6] 小说文本测试")

    novel_path = Path("D:/小说/十年荒唐.txt")

    if novel_path.exists():
        try:
            for encoding in ['utf-8', 'gbk', 'gb2312']:
                try:
                    with open(novel_path, 'r', encoding=encoding) as f:
                        content = f.read(20000)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                content = ""

            if content:
                import re
                sentences = re.split(r'[。！？\n]', content)
                sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

                output.append(f"\n  读取小说片段: {len(sentences)} 句")

                # 随机测试
                test_sentences = random.sample(sentences, min(10, len(sentences)))

                intent_stats = {}
                for sentence in test_sentences:
                    result = await prob_agent.understand(sentence)
                    intent = result.intent.name
                    intent_stats[intent] = intent_stats.get(intent, 0) + 1

                output.append(f"\n  意图分布:")
                for intent, count in sorted(intent_stats.items(), key=lambda x: -x[1]):
                    pct = count / len(test_sentences) * 100
                    output.append(f"    {intent}: {count} ({pct:.1f}%)")

        except Exception as e:
            output.append(f"  读取失败: {e}")
    else:
        output.append("  小说文件不存在，跳过")

    # ==================== 对比正则引擎 ====================
    output.append("\n" + "=" * 70)
    output.append("[7] 与正则引擎对比")

    regex_agent = NLUAgent(
        agent_id="regex_nlu",
        name="正则理解专家",
        engine="regex",
    )

    compare_texts = [
        "分析销售数据",
        "清洗数据文件",
        "读取csv文件",
        "他说道：「你好」",
        "她开心地笑了",
    ]

    output.append("\n  对比结果:")
    output.append(f"  {'文本':<20} {'概率引擎':<15} {'正则引擎':<15} {'一致'}")
    output.append("  " + "-" * 60)

    agreements = 0
    for text in compare_texts:
        prob_result = await prob_agent.understand(text)
        regex_result = await regex_agent.understand(text)

        prob_intent = prob_result.intent.name
        regex_intent = regex_result.intent.name
        agree = "✓" if prob_intent == regex_intent else "✗"

        if prob_intent == regex_intent:
            agreements += 1

        output.append(f"  {text[:18]:<20} {prob_intent:<15} {regex_intent:<15} {agree}")

    output.append(f"\n  一致率: {agreements}/{len(compare_texts)} ({agreements/len(compare_texts)*100:.1f}%)")

    # ==================== 总结 ====================
    output.append("\n" + "=" * 70)
    output.append("总结")
    output.append("=" * 70)
    output.append("""
概率自回归 NLU 引擎特点:

1. 数学基础
   - 贝叶斯定理: P(intent|text) ∝ P(intent) × P(text|intent)
   - 自回归分解: P(text) = ∏ P(wᵢ|context)
   - 信息论置信度: 1 - H/H_max

2. 核心算法
   - N-gram 语言模型
   - 插值平滑 (Jelinek-Mercer)
   - Viterbi 序列解码
   - 贝叶斯在线学习

3. 优势
   - 提供概率分布，而非单一答案
   - 置信度有数学解释
   - 支持在线学习，持续改进
   - 泛化能力强

4. 与正则引擎对比
   - 正则: 精确匹配，无概率
   - 概率: 模糊匹配，有置信度
   - 正则: 需手动添加模式
   - 概率: 自动从数据学习
""")

    return "\n".join(output)


async def main():
    """主函数"""
    result = await test_probabilistic_nlu()

    # 保存结果
    output_file = "probabilistic_nlu_test_output.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(result)

    # Windows 下使用 type 命令显示
    import os
    os.system(f"type {output_file}")


if __name__ == "__main__":
    asyncio.run(main())
