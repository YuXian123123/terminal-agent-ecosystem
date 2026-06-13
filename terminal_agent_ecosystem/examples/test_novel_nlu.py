"""小说文本 NLU 测试

使用小说文本测试 NLU Agent 的自然语言理解能力。
"""

import asyncio
import sys
import random

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.core.nlu import NLUAgent, IntentClassifier, EntityExtractor


async def test_novel_understanding():
    """测试小说文本理解"""

    # 读取小说片段
    novel_path = "D:/小说/十年荒唐.txt"

    output = []
    output.append("=" * 70)
    output.append("小说文本 NLU 理解测试")
    output.append("=" * 70)

    try:
        # 尝试多种编码
        for encoding in ['utf-8', 'gbk', 'gb2312', 'big5']:
            try:
                with open(novel_path, 'r', encoding=encoding) as f:
                    content = f.read(50000)  # 读取前 50000 字符
                break
            except UnicodeDecodeError:
                continue
        else:
            output.append(f"无法解码文件")
            return "\n".join(output)
    except Exception as e:
        output.append(f"读取小说失败: {e}")
        return "\n".join(output)

    # 按句子分割
    import re
    sentences = re.split(r'[。！？\n]', content)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

    output.append(f"\n读取小说: {novel_path}")
    output.append(f"总句子数: {len(sentences)}")

    # 创建 NLU Agent
    agent = NLUAgent()

    # 随机选取句子测试
    test_sentences = random.sample(sentences, min(20, len(sentences)))

    output.append("\n" + "=" * 70)
    output.append("[1] 意图分析")
    output.append("=" * 70)

    intent_stats = {}
    for sentence in test_sentences:
        result = await agent.understand(sentence)
        intent_name = result.intent.name
        intent_stats[intent_name] = intent_stats.get(intent_name, 0) + 1

        if len(sentence) > 30:
            sentence = sentence[:30] + "..."
        output.append(f"\n'{sentence}'")
        output.append(f"  → 意图: {result.intent.name} (置信度: {result.confidence:.2f})")
        if result.entities:
            output.append(f"  → 实体: {[f'{e.entity_type}={e.value}' for e in result.entities[:3]]}")

    output.append("\n" + "=" * 70)
    output.append("[2] 意图分布统计")
    output.append("=" * 70)

    for intent, count in sorted(intent_stats.items(), key=lambda x: -x[1]):
        percentage = count / len(test_sentences) * 100
        output.append(f"  {intent}: {count} ({percentage:.1f}%)")

    # 测试特定类型的句子
    output.append("\n" + "=" * 70)
    output.append("[3] 特定模式测试")
    output.append("=" * 70)

    # 查找包含特定词汇的句子
    patterns = {
        "对话": r'[""「」『』]',
        "动作": r'(看着|走到|转身|说道|笑了笑)',
        "时间": r'(今天|明天|昨天|早晨|傍晚|夜晚|\d+年|\d+月)',
        "数字": r'\d+',
    }

    for pattern_name, pattern in patterns.items():
        matching = [s for s in sentences if re.search(pattern, s)][:5]
        if matching:
            output.append(f"\n{pattern_name}相关句子:")
            for s in matching[:3]:
                result = await agent.understand(s)
                if len(s) > 40:
                    s = s[:40] + "..."
                output.append(f"  '{s}'")
                output.append(f"    → 意图: {result.intent.name}")

    output.append("\n" + "=" * 70)
    output.append("[4] 学习与适应测试")
    output.append("=" * 70)

    # 添加小说特定的意图模式
    agent.add_intent_pattern("narrative", [r"说道", r"看着", r"转身", r"走", r"坐"])
    agent.add_intent_pattern("emotion", [r"笑", r"哭", r"怒", r"喜", r"悲", r"愁"])
    agent.add_intent_pattern("dialogue", [r"「", r"」", r""", r"""])

    output.append("\n添加小说特定意图:")
    output.append("  - narrative (叙述)")
    output.append("  - emotion (情感)")
    output.append("  - dialogue (对话)")

    # 重新测试
    output.append("\n重新分析部分句子:")
    for sentence in test_sentences[:5]:
        result = await agent.understand(sentence)
        if len(sentence) > 30:
            sentence = sentence[:30] + "..."
        output.append(f"  '{sentence}' → {result.intent.name}")

    output.append("\n" + "=" * 70)
    output.append("[5] 实体提取测试")
    output.append("=" * 70)

    # 添加小说特定实体模式
    agent.add_entity_pattern("person", [r'[一-龥]{2,4}(说|道|笑|看)'])
    agent.add_entity_pattern("place", [r'[上下左右东西南北].{0,3}[房间院楼]'])

    output.append("\n添加小说特定实体类型:")
    output.append("  - person (人物)")
    output.append("  - place (地点)")

    # 测试实体提取
    for sentence in test_sentences[:5]:
        result = await agent.understand(sentence)
        if result.entities:
            if len(sentence) > 30:
                sentence = sentence[:30] + "..."
            output.append(f"\n'{sentence}'")
            for e in result.entities:
                output.append(f"  → {e.entity_type}: {e.value}")

    output.append("\n" + "=" * 70)
    output.append("总结")
    output.append("=" * 70)
    output.append("""
NLU Agent 小说理解能力:

1. 基础意图识别
   - 能识别叙述、对话等基本类型
   - 置信度评估

2. 可扩展性
   - 支持添加小说特定的意图模式
   - 支持添加小说特定的实体类型

3. 实体提取
   - 文件、日期、数值等基础实体
   - 可扩展人物、地点等小说实体

4. 改进建议
   - 需要更多小说领域的训练数据
   - 可以添加情感分析能力
   - 可以添加角色关系提取
""")

    return "\n".join(output)


async def main():
    result = await test_novel_understanding()

    # 写入文件
    with open("novel_nlu_test_output.txt", 'w', encoding='utf-8') as f:
        f.write(result)


if __name__ == "__main__":
    asyncio.run(main())
    # 显示输出
    import os
    os.system(f"type novel_nlu_test_output.txt")
