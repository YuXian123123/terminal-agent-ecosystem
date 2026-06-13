"""小说专用 NLU Agent 测试

针对小说文本优化 NLU Agent 的理解能力。
"""

import asyncio
import sys
import random
import re

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.core.nlu import NLUAgent


class NovelNLUAgent(NLUAgent):
    """小说专用 NLU Agent

    扩展基础 NLU Agent，添加小说领域特定的理解能力。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # 添加小说特定意图模式
        self._add_novel_intents()

        # 添加小说特定实体模式
        self._add_novel_entities()

    def _add_novel_intents(self):
        """添加小说特定意图"""
        novel_intents = {
            "narrative": [
                r"看着", r"走", r"坐", r"站", r"转身", r"抬头", r"低头",
                r"伸手", r"轻轻", r"缓缓", r"慢慢", r"突然", r"忽然"
            ],
            "dialogue": [
                r"[""「」『』]", r"说道", r"道：", r"问", r"答", r"喊",
                r"声音", r"语气", r"低声", r"轻声"
            ],
            "emotion": [
                r"笑", r"哭", r"泪", r"悲", r"喜", r"怒", r"愁", r"痛苦",
                r"开心", r"难过", r"失望", r"绝望", r"幸福", r"温暖"
            ],
            "thought": [
                r"想", r"觉得", r"认为", r"明白", r"知道", r"理解",
                r"想起", r"忘记", r"记得", r"回忆"
            ],
            "action": [
                r"离开", r"回来", r"进来", r"出去", r"跑", r"跳",
                r"抱", r"握", r"拉", r"推", r"打"
            ],
            "description": [
                r"很", r"非常", r"特别", r"格外", r"十分",
                r"漂亮", r"美丽", r"帅气", r"英俊", r"高大"
            ]
        }

        for intent, patterns in novel_intents.items():
            self.add_intent_pattern(intent, patterns)

    def _add_novel_entities(self):
        """添加小说特定实体"""
        novel_entities = {
            "person": [
                r'[一-龥]{2,4}(说|道|笑|哭|看|问|答|想)',
                r'(他|她|它|你|我|您)(?:们)?(?:的)?[一-龥]{0,2}'
            ],
            "emotion_word": [
                r'(悲|喜|怒|愁|苦|乐|忧|恐|惊)[一-龥]{0,2}',
                r'(开心|难过|高兴|快乐|悲伤|痛苦|绝望|幸福)'
            ],
            "time_novel": [
                r'[今昨明前后]天',
                r'[早晚中午傍晚清晨深夜]',
                r'\d+年[前后]',
                r'[一二三四五六七八九十]+月'
            ],
            "location": [
                r'[上下东西南北].{0,3}[房间院楼城市镇村]',
                r'在[一-龥]{2,6}(?:里|中|上)'
            ]
        }

        for entity_type, patterns in novel_entities.items():
            self.add_entity_pattern(entity_type, patterns)

    async def analyze_sentence(self, text: str) -> dict:
        """
        分析小说句子的多个维度

        Returns:
            包含意图、情感、实体等信息的字典
        """
        result = await self.understand(text)

        # 额外分析
        analysis = {
            "text": text[:50] + "..." if len(text) > 50 else text,
            "intent": result.intent.name,
            "confidence": result.confidence,
            "entities": {e.entity_type: e.value for e in result.entities},
            "has_dialogue": bool(re.search(r'[""「」『』]', text)),
            "has_emotion": bool(re.search(r'[笑哭悲喜怒愁苦乐忧恐惊]', text)),
            "has_action": bool(re.search(r'(走|跑|坐|站|转|抬|低|伸|离|回)', text)),
            "sentence_length": len(text),
        }

        # 情感词提取
        emotion_words = re.findall(r'[悲喜怒愁苦乐忧恐惊]|(?:开心|难过|高兴|快乐|悲伤|痛苦|绝望|幸福|温暖)', text)
        if emotion_words:
            analysis["emotion_words"] = list(set(emotion_words))

        return analysis


async def test_novel_nlu():
    """测试小说专用 NLU"""

    # 创建小说专用 NLU Agent
    agent = NovelNLUAgent("novel_nlu", "小说理解专家")

    output = []
    output.append("=" * 70)
    output.append("小说专用 NLU Agent 测试")
    output.append("=" * 70)

    # 读取小说
    novel_path = "D:/小说/十年荒唐.txt"

    try:
        for encoding in ['utf-8', 'gbk', 'gb2312']:
            try:
                with open(novel_path, 'r', encoding=encoding) as f:
                    content = f.read(50000)
                break
            except UnicodeDecodeError:
                continue
        else:
            output.append("无法解码文件")
            return "\n".join(output)
    except Exception as e:
        output.append(f"读取失败: {e}")
        return "\n".join(output)

    # 分句
    sentences = re.split(r'[。！？\n]', content)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

    output.append(f"\n小说: {novel_path}")
    output.append(f"句子数: {len(sentences)}")

    # 测试支持的意图类型
    output.append(f"\n支持的意图: {agent.get_supported_intents()}")
    output.append(f"支持的实体: {agent.get_supported_entity_types()}")

    # 随机测试
    output.append("\n" + "=" * 70)
    output.append("[1] 随机句子分析")
    output.append("=" * 70)

    test_sentences = random.sample(sentences, min(15, len(sentences)))

    intent_count = {}
    dialogue_count = 0
    emotion_count = 0

    for sentence in test_sentences:
        analysis = await agent.analyze_sentence(sentence)

        intent = analysis["intent"]
        intent_count[intent] = intent_count.get(intent, 0) + 1

        if analysis["has_dialogue"]:
            dialogue_count += 1
        if analysis["has_emotion"]:
            emotion_count += 1

        output.append(f"\n'{analysis['text']}'")
        output.append(f"  意图: {analysis['intent']} ({analysis['confidence']:.2f})")
        if analysis["entities"]:
            output.append(f"  实体: {analysis['entities']}")
        if analysis.get("emotion_words"):
            output.append(f"  情感词: {analysis['emotion_words']}")
        features = []
        if analysis["has_dialogue"]:
            features.append("对话")
        if analysis["has_action"]:
            features.append("动作")
        if features:
            output.append(f"  特征: {', '.join(features)}")

    # 统计
    output.append("\n" + "=" * 70)
    output.append("[2] 统计分析")
    output.append("=" * 70)

    output.append(f"\n意图分布:")
    for intent, count in sorted(intent_count.items(), key=lambda x: -x[1]):
        pct = count / len(test_sentences) * 100
        output.append(f"  {intent}: {count} ({pct:.1f}%)")

    output.append(f"\n特征统计:")
    output.append(f"  对话句: {dialogue_count} ({dialogue_count/len(test_sentences)*100:.1f}%)")
    output.append(f"  情感句: {emotion_count} ({emotion_count/len(test_sentences)*100:.1f}%)")

    # 特定类型句子分析
    output.append("\n" + "=" * 70)
    output.append("[3] 特定类型句子")
    output.append("=" * 70)

    # 对话句
    dialogue_sentences = [s for s in sentences if re.search(r'[""「」]', s)][:3]
    output.append(f"\n对话句示例:")
    for s in dialogue_sentences:
        analysis = await agent.analyze_sentence(s)
        output.append(f"  '{analysis['text']}' → {analysis['intent']}")

    # 情感句
    emotion_sentences = [s for s in sentences if re.search(r'[笑哭悲喜怒愁苦乐]', s)][:3]
    output.append(f"\n情感句示例:")
    for s in emotion_sentences:
        analysis = await agent.analyze_sentence(s)
        output.append(f"  '{analysis['text']}' → {analysis['intent']}")
        if analysis.get("emotion_words"):
            output.append(f"    情感词: {analysis['emotion_words']}")

    # 动作句
    action_sentences = [s for s in sentences if re.search(r'(走|转身|抬头|低头|伸手)', s)][:3]
    output.append(f"\n动作句示例:")
    for s in action_sentences:
        analysis = await agent.analyze_sentence(s)
        output.append(f"  '{analysis['text']}' → {analysis['intent']}")

    output.append("\n" + "=" * 70)
    output.append("[4] 学习能力测试")
    output.append("=" * 70)

    # 添加更多模式
    agent.add_intent_pattern("love", [r"爱", r"喜欢", r"心疼", r"舍不得"])
    agent.add_intent_pattern("hate", [r"恨", r"讨厌", r"厌恶", r"恶心"])

    output.append("\n添加情感意图: love, hate")

    # 测试新意图
    test_love = [s for s in sentences if re.search(r'(爱|喜欢|心疼)', s)][:2]
    test_hate = [s for s in sentences if re.search(r'(恨|讨厌)', s)][:2]

    output.append("\n爱意句:")
    for s in test_love:
        result = await agent.understand(s)
        output.append(f"  '{s[:40]}...' → {result.intent.name}")

    output.append("\n恨意句:")
    for s in test_hate:
        result = await agent.understand(s)
        output.append(f"  '{s[:40]}...' → {result.intent.name}")

    output.append("\n" + "=" * 70)
    output.append("总结")
    output.append("=" * 70)
    output.append("""
小说专用 NLU Agent 能力:

1. 意图识别
   - narrative (叙述)
   - dialogue (对话)
   - emotion (情感)
   - thought (心理)
   - action (动作)
   - description (描写)

2. 实体提取
   - person (人物)
   - emotion_word (情感词)
   - time_novel (时间)
   - location (地点)

3. 特征检测
   - 对话检测
   - 情感检测
   - 动作检测

4. 可扩展性
   - 支持动态添加意图模式
   - 支持动态添加实体模式
   - 可针对不同小说类型调整
""")

    return "\n".join(output)


async def main():
    result = await test_novel_nlu()

    with open("novel_nlu_test_output.txt", 'w', encoding='utf-8') as f:
        f.write(result)


if __name__ == "__main__":
    asyncio.run(main())
    import os
    os.system(f"type novel_nlu_test_output.txt")
