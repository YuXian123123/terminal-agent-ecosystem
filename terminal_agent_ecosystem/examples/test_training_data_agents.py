"""训练数据联合 Agent 测试

使用 D:\训练数据 目录中的数据测试知识黑洞 NLU 系统与其他 Agent 的联合工作。

测试内容：
1. 使用对话训练数据训练 NLU 系统
2. 测试意图识别和推理链
3. 联合其他 Agent 进行完整测试
"""

import asyncio
import sys
import os
import json
import random
from pathlib import Path
from typing import List, Tuple, Dict, Any

# Windows encoding fix
if sys.platform == 'win32':
    import io
    if not isinstance(sys.stdout, io.TextIOWrapper) or sys.stdout.encoding != 'utf-8':
        try:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        except (ValueError, AttributeError):
            pass

# Add project root to path
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import numpy as np

from src.core.nlu.probabilistic.knowledge_blackhole_nlu import KnowledgeBlackHoleNLUSystem
from src.core.nlu.probabilistic.word_vector_db import WordVectorDatabase
from src.core.nlu.probabilistic.reasoning_chain import ReasoningEngine, ChainOfThoughtReasoner


class DialogueLoader:
    """对话数据加载器"""

    def __init__(self, data_path: str):
        self.data_path = Path(data_path)

    def load_dialogue_file(self, filepath: str) -> List[Dict[str, str]]:
        """加载单个对话文件"""
        dialogues = []
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()

            # 解析对话格式
            lines = content.strip().split('\n')
            for i in range(0, len(lines) - 1, 2):
                if i + 1 < len(lines):
                    user_line = lines[i].strip()
                    assistant_line = lines[i + 1].strip()

                    if user_line.startswith('用户：') and assistant_line.startswith('助手：'):
                        user_text = user_line[3:].strip()
                        assistant_text = assistant_line[3:].strip()

                        if user_text and assistant_text:
                            dialogues.append({
                                'user': user_text,
                                'assistant': assistant_text
                            })
        except Exception as e:
            print(f"  警告: 加载文件失败 {filepath}: {e}")

        return dialogues

    def load_all_dialogues(self, max_files: int = 10) -> List[Dict[str, str]]:
        """加载所有对话文件"""
        all_dialogues = []

        # 加载 dialogue_train 目录
        dialogue_train_path = self.data_path / "dialogue_train"
        if dialogue_train_path.exists():
            # 加载批量对话
            batch_dirs = sorted(dialogue_train_path.glob("dialogue_batch_*"))
            for batch_dir in batch_dirs[:max_files]:
                for filepath in batch_dir.glob("*.txt"):
                    dialogues = self.load_dialogue_file(str(filepath))
                    all_dialogues.extend(dialogues)
                    if len(all_dialogues) >= 1000:  # 限制数量
                        break
                if len(all_dialogues) >= 1000:
                    break

            # 加载单独的对话文件
            for filepath in dialogue_train_path.glob("*.txt"):
                dialogues = self.load_dialogue_file(str(filepath))
                all_dialogues.extend(dialogues)
                if len(all_dialogues) >= 1000:
                    break

        return all_dialogues[:1000]

    def classify_intent(self, user_text: str) -> str:
        """根据用户文本分类意图"""
        # 简单的关键词匹配意图分类
        intent_keywords = {
            "concept_query": ["什么是", "是什么", "解释", "定义", "概念"],
            "how_to": ["怎么", "如何", "怎样", "方法", "实现"],
            "code_request": ["写代码", "编程", "实现", "代码"],
            "creative": ["推演", "组合", "创意", "生成"],
            "greeting": ["你好", "早上好", "晚上好", "怎么样"],
            "tech_discuss": ["像素", "分辨率", "顶点", "面片", "碰撞", "渲染"],
            "game_design": ["游戏", "战斗", "系统", "经济", "设计"],
            "data_process": ["清洗", "处理", "分析", "数据"],
        }

        for intent, keywords in intent_keywords.items():
            for keyword in keywords:
                if keyword in user_text:
                    return intent

        return "general"


class IntentRecognitionAgent:
    """意图识别 Agent"""

    def __init__(self, nlu_system: KnowledgeBlackHoleNLUSystem):
        self.nlu_system = nlu_system

    def recognize(self, text: str) -> Dict[str, Any]:
        """识别意图"""
        result = self.nlu_system.understand(text, use_reasoning=True)
        return {
            "text": text,
            "intent": result.get("intent", "unknown"),
            "confidence": result.get("confidence", 0.0),
            "reasoning_chain": result.get("reasoning_chain", {}),
            "semantic_similarity": result.get("semantic_similarity", {}),
        }


class ResponseGeneratorAgent:
    """响应生成 Agent"""

    def __init__(self, nlu_system: KnowledgeBlackHoleNLUSystem):
        self.nlu_system = nlu_system
        self.response_templates = {
            "concept_query": "关于{topic}，让我为您解释：{content}",
            "how_to": "实现{topic}的步骤如下：{content}",
            "code_request": "以下是{topic}的代码实现：\n{content}",
            "creative": "针对{topic}的创意方案：{content}",
            "greeting": "{content}",
            "tech_discuss": "在技术层面，{content}",
            "game_design": "关于游戏设计，{content}",
            "data_process": "数据处理方面，{content}",
            "general": "{content}",
        }

    def generate(self, intent: str, topic: str, content: str) -> str:
        """生成响应"""
        template = self.response_templates.get(intent, "{content}")
        return template.format(topic=topic, content=content)


class MultiAgentOrchestrator:
    """多 Agent 协调器"""

    def __init__(self, nlu_system: KnowledgeBlackHoleNLUSystem):
        self.nlu_system = nlu_system
        self.intent_agent = IntentRecognitionAgent(nlu_system)
        self.response_agent = ResponseGeneratorAgent(nlu_system)

        # 对话历史
        self.conversation_history: List[Dict[str, str]] = []

    def process(self, user_input: str) -> Dict[str, Any]:
        """处理用户输入"""
        # 1. 意图识别
        intent_result = self.intent_agent.recognize(user_input)

        # 2. 推理链分析
        reasoning = self.nlu_system.reason(user_input)

        # 3. 思维链生成
        thoughts = self.nlu_system.think(user_input)

        # 4. 生成响应
        response = self._generate_response(intent_result, reasoning)

        # 5. 记录历史
        self.conversation_history.append({
            "user": user_input,
            "intent": intent_result["intent"],
            "confidence": intent_result["confidence"],
        })

        return {
            "user_input": user_input,
            "intent": intent_result["intent"],
            "confidence": intent_result["confidence"],
            "reasoning_steps": len(reasoning.steps),
            "thoughts": thoughts,
            "response": response,
            "history_length": len(self.conversation_history),
        }

    def _generate_response(self, intent_result: Dict, reasoning) -> str:
        """生成响应"""
        intent = intent_result["intent"]
        confidence = intent_result["confidence"]

        # 基于置信度和意图生成响应
        if confidence >= 0.8:
            confidence_text = "高置信度"
        elif confidence >= 0.5:
            confidence_text = "中等置信度"
        else:
            confidence_text = "低置信度"

        # 根据推理链生成响应
        if reasoning.steps:
            last_step = reasoning.steps[-1]
            action = last_step.action
            return f"[{confidence_text}] 意图: {intent}。推理动作: {action}。{reasoning.final_result.get('conclusion', '')}"
        else:
            return f"[{confidence_text}] 意图: {intent}。需要更多信息来处理您的请求。"

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        nlu_stats = self.nlu_system.get_stats()

        # 计算意图分布
        intent_dist = {}
        for entry in self.conversation_history:
            intent = entry["intent"]
            intent_dist[intent] = intent_dist.get(intent, 0) + 1

        # 计算平均置信度
        avg_confidence = 0.0
        if self.conversation_history:
            avg_confidence = sum(e["confidence"] for e in self.conversation_history) / len(self.conversation_history)

        return {
            **nlu_stats,
            "conversation_count": len(self.conversation_history),
            "intent_distribution": intent_dist,
            "average_confidence": avg_confidence,
        }


async def load_and_train():
    """加载数据并训练系统"""
    output = []
    output.append("=" * 70)
    output.append("训练数据联合 Agent 测试")
    output.append("=" * 70)

    # 1. 加载数据
    output.append("\n[1] 加载训练数据")
    loader = DialogueLoader("D:/训练数据")
    dialogues = loader.load_all_dialogues(max_files=5)
    output.append(f"  加载对话数: {len(dialogues)}")

    # 2. 转换为训练数据格式
    training_data = []
    for d in dialogues:
        intent = loader.classify_intent(d['user'])
        training_data.append((d['user'], intent, []))

    # 去重
    seen = set()
    unique_training = []
    for item in training_data:
        if item[0] not in seen:
            seen.add(item[0])
            unique_training.append(item)

    output.append(f"  唯一训练样本: {len(unique_training)}")

    # 意图分布
    intent_dist = {}
    for _, intent, _ in unique_training:
        intent_dist[intent] = intent_dist.get(intent, 0) + 1
    output.append(f"  意图分布: {intent_dist}")

    # 3. 创建并训练系统
    output.append("\n[2] 训练知识黑洞 NLU 系统")
    system = KnowledgeBlackHoleNLUSystem(
        use_layered=True,
        use_word_vectors=True,
        use_reasoning_chain=True,
        vector_dim=50,
    )

    output.append("  训练中（这可能需要一些时间）...")
    system.learn(unique_training[:200])  # 使用前200个样本训练

    stats = system.get_stats()
    output.append(f"  训练完成!")
    output.append(f"    知识点数: {stats['n_knowledge_points']}")
    output.append(f"    词汇表大小: {stats.get('vocabulary_size', 0)}")

    return output, system, dialogues


async def test_with_agents(system: KnowledgeBlackHoleNLUSystem, dialogues: List[Dict]):
    """使用多 Agent 测试"""
    output = []

    output.append("\n" + "=" * 70)
    output.append("[3] 多 Agent 联合测试")

    # 创建协调器
    orchestrator = MultiAgentOrchestrator(system)

    # 测试用例
    test_cases = [
        "什么是像素，什么是分辨率？",
        "怎么写一个简单的爬虫？",
        "碰撞检测是怎么实现的？",
        "顶点、面片、纹理分别是什么？",
        "怎么提高专注力？",
        "你好，今天过得怎么样？",
        "推演 + 城堡",
        "设计一个战斗系统",
    ]

    output.append("\n  测试对话处理:")
    output.append("  " + "-" * 60)

    for test_input in test_cases:
        result = orchestrator.process(test_input)

        output.append(f"\n  用户: '{test_input[:40]}...'")
        output.append(f"    意图: {result['intent']} (置信度: {result['confidence']:.2%})")
        output.append(f"    推理步骤: {result['reasoning_steps']}")

        # 显示前两个思维步骤
        if result['thoughts']:
            for i, thought in enumerate(result['thoughts'][:2]):
                output.append(f"    思维{i+1}: {thought[:50]}...")

    # 显示统计信息
    output.append("\n" + "=" * 70)
    output.append("[4] 测试统计")

    stats = orchestrator.get_stats()
    output.append(f"\n  对话处理数: {stats['conversation_count']}")
    output.append(f"  平均置信度: {stats['average_confidence']:.2%}")
    output.append(f"\n  意图分布:")
    for intent, count in sorted(stats['intent_distribution'].items(), key=lambda x: -x[1]):
        pct = count / stats['conversation_count'] * 100
        bar = "█" * int(pct / 5)
        output.append(f"    {intent}: {count} ({pct:.1f}%) {bar}")

    return output, orchestrator


async def test_reasoning_capabilities(system: KnowledgeBlackHoleNLUSystem):
    """测试推理能力"""
    output = []

    output.append("\n" + "=" * 70)
    output.append("[5] 推理能力深度测试")

    test_queries = [
        ("什么是像素？", "概念查询"),
        ("如何实现碰撞检测？", "方法查询"),
        ("设计一个游戏经济系统", "设计请求"),
        ("分析和清洗数据的区别", "比较推理"),
    ]

    for query, query_type in test_queries:
        output.append(f"\n  查询类型: {query_type}")
        output.append(f"  查询: '{query}'")

        # 执行推理
        chain = system.reason(query)

        output.append(f"  推理链:")
        for step in chain.steps:
            output.append(f"    步骤{step.step_id}: {step.action}")
            if step.reasoning_text:
                output.append(f"      {step.reasoning_text[:60]}...")

        # 获取思维链解释
        explanation = system.explain(query)
        output.append(f"  思维链解释:")
        for line in explanation.split('\n')[:3]:
            output.append(f"    {line}")

        output.append(f"  最终置信度: {chain.compute_total_confidence():.2%}")

    return output


async def test_word_vectors(system: KnowledgeBlackHoleNLUSystem, dialogues: List[Dict]):
    """测试词向量功能"""
    output = []

    output.append("\n" + "=" * 70)
    output.append("[6] 词向量功能测试")

    # 获取一些测试词
    test_words = ["像素", "分辨率", "游戏", "系统", "数据"]

    output.append("\n  词向量测试:")
    for word in test_words:
        vec = system.get_word_vector(word)
        if vec is not None:
            output.append(f"    '{word}': 维度={len(vec)}, 范数={np.linalg.norm(vec):.3f}")
        else:
            output.append(f"    '{word}': 未在词汇表中")

    # 测试文本相似度
    output.append("\n  文本相似度测试:")
    text_pairs = [
        ("什么是像素", "像素是什么"),
        ("怎么写爬虫", "如何实现爬虫"),
        ("游戏设计", "战斗系统"),
    ]

    for t1, t2 in text_pairs:
        v1 = system.get_text_vector(t1)
        v2 = system.get_text_vector(t2)
        if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
            sim = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
            output.append(f"    相似度('{t1}', '{t2}') = {sim:.3f}")

    # 测试相似词查找
    output.append("\n  相似词查找:")
    for word in ["游戏", "数据", "系统"]:
        similar = system.find_similar_words(word, top_k=3)
        if similar:
            similar_str = ", ".join(f"{w}({s:.2f})" for w, s in similar)
            output.append(f"    '{word}' 相似词: {similar_str}")

    return output


async def main():
    """主函数"""
    results = []

    # 1. 加载并训练
    output, system, dialogues = await load_and_train()
    results.extend(output)

    # 2. 多 Agent 测试
    output, orchestrator = await test_with_agents(system, dialogues)
    results.extend(output)

    # 3. 推理能力测试
    output = await test_reasoning_capabilities(system)
    results.extend(output)

    # 4. 词向量测试
    output = await test_word_vectors(system, dialogues)
    results.extend(output)

    # 最终总结
    results.append("\n" + "=" * 70)
    results.append("测试完成")
    results.append("=" * 70)
    results.append("""
系统功能总结:

1. 知识黑洞引擎
   - 基于物理动力学的知识组织
   - 三定律驱动（引力、自旋、熵梯度）
   - 分层架构（r层/θ层/φ层）

2. 词向量数据库
   - PMI + SVD 词向量
   - 语义相似度计算
   - 相似词查找

3. 推理链系统
   - 演绎/归纳/类比推理
   - 思维链生成
   - 多步骤推理

4. 多 Agent 协作
   - 意图识别 Agent
   - 响应生成 Agent
   - 协调器管理

训练数据来源: D:\\训练数据
""")

    # 输出结果
    output_text = "\n".join(results)

    # 保存到文件
    output_file = "training_data_agent_test_output.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(output_text)

    # 显示结果
    os.system(f"type {output_file}")


if __name__ == "__main__":
    asyncio.run(main())
