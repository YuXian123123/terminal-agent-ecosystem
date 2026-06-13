"""词向量数据库和推理链测试

测试知识黑洞 NLU 系统的：
1. 词向量数据库
2. 推理链生成
3. 思维链解释
"""

import asyncio
import sys
import os
from pathlib import Path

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

from src.core.nlu.probabilistic.knowledge_blackhole_nlu import KnowledgeBlackHoleNLUSystem
from src.core.nlu.probabilistic.word_vector_db import WordVectorDatabase
from src.core.nlu.probabilistic.reasoning_chain import (
    ReasoningEngine,
    ChainOfThoughtReasoner,
    ReasoningChain,
)


async def test_word_vector_db():
    """测试词向量数据库"""
    output = []
    output.append("=" * 70)
    output.append("词向量数据库测试")
    output.append("=" * 70)

    # 训练数据
    texts = [
        "分析销售数据",
        "分析用户行为",
        "统计一下数据",
        "清洗数据",
        "清理重复记录",
        "去除异常值",
        "读取文件",
        "加载配置",
        "导入数据",
        "生成报告",
        "创建报表",
        "导出分析报告",
        "查询用户",
        "搜索记录",
        "查找数据",
    ]

    output.append(f"\n[1] 训练词向量（共 {len(texts)} 个文本）")

    # 创建并训练
    wv_db = WordVectorDatabase(vector_dim=30, window_size=3)
    wv_db.train(texts)

    output.append(f"  词汇表大小: {wv_db.get_vocabulary_size()}")
    output.append(f"  向量维度: {wv_db.get_embedding_dim()}")

    # 测试词向量
    output.append("\n[2] 词向量测试")

    test_words = ["分析", "数据", "清洗", "读取", "查询"]
    for word in test_words:
        vec = wv_db.get_vector(word)
        if vec is not None:
            output.append(f"  '{word}': 向量维度={len(vec)}, 范数={np.linalg.norm(vec):.3f}")
        else:
            output.append(f"  '{word}': 未在词汇表中")

    # 测试相似度
    output.append("\n[3] 词语相似度测试")

    word_pairs = [
        ("分析", "统计"),
        ("清洗", "清理"),
        ("读取", "加载"),
        ("查询", "搜索"),
        ("分析", "清洗"),
    ]

    for w1, w2 in word_pairs:
        sim = wv_db.cosine_similarity(w1, w2)
        output.append(f"  相似度('{w1}', '{w2}') = {sim:.3f}")

    # 测试文本相似度
    output.append("\n[4] 文本相似度测试")

    text_pairs = [
        ("分析销售数据", "统计一下数据"),
        ("清洗数据", "清理重复记录"),
        ("读取文件", "加载配置"),
        ("生成报告", "创建报表"),
    ]

    for t1, t2 in text_pairs:
        sim = wv_db.text_similarity(t1, t2)
        output.append(f"  相似度('{t1}', '{t2}') = {sim:.3f}")

    # 测试相似词
    output.append("\n[5] 相似词查找")

    for word in ["分析", "数据", "读取"]:
        similar = wv_db.most_similar(word, top_k=5)
        if similar:
            similar_str = ", ".join(f"{w}({s:.2f})" for w, s in similar)
            output.append(f"  '{word}' 的相似词: {similar_str}")

    return "\n".join(output)


async def test_reasoning_chain():
    """测试推理链"""
    output = []
    output.append("\n" + "=" * 70)
    output.append("推理链测试")
    output.append("=" * 70)

    # 创建系统（启用词向量和推理链）
    output.append("\n[1] 初始化系统")
    system = KnowledgeBlackHoleNLUSystem(
        use_layered=True,
        use_word_vectors=True,
        use_reasoning_chain=True,
        vector_dim=30,
    )

    # 训练数据
    training_data = [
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
    ]

    output.append("  训练中...")
    system.learn(training_data)

    stats = system.get_stats()
    output.append(f"  知识点数: {stats['n_knowledge_points']}")
    output.append(f"  词汇表大小: {stats.get('vocabulary_size', 0)}")

    # 测试推理链
    output.append("\n[2] 推理链生成")

    test_queries = [
        "分析销售趋势并生成报告",
        "读取配置文件并清洗数据",
        "查询用户数据",
    ]

    for query in test_queries:
        output.append(f"\n  查询: '{query}'")
        chain = system.reason(query)

        output.append(f"  推理步骤: {len(chain.steps)}")
        for step in chain.steps:
            output.append(f"    步骤{step.step_id}: {step.action} (置信度: {step.confidence:.2%})")

        output.append(f"  总置信度: {chain.compute_total_confidence():.2%}")

    # 测试思维链
    output.append("\n[3] 思维链（Chain of Thought）")

    cot_queries = [
        "帮我分析一下销售数据",
        "把重复的数据清洗掉",
    ]

    for query in cot_queries:
        output.append(f"\n  查询: '{query}'")
        explanation = system.explain(query)
        output.append(f"  思维链:")
        for line in explanation.split('\n'):
            output.append(f"    {line}")

    # 测试理解结果
    output.append("\n[4] 增强理解结果")

    test_text = "分析用户行为数据"
    result = system.understand(test_text, use_reasoning=True)

    output.append(f"\n  '{test_text}'")
    output.append(f"    意图: {result['intent']}")
    output.append(f"    置信度: {result['confidence']:.2%}")

    if "semantic_similarity" in result:
        output.append(f"    语义相似度:")
        for intent, sim in sorted(result["semantic_similarity"].items(), key=lambda x: -x[1])[:3]:
            output.append(f"      {intent}: {sim:.3f}")

    if "cot_explanation" in result:
        output.append(f"    思维链解释:")
        for line in result["cot_explanation"].split('\n')[:5]:
            output.append(f"      {line}")

    return "\n".join(output)


async def test_integrated_system():
    """测试集成系统"""
    output = []
    output.append("\n" + "=" * 70)
    output.append("集成系统测试")
    output.append("=" * 70)

    # 创建系统
    system = KnowledgeBlackHoleNLUSystem(
        use_layered=True,
        use_word_vectors=True,
        use_reasoning_chain=True,
        vector_dim=50,
    )

    # 训练
    training_data = [
        ("分析销售数据", "analyze", []),
        ("统计用户数量", "analyze", []),
        ("计算平均值", "analyze", []),
        ("清洗数据", "clean", []),
        ("清理重复项", "clean", []),
        ("去除异常值", "clean", []),
        ("读取文件", "read", []),
        ("加载配置", "read", []),
        ("导入数据", "read", []),
        ("生成报告", "report", []),
        ("创建报表", "report", []),
        ("导出文档", "report", []),
        ("查询用户", "query", []),
        ("搜索记录", "query", []),
        ("查找信息", "query", []),
    ]

    output.append("\n[1] 训练系统...")
    system.learn(training_data)

    # 测试各种功能
    output.append("\n[2] 功能测试")

    # 词向量
    output.append("\n  词向量功能:")
    vec = system.get_word_vector("分析")
    if vec is not None:
        output.append(f"    '分析' 向量维度: {len(vec)}")

    similar_words = system.find_similar_words("数据", top_k=5)
    if similar_words:
        similar_str = ", ".join(f"{w}({s:.2f})" for w, s in similar_words)
        output.append(f"    '数据' 相似词: {similar_str}")

    # 文本向量
    text_vec = system.get_text_vector("分析销售数据")
    output.append(f"    文本向量维度: {len(text_vec)}")

    # 推理链
    output.append("\n  推理链功能:")
    chain = system.reason("分析销售数据并生成报告")
    output.append(f"    推理步骤数: {len(chain.steps)}")
    output.append(f"    最终意图: {chain.final_result.get('intent', 'unknown') if chain.final_result else 'N/A'}")

    # 思维链
    output.append("\n  思维链功能:")
    thoughts = system.think("帮我统计一下用户数量")
    for i, thought in enumerate(thoughts[:3]):
        output.append(f"    {i+1}. {thought}")

    # 理解结果
    output.append("\n[3] 综合理解测试")

    test_cases = [
        ("分析用户行为", "analyze"),
        ("清理一下数据", "clean"),
        ("读取配置文件", "read"),
        ("出一份报告", "report"),
        ("找一下用户信息", "query"),
    ]

    correct = 0
    for text, expected in test_cases:
        result = system.understand(text, use_reasoning=True)
        intent = result["intent"]
        confidence = result["confidence"]

        is_correct = "✓" if intent == expected else "✗"
        if intent == expected:
            correct += 1

        output.append(f"\n  '{text}'")
        output.append(f"    预测: {intent} (期望: {expected}) {is_correct}")
        output.append(f"    置信度: {confidence:.2%}")

        # 显示推理信息
        if "reasoning_chain" in result:
            chain_info = result["reasoning_chain"]
            output.append(f"    推理步骤: {chain_info.get('num_steps', 0)}")

    accuracy = correct / len(test_cases)
    output.append(f"\n  准确率: {correct}/{len(test_cases)} ({accuracy:.1%})")

    # 统计信息
    output.append("\n[4] 系统统计")

    stats = system.get_stats()
    output.append(f"  知识点数: {stats['n_knowledge_points']}")
    output.append(f"  意图数: {stats['n_intents']}")
    output.append(f"  词汇表大小: {stats.get('vocabulary_size', 0)}")
    output.append(f"  向量维度: {stats.get('vector_dim', 0)}")
    output.append(f"  经验记录: {stats['experience_count']}")

    if "reasoning_stats" in stats:
        rs = stats["reasoning_stats"]
        output.append(f"  推理链数: {rs.get('total_reasoning_chains', 0)}")
        output.append(f"  平均步骤: {rs.get('average_steps', 0):.1f}")

    return "\n".join(output)


# 导入 numpy（在异步函数外部）
import numpy as np


async def main():
    """主函数"""
    results = []

    # 测试词向量数据库
    results.append(await test_word_vector_db())

    # 测试推理链
    results.append(await test_reasoning_chain())

    # 测试集成系统
    results.append(await test_integrated_system())

    # 输出结果
    output = "\n".join(results)

    # 保存到文件
    output_file = "word_vector_reasoning_test_output.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(output)

    # 显示结果
    os.system(f"type {output_file}")


if __name__ == "__main__":
    asyncio.run(main())
