"""测试自然语言理解能力"""

import sys
import os
from pathlib import Path

# Add project root to path
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.core.nlu.probabilistic.knowledge_blackhole_nlu import KnowledgeBlackHoleNLUSystem

def main():
    # 创建系统
    system = KnowledgeBlackHoleNLUSystem(
        use_layered=True,
        use_word_vectors=True,
        use_reasoning_chain=True,
        vector_dim=50,
    )

    # 训练一些样本
    training_data = [
        ('分析销售数据', 'analyze', []),
        ('统计用户数量', 'analyze', []),
        ('清洗数据', 'clean', []),
        ('清理重复项', 'clean', []),
        ('读取文件', 'read', []),
        ('加载配置', 'read', []),
        ('生成报告', 'report', []),
        ('创建报表', 'report', []),
        ('查询用户', 'query', []),
        ('搜索记录', 'query', []),
    ]
    system.learn(training_data)

    # 测试理解能力
    test_cases = [
        ('分析一下用户行为', 'analyze', '相似词匹配'),
        ('把重复的数据清理掉', 'clean', '语义理解'),
        ('帮我读一下这个文件', 'read', '同义表达'),
        ('出一份分析报告', 'report', '简洁表达'),
        ('今天天气怎么样', 'unknown', '未见过的意图'),
        ('帮我统计一下销售额', 'analyze', '相似任务'),
        ('把数据整理干净', 'clean', '模糊表达'),
        ('查一下用户信息', 'query', '同义动词'),
    ]

    print('=' * 70)
    print('自然语言理解能力测试')
    print('=' * 70)

    correct = 0
    for text, expected, category in test_cases:
        result = system.understand(text, use_reasoning=True)
        intent = result['intent']
        confidence = result['confidence']

        is_correct = intent == expected
        if is_correct:
            correct += 1

        status = '✓' if is_correct else '✗'
        print(f"\n输入: '{text}' [{category}]")
        print(f"  预测意图: {intent} (期望: {expected}) {status}")
        print(f"  置信度: {confidence:.2%}")

    accuracy = correct / len(test_cases)
    print(f"\n{'=' * 70}")
    print(f"准确率: {correct}/{len(test_cases)} ({accuracy:.1%})")

    # 显示系统能力
    print(f"\n{'=' * 70}")
    print("当前系统能力:")
    print("""
1. 意图分类 - 基于概率的意图识别
   - 训练过的意图: analyze, clean, read, report, query
   - 能够泛化到相似表达

2. 语义理解 - 基于词向量
   - 同义词识别 (统计/分析, 清理/清洗)
   - 相似度计算

3. 推理链 - 多步推理
   - 演绎推理: 从规则推导
   - 归纳推理: 从案例归纳
   - 类比推理: 相似性映射

4. 局限性:
   - 需要训练数据
   - 无法理解复杂语义关系
   - 没有常识推理能力
   - 不支持实体提取（时间、地点、人名等）
""")

if __name__ == "__main__":
    main()
