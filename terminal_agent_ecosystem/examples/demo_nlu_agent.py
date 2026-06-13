"""NLU Agent 演示

展示自然语言理解 Agent 的核心功能：
1. 意图识别
2. 实体提取
3. 参数解析
4. 与 TaskScheduler 集成
"""

import asyncio
import sys
import shutil
from pathlib import Path

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.core.nlu import NLUAgent, IntentClassifier, EntityExtractor
from src.core.scheduling import TaskScheduler, TaskPriority


async def demo_intent_recognition():
    """演示意图识别"""
    output = []
    output.append("\n" + "=" * 70)
    output.append("[1] 意图识别演示")
    output.append("=" * 70)

    classifier = IntentClassifier()

    test_cases = [
        "分析 sales.csv 文件",
        "清洗数据并去除重复",
        "读取 data.json",
        "生成分析报告",
        "比较两个数据集的差异",
        "查询价格大于100的记录",
        "analyze the data",
        "process and clean the file"
    ]

    output.append("\n意图识别结果:")
    for text in test_cases:
        intent = await classifier.classify(text)
        output.append(f"  '{text[:30]}...' → {intent.name} (置信度: {intent.confidence:.2f})")

    return "\n".join(output)


async def demo_entity_extraction():
    """演示实体提取"""
    output = []
    output.append("\n" + "=" * 70)
    output.append("[2] 实体提取演示")
    output.append("=" * 70)

    extractor = EntityExtractor()

    test_cases = [
        "分析 sales.csv 文件的 price 列",
        "读取 data.json 和 report.xlsx",
        "统计 2024-01-15 到 2024-12-31 的数据",
        "取前 100 行数据",
    ]

    output.append("\n实体提取结果:")
    for text in test_cases:
        entities = await extractor.extract(text)
        output.append(f"\n  文本: '{text}'")
        for entity in entities:
            output.append(f"    - {entity.entity_type}: {entity.value}")

    return "\n".join(output)


async def demo_nlu_understanding():
    """演示完整理解"""
    output = []
    output.append("\n" + "=" * 70)
    output.append("[3] 完整理解演示")
    output.append("=" * 70)

    agent = NLUAgent()

    test_cases = [
        "分析 sales.csv 文件的 price 列",
        "紧急清洗 data.csv 并生成报告",
        "读取 users.json 的 name 和 email 列",
        "统计 2024年第一季度 的销售数据",
    ]

    output.append("\n完整理解结果:")
    for text in test_cases:
        result = await agent.understand(text)
        output.append(f"\n  文本: '{text}'")
        output.append(f"    意图: {result.intent.name} (置信度: {result.confidence:.2f})")
        output.append(f"    实体: {len(result.entities)} 个")
        output.append(f"    参数: {result.parameters}")

    return "\n".join(output)


async def demo_scheduler_integration():
    """演示与 TaskScheduler 集成"""
    output = []
    output.append("\n" + "=" * 70)
    output.append("[4] TaskScheduler 集成演示")
    output.append("=" * 70)

    # 创建 NLU Agent
    nlu_agent = NLUAgent("nlu_demo", "语言理解专家")

    # 创建带 NLU 的调度器
    scheduler = TaskScheduler(
        registry=None,
        thinker=None,
        nlu_agent=nlu_agent,
        message_store="demo_nlu_messages"
    )

    output.append("\n创建组件:")
    output.append("  - NLUAgent: nlu_demo")
    output.append("  - TaskScheduler: 已配置 NLU")

    # 提交自然语言任务
    test_requests = [
        "分析 sales.csv 文件",
        "紧急处理 data.csv",
        "读取 config.json"
    ]

    output.append("\n任务提交和解析:")
    for request in test_requests:
        task = await scheduler.submit(request)
        output.append(f"\n  请求: '{request}'")
        output.append(f"    任务ID: {task.task_id}")
        output.append(f"    优先级: {task.priority.name}")
        output.append(f"    解析参数: {task.parsed_params}")

    # 清理
    if Path("demo_nlu_messages").exists():
        shutil.rmtree("demo_nlu_messages")

    return "\n".join(output)


async def demo_priority_inference():
    """演示优先级推断"""
    output = []
    output.append("\n" + "=" * 70)
    output.append("[5] 优先级推断演示")
    output.append("=" * 70)

    nlu_agent = NLUAgent()
    from src.core.scheduling.input_handler import TaskInputHandler

    handler = TaskInputHandler(nlu_agent)

    test_cases = [
        "紧急分析这个文件",
        "立即处理数据！",
        "重要报告需要尽快完成",
        "稍后处理这个任务",
        "后台分析数据",
        "普通任务，不急"
    ]

    output.append("\n优先级推断结果:")
    for text in test_cases:
        task = await handler.parse_async(text)
        output.append(f"  '{text}' → {task.priority.name}")

    return "\n".join(output)


async def demo_supported_features():
    """演示支持的功能"""
    output = []
    output.append("\n" + "=" * 70)
    output.append("[6] 支持的功能")
    output.append("=" * 70)

    agent = NLUAgent()

    output.append("\n支持的意图类型:")
    for intent in agent.get_supported_intents():
        output.append(f"  - {intent}")

    output.append("\n支持的实体类型:")
    for entity_type in agent.get_supported_entity_types():
        output.append(f"  - {entity_type}")

    return "\n".join(output)


async def main():
    """主函数"""
    output_file = "demo_nlu_output.txt"

    results = []
    results.append("\n" + "=" * 70)
    results.append("自然语言理解 Agent (NLU Agent) 演示")
    results.append("=" * 70)

    results.append(await demo_intent_recognition())
    results.append(await demo_entity_extraction())
    results.append(await demo_nlu_understanding())
    results.append(await demo_scheduler_integration())
    results.append(await demo_priority_inference())
    results.append(await demo_supported_features())

    results.append("\n\n" + "=" * 70)
    results.append("总结")
    results.append("=" * 70)
    results.append("""
NLU Agent 核心能力:

1. 意图识别
   - 支持多种操作意图（分析、清洗、读取、报告等）
   - 中英文混合支持
   - 置信度评估

2. 实体提取
   - 文件名（csv, json, excel 等）
   - 列名/字段名
   - 数值和日期
   - 邮箱、URL 等

3. 参数解析
   - 将意图和实体转换为结构化参数
   - 支持参数验证和默认值

4. 与 TaskScheduler 集成
   - 自动推断任务优先级
   - 智能解析自然语言请求
   - 增强调度器的理解能力
""")

    # 写入文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(results))


if __name__ == "__main__":
    asyncio.run(main())
    # 显示输出
    import os
    os.system(f"type demo_nlu_output.txt")
