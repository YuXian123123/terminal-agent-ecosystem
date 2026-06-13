"""思考Agent演示

展示思考Agent的核心功能：
1. 深度推理
2. 决策支持
3. 计划制定
4. Agent协调
"""

import asyncio
import sys
from pathlib import Path
import shutil

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.core.thinking import (
    ThinkingAgent,
    ThinkingMode,
    Coordinator,
    TaskDecomposer,
    Plan,
    Step,
    CoordinationStrategy,
)
from src.core.agent_registry import AgentRegistry
from src.core.types import Task


class MockDataReaderAgent:
    """模拟数据读取Agent"""
    agent_id = "reader_001"
    operations = ["read", "parse"]


class MockDataCleanerAgent:
    """模拟数据清洗Agent"""
    agent_id = "cleaner_001"
    operations = ["clean", "validate"]


class MockDataAnalyzerAgent:
    """模拟数据分析Agent"""
    agent_id = "analyzer_001"
    operations = ["analyze", "report"]


async def demo_thinking():
    """演示思考功能"""
    print("\n" + "=" * 70)
    print("[1] 深度思考演示")
    print("=" * 70)

    agent = ThinkingAgent("thinker_001", "思考专家")

    # 思考问题
    problems = [
        "如何优化数据处理流程?",
        "分析系统性能瓶颈",
        "决定最佳的数据存储方案",
    ]

    for problem in problems:
        print(f"\n问题: {problem}")
        session = await agent.think(problem)
        print(f"  思考模式: {session.thinking_mode.value}")
        print(f"  推理链数: {len(session.reasoning_chains)}")
        print(f"  决策数: {len(session.decisions)}")
        print(f"  计划数: {len(session.plans)}")
        print(f"  结论: {session.conclusion[:50]}..." if session.conclusion else "  结论: 无")


async def demo_task_decomposition():
    """演示任务分解"""
    print("\n" + "=" * 70)
    print("[2] 任务分解演示")
    print("=" * 70)

    decomposer = TaskDecomposer()

    tasks = [
        {"type": "process_data", "file": "sales.csv"},
        {"type": "analyze_data", "file": "users.csv", "operations": ["clean", "analyze"]},
        {"type": "clean_data", "file": "data.csv"},
    ]

    for task in tasks:
        print(f"\n原任务: {task}")
        subtasks = decomposer.decompose(task)
        print(f"分解结果:")
        for i, st in enumerate(subtasks, 1):
            print(f"  {i}. 操作: {st.get('operation', 'unknown')}")


async def demo_coordination():
    """演示Agent协调"""
    print("\n" + "=" * 70)
    print("[3] Agent协调演示")
    print("=" * 70)

    # 创建注册中心
    registry = AgentRegistry()

    # 添加模拟Agent
    from src.core.agent_registry import AgentInfo
    from src.core.types import AgentState

    registry._agents["reader_001"] = AgentInfo(
        agent_id="reader_001",
        name="数据读取专家",
        state=AgentState.IDLE,
        capabilities=[],
        operations={"read", "parse"},
        created_at="2024-01-01",
        last_heartbeat="2024-01-01"
    )

    registry._agents["cleaner_001"] = AgentInfo(
        agent_id="cleaner_001",
        name="数据清洗专家",
        state=AgentState.IDLE,
        capabilities=[],
        operations={"clean", "validate"},
        created_at="2024-01-01",
        last_heartbeat="2024-01-01"
    )

    registry._agents["analyzer_001"] = AgentInfo(
        agent_id="analyzer_001",
        name="数据分析专家",
        state=AgentState.IDLE,
        capabilities=[],
        operations={"analyze", "report"},
        created_at="2024-01-01",
        last_heartbeat="2024-01-01"
    )

    # 创建思考Agent并设置协调器
    thinker = ThinkingAgent("thinker_main", "主思考Agent")

    # 创建通信器和协调器
    from src.core.html_communication import HTMLCommunicator

    store_path = "demo_thinking_messages"
    if Path(store_path).exists():
        shutil.rmtree(store_path)

    communicator = HTMLCommunicator("thinker_main", store_path, retention_days=7)
    coordinator = Coordinator(registry, communicator)

    # 测试协调
    print("\n测试Agent发现:")
    for op in ["read", "clean", "analyze"]:
        agent = coordinator.find_best_agent(op)
        if agent:
            print(f"  '{op}' -> {agent.agent_id}")
        else:
            print(f"  '{op}' -> 无匹配Agent")

    print("\n测试任务协调:")
    task = {
        "type": "process_data",
        "file": "data.csv"
    }

    result = await coordinator.coordinate_task(task)
    print(f"  协调ID: {result.coordination_id}")
    print(f"  成功: {result.success}")
    print(f"  使用Agent: {result.agents_used}")
    print(f"  耗时: {result.total_duration:.2f}s")

    # 清理
    if Path(store_path).exists():
        shutil.rmtree(store_path)


async def demo_plan_execution():
    """演示计划执行"""
    print("\n" + "=" * 70)
    print("[4] 计划执行演示")
    print("=" * 70)

    # 创建执行计划
    steps = [
        Step(
            step_id="s1",
            description="读取数据文件",
            agent_type="reader",
            operation="read",
            parameters={"file": "data.csv"},
            estimated_duration=2.0
        ),
        Step(
            step_id="s2",
            description="清洗数据",
            agent_type="cleaner",
            operation="clean",
            parameters={},
            estimated_duration=3.0
        ),
        Step(
            step_id="s3",
            description="分析数据",
            agent_type="analyzer",
            operation="analyze",
            parameters={},
            estimated_duration=4.0
        ),
    ]

    plan = Plan(
        plan_id="plan_001",
        goal="处理并分析数据",
        steps=steps,
        dependencies={"s2": ["s1"], "s3": ["s2"]},
        estimated_duration=9.0,
        strategy=CoordinationStrategy.SEQUENTIAL
    )

    print(f"\n计划: {plan.goal}")
    print(f"策略: {plan.strategy.value}")
    print(f"预估时长: {plan.estimated_duration}秒")
    print(f"\n执行顺序:")
    order = plan.get_execution_order()
    for i, step_id in enumerate(order, 1):
        step = next(s for s in steps if s.step_id == step_id)
        print(f"  {i}. {step.description} ({step.agent_type})")


async def demo_thinking_modes():
    """演示思考模式"""
    print("\n" + "=" * 70)
    print("[5] 思考模式演示")
    print("=" * 70)

    modes = [
        (ThinkingMode.ANALYTICAL, "分析型：逻辑分解、逐步推理"),
        (ThinkingMode.INTUITIVE, "直觉型：模式匹配、快速判断"),
        (ThinkingMode.CREATIVE, "创造型：发散思维、创新方案"),
        (ThinkingMode.CRITICAL, "批判型：质疑假设、寻找漏洞"),
        (ThinkingMode.SYSTEMS, "系统型：全局视角、关联分析"),
        (ThinkingMode.STRATEGIC, "战略型：长远规划、资源优化"),
    ]

    agent = ThinkingAgent("thinker_demo")

    for mode, description in modes:
        agent.thinking_mode = mode
        print(f"\n{mode.value} ({description})")


async def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("思考Agent (ThinkingAgent) 演示")
    print("=" * 70)

    await demo_thinking()
    await demo_task_decomposition()
    await demo_coordination()
    await demo_plan_execution()
    await demo_thinking_modes()

    print("\n" + "=" * 70)
    print("总结")
    print("=" * 70)
    print("""
思考Agent核心能力:

1. 深度推理
   - 多层次分析问题
   - 归纳、演绎、溯因推理
   - 生成推理链和结论

2. 决策支持
   - 多选项评估
   - 风险分析
   - 置信度计算

3. 计划制定
   - 任务分解
   - 依赖分析
   - 资源分配

4. Agent协调（核心创新）
   - 自动发现合适Agent
   - 任务分配和执行监控
   - 结果整合
   - 失败恢复

5. 思考模式
   - 分析型、直觉型、创造型
   - 批判型、系统型、战略型

6. 自我反思
   - 元认知评估
   - 持续改进
""")


if __name__ == "__main__":
    asyncio.run(main())
