"""任务调度系统演示

展示任务调度系统的核心功能：
1. 任务提交
2. 优先级调度
3. 与 ThinkingAgent 集成
4. 结果报告生成
"""

import asyncio
import sys
import shutil
from pathlib import Path

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.core.scheduling import (
    TaskScheduler,
    TaskQueue,
    TaskInputHandler,
    ResultHandler,
    TaskPriority,
    TaskStatus,
)
from src.core.thinking import ThinkingAgent
from src.core.agent_registry import AgentRegistry


async def demo_basic_scheduling():
    """演示基本任务调度"""
    output = []
    output.append("\n" + "=" * 70)
    output.append("[1] 基本任务调度演示")
    output.append("=" * 70)

    scheduler = TaskScheduler(registry=None, thinker=None)

    # 提交任务
    task1 = await scheduler.submit("分析销售数据")
    task2 = await scheduler.submit({
        "operation": "clean",
        "file": "data.csv",
        "priority": "high"
    })

    output.append(f"\n任务1 ID: {task1.task_id}")
    output.append(f"任务1 请求: {task1.request}")
    output.append(f"任务1 状态: {task1.status.value}")

    output.append(f"\n任务2 ID: {task2.task_id}")
    output.append(f"任务2 优先级: {task2.priority.name}")

    # 执行任务
    result = await scheduler.execute(task1.task_id)
    output.append(f"\n执行结果: {'成功' if result.success else '失败'}")

    # 获取统计
    stats = scheduler.get_stats()
    output.append(f"\n调度统计:")
    output.append(f"  总任务数: {stats.total_tasks}")
    output.append(f"  完成数: {stats.completed_tasks}")

    return "\n".join(output)


async def demo_priority_queue():
    """演示优先级队列"""
    output = []
    output.append("\n" + "=" * 70)
    output.append("[2] 优先级队列演示")
    output.append("=" * 70)

    queue = TaskQueue()

    # 按随机顺序添加不同优先级任务
    tasks = [
        ("低优先级任务", TaskPriority.LOW),
        ("紧急任务", TaskPriority.URGENT),
        ("普通任务", TaskPriority.NORMAL),
        ("高优先级任务", TaskPriority.HIGH),
    ]

    output.append("\n添加任务（随机顺序）:")
    for name, priority in tasks:
        from src.core.scheduling.types import ScheduledTask
        task = ScheduledTask(
            task_id=f"task_{priority.name}_{name[:2]}",
            request=name,
            priority=priority
        )
        await queue.enqueue(task)
        output.append(f"  - {name} [{priority.name}]")

    output.append("\n出队顺序（优先级从高到低）:")
    while queue.get_pending_count() > 0:
        task = await queue.dequeue()
        output.append(f"  - {task.request} [{task.priority.name}]")

    return "\n".join(output)


async def demo_input_parsing():
    """演示输入解析"""
    output = []
    output.append("\n" + "=" * 70)
    output.append("[3] 输入解析演示")
    output.append("=" * 70)

    handler = TaskInputHandler()

    # 自然语言输入
    nl_task = handler.parse("分析 data.csv 文件并生成报告")
    output.append(f"\n自然语言输入:")
    output.append(f"  请求: {nl_task.request}")
    output.append(f"  状态: {nl_task.status.value}")

    # 结构化输入
    struct_task = handler.parse({
        "operation": "analyze",
        "file": "sales.csv",
        "parameters": {
            "analysis_type": "descriptive",
            "generate_charts": True
        },
        "priority": "high",
        "timeout": 600.0
    })
    output.append(f"\n结构化输入:")
    output.append(f"  操作: {struct_task.parsed_params.get('operation')}")
    output.append(f"  文件: {struct_task.parsed_params.get('file')}")
    output.append(f"  优先级: {struct_task.priority.name}")
    output.append(f"  超时: {struct_task.timeout}s")

    return "\n".join(output)


async def demo_result_report():
    """演示结果报告生成"""
    output = []
    output.append("\n" + "=" * 70)
    output.append("[4] 结果报告生成演示")
    output.append("=" * 70)

    handler = ResultHandler()

    # 创建模拟任务和结果
    from src.core.scheduling.types import ScheduledTask
    from src.core.thinking.types import CoordinationResult

    task = ScheduledTask(
        task_id="report_demo_001",
        request="数据分析报告演示",
        status=TaskStatus.COMPLETED
    )
    task.started_at = "2024-01-15T10:00:00"
    task.completed_at = "2024-01-15T10:05:30"

    coordination = CoordinationResult(
        coordination_id="coord_001",
        original_task="数据分析报告演示",
        success=True,
        final_result={"processed_rows": 1000, "columns": 15},
        agents_used=["reader_001", "cleaner_001", "analyzer_001"],
        total_duration=5.5
    )

    result = handler.process(task, coordination)
    output.append(f"\n处理结果:")
    output.append(f"  成功: {result['success']}")
    output.append(f"  执行时间: {result['execution_time']:.2f}s")
    output.append(f"  使用Agent: {', '.join(result['agents_used'])}")

    # 生成报告
    report = handler.generate_report(task)
    output.append(f"\nHTML报告片段:")
    output.append("  " + report[:200] + "...")

    return "\n".join(output)


async def demo_monitoring():
    """演示调度监控"""
    output = []
    output.append("\n" + "=" * 70)
    output.append("[5] 调度监控演示")
    output.append("=" * 70)

    from src.core.scheduling.monitor import SchedulerMonitor
    from src.core.scheduling.types import ScheduledTask

    monitor = SchedulerMonitor()
    monitor.start()

    # 模拟一些任务
    tasks = {
        "task_001": ScheduledTask(task_id="task_001", request="任务1", status=TaskStatus.COMPLETED),
        "task_002": ScheduledTask(task_id="task_002", request="任务2", status=TaskStatus.COMPLETED),
        "task_003": ScheduledTask(task_id="task_003", request="任务3", status=TaskStatus.FAILED),
        "task_004": ScheduledTask(task_id="task_004", request="任务4", status=TaskStatus.QUEUED),
    }

    stats = monitor.get_stats(tasks)
    output.append(f"\n任务统计:")
    output.append(f"  总数: {stats.total_tasks}")
    output.append(f"  完成: {stats.completed_tasks}")
    output.append(f"  失败: {stats.failed_tasks}")
    output.append(f"  等待: {stats.pending_tasks}")
    output.append(f"  成功率: {stats.completed_tasks / stats.total_tasks * 100:.1f}%")

    health = monitor.get_health_status(tasks)
    output.append(f"\n健康状态:")
    output.append(f"  状态: {health['status']}")
    output.append(f"  成功率: {health['success_rate']:.1%}")

    return "\n".join(output)


async def demo_integration():
    """演示与 ThinkingAgent 集成"""
    output = []
    output.append("\n" + "=" * 70)
    output.append("[6] ThinkingAgent 集成演示")
    output.append("=" * 70)

    # 创建注册中心
    registry = AgentRegistry()

    # 创建思考 Agent
    thinker = ThinkingAgent(
        "thinker_001",
        "思考专家",
        registry=registry,
        message_store="demo_scheduler_messages"
    )

    # 创建调度器
    scheduler = TaskScheduler(
        registry=registry,
        thinker=thinker,
        message_store="demo_scheduler_messages"
    )

    output.append("\n创建组件:")
    output.append("  - AgentRegistry: 已初始化")
    output.append("  - ThinkingAgent: thinker_001")
    output.append("  - TaskScheduler: 已初始化")

    # 提交任务
    task = await scheduler.submit("分析系统状态")
    output.append(f"\n提交任务: {task.task_id}")

    # 初始化并执行
    await scheduler.initialize()

    # 由于没有注册其他 Agent，执行会简化
    output.append(f"\n调度器初始化完成")
    output.append(f"可以开始处理任务...")

    # 获取最终统计
    stats = scheduler.get_stats()
    output.append(f"\n最终统计:")
    output.append(f"  总任务: {stats.total_tasks}")

    # 清理
    if Path("demo_scheduler_messages").exists():
        shutil.rmtree("demo_scheduler_messages")

    return "\n".join(output)


async def main():
    """主函数"""
    output_file = "demo_scheduler_output.txt"

    results = []
    results.append("\n" + "=" * 70)
    results.append("任务调度系统 (TaskScheduler) 演示")
    results.append("=" * 70)

    results.append(await demo_basic_scheduling())
    results.append(await demo_priority_queue())
    results.append(await demo_input_parsing())
    results.append(await demo_result_report())
    results.append(await demo_monitoring())
    results.append(await demo_integration())

    results.append("\n\n" + "=" * 70)
    results.append("总结")
    results.append("=" * 70)
    results.append("""
任务调度系统核心能力:

1. 多格式输入支持
   - 自然语言字符串
   - 结构化字典
   - 自动解析和参数提取

2. 优先级调度
   - LOW, NORMAL, HIGH, URGENT 四级优先级
   - 高优先级任务优先处理

3. 完整处理流水线
   - 输入解析 → 任务分析 → 深度思考 → 协调执行 → 结果整合

4. ThinkingAgent 集成
   - 作为核心大脑进行任务理解和规划
   - 协调多个专家 Agent 协作

5. 监控和报告
   - 实时统计
   - HTML 格式报告
   - 健康状态检查

6. 任务生命周期管理
   - 提交、执行、取消
   - 超时和重试机制
""")

    # 写入文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(results))


if __name__ == "__main__":
    asyncio.run(main())
    # 直接读取文件内容显示（避免 stdout 问题）
    import os
    os.system(f"type demo_scheduler_output.txt")
