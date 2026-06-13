"""Agent注册中心演示

展示Agent注册、发现、健康检查和通信功能。
"""

import asyncio
import sys
from pathlib import Path
import shutil

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.core.agent_registry import AgentRegistry, RegistryConfig, AgentInfo
from src.core.html_communication import HTMLCommunicator
from src.core.agent_base import ExpertAgent
from src.core.types import AgentState, AgentCapability, Task, TaskResult


class DataCleaningAgent(ExpertAgent):
    """数据清洗智能体"""

    def __init__(self, agent_id: str):
        super().__init__(agent_id=agent_id, name="数据清洗专家")
        self.communicator = None

    async def process_task(self, task: Task) -> TaskResult:
        return TaskResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            success=True,
            statistics={"cleaned_rows": 100}
        )

    async def get_capabilities(self) -> list:
        return [
            AgentCapability(
                name="data_cleaning",
                description="数据清洗和处理",
                supported_operations=["clean", "validate", "deduplicate", "handle_missing"]
            )
        ]

    def setup_communicator(self, store_path: str):
        self.communicator = HTMLCommunicator(
            agent_id=self.agent_id,
            store_path=store_path,
            retention_days=7
        )


class DataAnalysisAgent(ExpertAgent):
    """数据分析智能体"""

    def __init__(self, agent_id: str):
        super().__init__(agent_id=agent_id, name="数据分析专家")
        self.communicator = None

    async def process_task(self, task: Task) -> TaskResult:
        return TaskResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            success=True,
            statistics={"analysis_type": "correlation"}
        )

    async def get_capabilities(self) -> list:
        return [
            AgentCapability(
                name="data_analysis",
                description="数据分析和统计",
                supported_operations=["analyze", "correlate", "summarize", "visualize"]
            )
        ]

    def setup_communicator(self, store_path: str):
        self.communicator = HTMLCommunicator(
            agent_id=self.agent_id,
            store_path=store_path,
            retention_days=7
        )


class DataStorageAgent(ExpertAgent):
    """数据存储智能体"""

    def __init__(self, agent_id: str):
        super().__init__(agent_id=agent_id, name="数据存储专家")
        self.communicator = None

    async def process_task(self, task: Task) -> TaskResult:
        return TaskResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            success=True,
            output_file="output.csv"
        )

    async def get_capabilities(self) -> list:
        return [
            AgentCapability(
                name="data_storage",
                description="数据存储和导出",
                supported_operations=["save", "export", "backup", "archive"]
            )
        ]

    def setup_communicator(self, store_path: str):
        self.communicator = HTMLCommunicator(
            agent_id=self.agent_id,
            store_path=store_path,
            retention_days=7
        )


async def demo_registration():
    """演示Agent注册"""
    print("\n" + "=" * 70)
    print("[1] Agent注册演示")
    print("=" * 70)

    registry = AgentRegistry()

    # 创建Agent
    cleaner = DataCleaningAgent("cleaner_001")
    analyzer = DataAnalysisAgent("analyzer_001")
    storage = DataStorageAgent("storage_001")

    # 注册Agent
    print("\n注册Agent...")
    result1 = await registry.register(cleaner)
    result2 = await registry.register(analyzer)
    result3 = await registry.register(storage)

    print(f"  cleaner_001 注册: {'✅ 成功' if result1 else '❌ 失败'}")
    print(f"  analyzer_001 注册: {'✅ 成功' if result2 else '❌ 失败'}")
    print(f"  storage_001 注册: {'✅ 成功' if result3 else '❌ 失败'}")

    # 显示统计
    stats = registry.get_stats()
    print(f"\n注册中心统计:")
    print(f"  总Agent数: {stats['total_agents']}")
    print(f"  健康Agent数: {stats['healthy_agents']}")
    print(f"  支持的操作数: {stats['total_operations']}")

    return registry


async def demo_discovery(registry: AgentRegistry):
    """演示Agent发现"""
    print("\n" + "=" * 70)
    print("[2] Agent发现演示")
    print("=" * 70)

    # 通过操作查找Agent
    operations = ["clean", "analyze", "save", "visualize"]

    print("\n通过操作查找Agent:")
    for op in operations:
        agents = registry.find_agents_by_operation(op)
        if agents:
            print(f"  '{op}': {[a.agent_id for a in agents]}")
        else:
            print(f"  '{op}': 无匹配Agent")

    # 列出所有Agent
    print("\n所有注册的Agent:")
    for info in registry.list_all_agents():
        print(f"  {info.agent_id}: {info.name}")
        print(f"    状态: {info.state}")
        print(f"    操作: {info.operations}")


async def demo_communication(registry: AgentRegistry, store_path: str):
    """演示Agent通信"""
    print("\n" + "=" * 70)
    print("[3] Agent通信演示")
    print("=" * 70)

    # 设置通信器
    cleaner = registry.get_agent_instance("cleaner_001")
    analyzer = registry.get_agent_instance("analyzer_001")

    cleaner.setup_communicator(store_path)
    analyzer.setup_communicator(store_path)

    # 发送任务请求
    print("\n发送任务请求: cleaner -> analyzer")
    await cleaner.communicator.send(
        receiver="analyzer_001",
        message_type="task_request",
        payload={
            "task_type": "analyze_data",
            "data_info": {
                "file": "cleaned_data.csv",
                "rows": 10000,
                "columns": 15
            },
            "requirements": {
                "analysis_type": "correlation",
                "output_format": "html"
            }
        },
        priority="high"
    )

    # Analyzer接收消息
    messages = await analyzer.communicator.receive()
    print(f"\nAnalyzer收到消息:")
    for msg in messages:
        print(f"  发送者: {msg.sender}")
        print(f"  类型: {msg.message_type}")
        print(f"  优先级: {msg.priority}")
        print(f"  任务: {msg.payload.get('task_type', 'N/A')}")

    # 广播状态更新
    print("\n广播状态更新: cleaner -> 所有Agent")
    await cleaner.communicator.broadcast(
        message_type="status_update",
        payload={
            "status": "cleaning_completed",
            "rows_processed": 10000,
            "quality_score": 95.5
        }
    )

    print(f"\n消息存储在: {store_path}/")
    print(f"查看消息: 用浏览器打开 {store_path}/index.html")


async def demo_heartbeat():
    """演示心跳机制"""
    print("\n" + "=" * 70)
    print("[4] 心跳与超时演示")
    print("=" * 70)

    config = RegistryConfig(heartbeat_timeout_seconds=1.0)
    registry = AgentRegistry(config)

    agent1 = DataCleaningAgent("alive_agent")
    agent2 = DataAnalysisAgent("inactive_agent")

    await registry.register(agent1)
    await registry.register(agent2)

    print("\n初始状态:")
    for info in registry.list_all_agents():
        print(f"  {info.agent_id}: {info.state}")

    # 保持agent1活跃
    print("\n保持 alive_agent 发送心跳...")
    for _ in range(3):
        await registry.heartbeat("alive_agent")
        await asyncio.sleep(0.4)

    # 等待超时
    print("\n等待超时检查...")
    await asyncio.sleep(1.2)
    registry.check_timeouts()

    print("\n超时检查后:")
    for info in registry.list_all_agents():
        status = "✅ 活跃" if info.state == AgentState.IDLE else "❌ 离线"
        print(f"  {info.agent_id}: {info.state} {status}")

    healthy = registry.list_healthy_agents()
    print(f"\n健康Agent数: {len(healthy)}")
    print(f"健康Agent: {[a.agent_id for a in healthy]}")


async def demo_deregistration(registry: AgentRegistry):
    """演示注销"""
    print("\n" + "=" * 70)
    print("[5] Agent注销演示")
    print("=" * 70)

    # 注销一个Agent
    print("\n注销 storage_001...")
    result = await registry.deregister("storage_001")
    print(f"  结果: {'✅ 成功' if result else '❌ 失败'}")

    # 显示剩余Agent
    print("\n剩余Agent:")
    for info in registry.list_all_agents():
        print(f"  {info.agent_id}")

    # 尝试注销不存在的Agent
    print("\n尝试注销不存在的Agent:")
    result = await registry.deregister("nonexistent")
    print(f"  结果: {'✅ 成功' if result else '❌ 失败（预期）'}")


async def main():
    """主函数"""
    store_path = "demo_registry_messages"

    # 清理旧数据
    if Path(store_path).exists():
        shutil.rmtree(store_path)

    print("\n" + "=" * 70)
    print("Agent注册中心演示")
    print("=" * 70)

    # 运行演示
    registry = await demo_registration()
    await demo_discovery(registry)
    await demo_communication(registry, store_path)
    await demo_heartbeat()
    await demo_deregistration(registry)

    print("\n" + "=" * 70)
    print("总结")
    print("=" * 70)
    print("""
Agent注册中心功能:

1. 注册管理
   - Agent注册自己的能力和操作
   - 防止重复注册
   - 支持注销

2. 发现服务
   - 通过操作查找Agent
   - 通过能力查找Agent
   - 列出所有/健康Agent

3. 健康检查
   - 心跳机制
   - 超时检测
   - 自动标记离线

4. 通信集成
   - 与HTML通信系统无缝集成
   - 支持点对点消息
   - 支持广播消息

5. 统计信息
   - Agent数量
   - 健康状态
   - 操作索引
""")


if __name__ == "__main__":
    asyncio.run(main())
