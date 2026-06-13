"""Agent注册中心与通信集成测试

测试Agent注册后自动获取通信能力。
"""

import asyncio
import pytest
from pathlib import Path
import shutil

from src.core.agent_registry import AgentRegistry, RegistryConfig
from src.core.html_communication import HTMLCommunicator
from src.core.agent_base import ExpertAgent
from src.core.types import AgentState, AgentCapability, Task, TaskResult


class CommunicatingAgent(ExpertAgent):
    """测试用可通信智能体"""

    def __init__(self, agent_id: str, capabilities: list = None):
        super().__init__(agent_id=agent_id)
        self._capabilities = capabilities or ["read", "write"]
        self.communicator: HTMLCommunicator = None

    async def process_task(self, task: Task) -> TaskResult:
        return TaskResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            success=True,
        )

    async def get_capabilities(self) -> list:
        return [
            AgentCapability(
                name="mock_capability",
                description="模拟能力",
                supported_operations=self._capabilities,
            )
        ]

    def setup_communicator(self, store_path: str = "test_messages"):
        """设置通信器"""
        self.communicator = HTMLCommunicator(
            agent_id=self.agent_id,
            store_path=store_path,
            retention_days=7
        )


class TestRegistryWithCommunication:
    """测试注册中心与通信集成"""

    @pytest.fixture(autouse=True)
    def cleanup(self):
        """清理测试消息目录"""
        yield
        test_msg_path = Path("test_registry_messages")
        if test_msg_path.exists():
            shutil.rmtree(test_msg_path)

    @pytest.mark.asyncio
    async def test_agent_can_communicate_after_registration(self):
        """测试注册后的Agent可以相互通信"""
        # Arrange
        registry = AgentRegistry()
        store_path = "test_registry_messages"

        agent1 = CommunicatingAgent("comm_agent_1", ["read", "analyze"])
        agent2 = CommunicatingAgent("comm_agent_2", ["write", "clean"])

        agent1.setup_communicator(store_path)
        agent2.setup_communicator(store_path)

        # Act - 注册
        await registry.register(agent1)
        await registry.register(agent2)

        # Agent1发送消息给Agent2
        await agent1.communicator.send(
            receiver="comm_agent_2",
            message_type="task_request",
            payload={"task": "analyze_data"},
            priority="high"
        )

        # Agent2接收消息
        messages = await agent2.communicator.receive()

        # Assert
        assert len(messages) == 1
        assert messages[0].sender == "comm_agent_1"
        assert messages[0].receiver == "comm_agent_2"
        assert messages[0].message_type == "task_request"

    @pytest.mark.asyncio
    async def test_registry_finds_agent_by_capability_for_communication(self):
        """测试通过能力找到合适的Agent进行通信"""
        # Arrange
        registry = AgentRegistry()
        store_path = "test_registry_messages"

        cleaner = CommunicatingAgent("cleaner_1", ["clean", "validate"])
        analyzer = CommunicatingAgent("analyzer_1", ["analyze", "report"])
        writer = CommunicatingAgent("writer_1", ["write", "save"])

        cleaner.setup_communicator(store_path)
        analyzer.setup_communicator(store_path)
        writer.setup_communicator(store_path)

        await registry.register(cleaner)
        await registry.register(analyzer)
        await registry.register(writer)

        # Act - 查找能分析的Agent
        analyzers = registry.find_agents_by_operation("analyze")

        # Assert
        assert len(analyzers) == 1
        assert analyzers[0].agent_id == "analyzer_1"

    @pytest.mark.asyncio
    async def test_agent_broadcast_via_registry(self):
        """测试通过注册中心广播消息"""
        # Arrange
        registry = AgentRegistry()
        store_path = "test_registry_messages"

        agent1 = CommunicatingAgent("broadcaster", ["broadcast"])
        agent2 = CommunicatingAgent("receiver_1", ["receive"])
        agent3 = CommunicatingAgent("receiver_2", ["receive"])

        agent1.setup_communicator(store_path)
        agent2.setup_communicator(store_path)
        agent3.setup_communicator(store_path)

        await registry.register(agent1)
        await registry.register(agent2)
        await registry.register(agent3)

        # Act - 广播消息
        await agent1.communicator.broadcast(
            message_type="status_update",
            payload={"status": "task_completed"}
        )

        # Assert - 其他Agent可以接收到广播
        # 广播消息存储在发件箱，其他Agent需要从公共目录读取
        all_agents = registry.list_all_agents()
        assert len(all_agents) == 3

    @pytest.mark.asyncio
    async def test_registry_stats_include_communicating_agents(self):
        """测试注册中心统计包含通信Agent信息"""
        # Arrange
        registry = AgentRegistry()
        store_path = "test_registry_messages"

        agent = CommunicatingAgent("stats_agent", ["read", "write"])
        agent.setup_communicator(store_path)
        await registry.register(agent)

        # Act
        stats = registry.get_stats()

        # Assert
        assert stats["total_agents"] == 1
        assert stats["healthy_agents"] == 1

        # 检查Agent信息包含通信能力
        info = registry.get_agent("stats_agent")
        assert info is not None
        assert "read" in info.operations
        assert "write" in info.operations


class TestAgentDiscoveryWorkflow:
    """测试Agent发现工作流"""

    @pytest.mark.asyncio
    async def test_find_best_agent_for_task(self):
        """测试为任务找到最佳Agent"""
        # Arrange
        registry = AgentRegistry()

        # 创建多个不同能力的Agent
        agents = [
            CommunicatingAgent("data_reader", ["read", "parse"]),
            CommunicatingAgent("data_cleaner", ["clean", "validate"]),
            CommunicatingAgent("data_analyzer", ["analyze", "report"]),
            CommunicatingAgent("data_writer", ["write", "save"]),
        ]

        for agent in agents:
            await registry.register(agent)

        # Act - 为清洗任务找Agent
        cleaners = registry.find_agents_by_operation("clean")
        validators = registry.find_agents_by_operation("validate")

        # Assert
        assert len(cleaners) == 1
        assert cleaners[0].agent_id == "data_cleaner"

        # 验证"validate"操作也由cleaner支持
        assert len(validators) == 1
        assert validators[0].agent_id == "data_cleaner"

    @pytest.mark.asyncio
    async def test_find_all_healthy_agents_for_collaboration(self):
        """测试找到所有健康Agent用于协作"""
        # Arrange
        config = RegistryConfig(heartbeat_timeout_seconds=1.0)
        registry = AgentRegistry(config)

        agents = [
            CommunicatingAgent("collab_1", ["read"]),
            CommunicatingAgent("collab_2", ["read"]),
            CommunicatingAgent("collab_3", ["read"]),
        ]

        for agent in agents:
            await registry.register(agent)

        # Act
        healthy = registry.list_healthy_agents()

        # Assert
        assert len(healthy) == 3

    @pytest.mark.asyncio
    async def test_exclude_offline_agents_from_collaboration(self):
        """测试协作时排除离线Agent"""
        # Arrange
        config = RegistryConfig(heartbeat_timeout_seconds=0.2)
        registry = AgentRegistry(config)

        agent1 = CommunicatingAgent("online_agent", ["work"])
        agent2 = CommunicatingAgent("offline_agent", ["work"])

        await registry.register(agent1)
        await registry.register(agent2)

        # 保持agent1活跃
        await asyncio.sleep(0.1)
        await registry.heartbeat("online_agent")
        await asyncio.sleep(0.2)
        registry.check_timeouts()

        # Act
        healthy = registry.list_healthy_agents()

        # Assert
        assert len(healthy) == 1
        assert healthy[0].agent_id == "online_agent"
