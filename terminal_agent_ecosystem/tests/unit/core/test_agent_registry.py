"""Agent注册中心测试

测试Agent的注册、发现、健康检查等功能。
"""

import asyncio
import pytest
from datetime import datetime, timedelta
from typing import List

from src.core.agent_registry import (
    AgentRegistry,
    AgentInfo,
    RegistryConfig,
)
from src.core.agent_base import ExpertAgent
from src.core.types import AgentState, AgentCapability, Task, TaskResult


class MockAgent(ExpertAgent):
    """测试用模拟智能体"""

    def __init__(self, agent_id: str, capabilities: List[str] = None):
        super().__init__(agent_id=agent_id)
        self._capabilities = capabilities or ["read", "write"]

    async def process_task(self, task: Task) -> TaskResult:
        return TaskResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            success=True,
        )

    async def get_capabilities(self) -> List[AgentCapability]:
        return [
            AgentCapability(
                name="mock_capability",
                description="模拟能力",
                supported_operations=self._capabilities,
            )
        ]


class TestAgentRegistration:
    """测试Agent注册功能"""

    @pytest.mark.asyncio
    async def test_register_agent_successfully(self):
        """测试成功注册Agent"""
        # Arrange
        registry = AgentRegistry()
        agent = MockAgent("agent_001", ["read", "write"])

        # Act
        result = await registry.register(agent)

        # Assert
        assert result is True
        info = registry.get_agent("agent_001")
        assert info is not None
        assert info.agent_id == "agent_001"
        assert info.state == AgentState.IDLE

    @pytest.mark.asyncio
    async def test_register_duplicate_agent_fails(self):
        """测试注册重复的Agent会失败"""
        # Arrange
        registry = AgentRegistry()
        agent1 = MockAgent("agent_001")
        agent2 = MockAgent("agent_001")

        # Act
        result1 = await registry.register(agent1)
        result2 = await registry.register(agent2)

        # Assert
        assert result1 is True
        assert result2 is False

    @pytest.mark.asyncio
    async def test_deregister_agent_successfully(self):
        """测试成功注销Agent"""
        # Arrange
        registry = AgentRegistry()
        agent = MockAgent("agent_001")
        await registry.register(agent)

        # Act
        result = await registry.deregister("agent_001")

        # Assert
        assert result is True
        assert registry.get_agent("agent_001") is None

    @pytest.mark.asyncio
    async def test_deregister_nonexistent_agent_fails(self):
        """测试注销不存在的Agent会失败"""
        # Arrange
        registry = AgentRegistry()

        # Act
        result = await registry.deregister("nonexistent")

        # Assert
        assert result is False


class TestAgentDiscovery:
    """测试Agent发现功能"""

    @pytest.mark.asyncio
    async def test_find_agent_by_id(self):
        """测试通过ID查找Agent"""
        # Arrange
        registry = AgentRegistry()
        agent = MockAgent("agent_001", ["read", "analyze"])
        await registry.register(agent)

        # Act
        info = registry.get_agent("agent_001")

        # Assert
        assert info is not None
        assert info.agent_id == "agent_001"
        assert "read" in info.operations

    @pytest.mark.asyncio
    async def test_find_agents_by_capability(self):
        """测试通过能力查找Agent"""
        # Arrange
        registry = AgentRegistry()
        agent1 = MockAgent("agent_001", ["read", "write"])
        agent2 = MockAgent("agent_002", ["read", "analyze"])
        agent3 = MockAgent("agent_003", ["delete", "update"])

        await registry.register(agent1)
        await registry.register(agent2)
        await registry.register(agent3)

        # Act
        readers = registry.find_agents_by_operation("read")

        # Assert
        assert len(readers) == 2
        agent_ids = [a.agent_id for a in readers]
        assert "agent_001" in agent_ids
        assert "agent_002" in agent_ids
        assert "agent_003" not in agent_ids

    @pytest.mark.asyncio
    async def test_find_agents_by_operation_returns_empty_when_none_match(self):
        """测试没有匹配的Agent时返回空列表"""
        # Arrange
        registry = AgentRegistry()
        agent = MockAgent("agent_001", ["read", "write"])
        await registry.register(agent)

        # Act
        agents = registry.find_agents_by_operation("nonexistent_operation")

        # Assert
        assert agents == []

    @pytest.mark.asyncio
    async def test_list_all_agents(self):
        """测试列出所有Agent"""
        # Arrange
        registry = AgentRegistry()
        agent1 = MockAgent("agent_001")
        agent2 = MockAgent("agent_002")
        await registry.register(agent1)
        await registry.register(agent2)

        # Act
        agents = registry.list_all_agents()

        # Assert
        assert len(agents) == 2
        agent_ids = [a.agent_id for a in agents]
        assert "agent_001" in agent_ids
        assert "agent_002" in agent_ids


class TestAgentHealthCheck:
    """测试Agent健康检查功能"""

    @pytest.mark.asyncio
    async def test_health_check_registered_agent(self):
        """测试检查已注册Agent的健康状态"""
        # Arrange
        registry = AgentRegistry()
        agent = MockAgent("agent_001")
        await registry.register(agent)

        # Act
        health = await registry.health_check("agent_001")

        # Assert
        assert health["healthy"] is True
        assert health["agent_id"] == "agent_001"

    @pytest.mark.asyncio
    async def test_health_check_nonexistent_agent(self):
        """测试检查不存在Agent的健康状态"""
        # Arrange
        registry = AgentRegistry()

        # Act
        health = await registry.health_check("nonexistent")

        # Assert
        assert health["healthy"] is False
        assert "error" in health


class TestAgentHeartbeat:
    """测试Agent心跳功能"""

    @pytest.mark.asyncio
    async def test_heartbeat_updates_last_active(self):
        """测试心跳更新最后活跃时间"""
        # Arrange
        registry = AgentRegistry()
        agent = MockAgent("agent_001")
        await registry.register(agent)

        before = registry.get_agent("agent_001").last_heartbeat

        # Act
        await asyncio.sleep(0.1)  # 确保时间有差异
        result = await registry.heartbeat("agent_001")

        # Assert
        assert result is True
        after = registry.get_agent("agent_001").last_heartbeat
        assert after > before

    @pytest.mark.asyncio
    async def test_heartbeat_nonexistent_agent_fails(self):
        """测试不存在Agent的心跳失败"""
        # Arrange
        registry = AgentRegistry()

        # Act
        result = await registry.heartbeat("nonexistent")

        # Assert
        assert result is False


class TestAgentAutoExpire:
    """测试Agent自动过期功能"""

    @pytest.mark.asyncio
    async def test_agent_marked_offline_after_timeout(self):
        """测试超时未心跳的Agent被标记为离线"""
        # Arrange
        config = RegistryConfig(heartbeat_timeout_seconds=0.1)
        registry = AgentRegistry(config)
        agent = MockAgent("agent_001")
        await registry.register(agent)

        # Act - 等待超时
        await asyncio.sleep(0.2)
        registry.check_timeouts()

        # Assert
        info = registry.get_agent("agent_001")
        assert info.state == AgentState.OFFLINE

    @pytest.mark.asyncio
    async def test_healthy_agent_not_marked_offline(self):
        """测试活跃的Agent不会被标记为离线"""
        # Arrange
        config = RegistryConfig(heartbeat_timeout_seconds=1.0)
        registry = AgentRegistry(config)
        agent = MockAgent("agent_001")
        await registry.register(agent)

        # Act - 持续发送心跳
        await asyncio.sleep(0.05)
        await registry.heartbeat("agent_001")
        registry.check_timeouts()

        # Assert
        info = registry.get_agent("agent_001")
        assert info.state == AgentState.IDLE

    @pytest.mark.asyncio
    async def test_list_healthy_agents_excludes_offline(self):
        """测试列出健康Agent排除离线Agent"""
        # Arrange
        config = RegistryConfig(heartbeat_timeout_seconds=0.2)  # 增加超时时间
        registry = AgentRegistry(config)
        agent1 = MockAgent("agent_001")
        agent2 = MockAgent("agent_002")
        await registry.register(agent1)
        await registry.register(agent2)

        # 等待后给agent2发送心跳
        await asyncio.sleep(0.15)
        await registry.heartbeat("agent_002")  # agent2保持活跃
        # 再等待足够时间让agent1超时（但不能让agent2也超时）
        await asyncio.sleep(0.1)
        registry.check_timeouts()

        # Act
        healthy = registry.list_healthy_agents()

        # Assert
        assert len(healthy) == 1
        assert healthy[0].agent_id == "agent_002"


class TestRegistryStats:
    """测试注册中心统计功能"""

    @pytest.mark.asyncio
    async def test_registry_stats(self):
        """测试获取注册中心统计信息"""
        # Arrange
        registry = AgentRegistry()
        agent1 = MockAgent("agent_001")
        agent2 = MockAgent("agent_002")
        await registry.register(agent1)
        await registry.register(agent2)

        # Act
        stats = registry.get_stats()

        # Assert
        assert stats["total_agents"] == 2
        assert stats["healthy_agents"] == 2
        assert stats["offline_agents"] == 0
