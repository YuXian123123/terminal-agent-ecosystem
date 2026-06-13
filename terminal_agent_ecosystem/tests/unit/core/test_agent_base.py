"""单元测试 - 智能体基类

测试专家智能体基类的功能。
"""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock

from src.core.agent_base import ExpertAgent
from src.core.types import Task, TaskResult, AgentCapability, AgentState, FileFormat


class TestExpertAgent(ExpertAgent):
    """测试用的专家智能体"""

    async def initialize(self) -> None:
        await super().initialize()

    async def process_task(self, task: Task) -> TaskResult:
        # 模拟处理任务
        await asyncio.sleep(0.01)  # 模拟处理时间
        return TaskResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            success=True,
            statistics={"processed": True},
        )

    async def get_capabilities(self) -> list[AgentCapability]:
        return [
            AgentCapability(
                name="测试能力",
                description="测试智能体能力",
                input_formats=[FileFormat.CSV, FileFormat.JSON],
                output_formats=[FileFormat.CSV],
                supported_operations=["process_test"],
            )
        ]


class TestAgentBase:
    """测试智能体基类"""

    @pytest.fixture
    def test_agent(self):
        """创建测试智能体实例"""
        return TestExpertAgent(name="测试智能体")

    @pytest.mark.asyncio
    async def test_agent_initialization(self, test_agent):
        """测试智能体初始化"""
        assert test_agent.name == "测试智能体"
        assert test_agent.state == AgentState.IDLE
        assert test_agent._initialized is False

        # 初始化智能体
        await test_agent.initialize()
        assert test_agent._initialized is True
        assert len(test_agent.capabilities) == 1

    @pytest.mark.asyncio
    async def test_agent_capabilities(self, test_agent):
        """测试智能体能力"""
        await test_agent.initialize()
        capabilities = test_agent.capabilities

        assert len(capabilities) == 1
        capability = capabilities[0]
        assert capability.name == "测试能力"
        assert capability.description == "测试智能体能力"
        assert FileFormat.CSV in capability.input_formats
        assert FileFormat.CSV in capability.output_formats
        assert "process_test" in capability.supported_operations

    @pytest.mark.asyncio
    async def test_task_validation(self, test_agent):
        """测试任务验证"""
        await test_agent.initialize()

        # 有效任务
        valid_task = Task(
            task_id="test_task_001",
            agent_id=test_agent.agent_id,
            operation="process_test",
            parameters={"data": "test"},
        )

        error = test_agent._validate_task(valid_task)
        assert error is None

        # 无效任务 - 缺少任务ID
        invalid_task1 = Task(
            task_id="",
            agent_id=test_agent.agent_id,
            operation="process_test",
        )
        error1 = test_agent._validate_task(invalid_task1)
        assert "任务ID不能为空" in error1

        # 无效任务 - 不支持的操作
        invalid_task2 = Task(
            task_id="test_task_002",
            agent_id=test_agent.agent_id,
            operation="unsupported_operation",
        )
        error2 = test_agent._validate_task(invalid_task2)
        assert "不支持操作" in error2

    @pytest.mark.asyncio
    async def test_execute_task_success(self, test_agent):
        """测试成功执行任务"""
        await test_agent.initialize()

        task = Task(
            task_id="test_task_001",
            agent_id=test_agent.agent_id,
            operation="process_test",
            parameters={"data": "test"},
        )

        result = await test_agent.execute_task(task)

        assert result.success is True
        assert result.task_id == task.task_id
        assert result.agent_id == test_agent.agent_id
        assert result.processing_time > 0
        assert "processed" in result.statistics

        # 检查统计信息更新
        assert test_agent.stats["tasks_processed"] == 1
        assert test_agent.stats["tasks_succeeded"] == 1
        assert test_agent.stats["tasks_failed"] == 0

    @pytest.mark.asyncio
    async def test_execute_task_validation_error(self, test_agent):
        """测试任务验证错误"""
        await test_agent.initialize()

        # 无效任务
        task = Task(
            task_id="",
            agent_id=test_agent.agent_id,
            operation="process_test",
        )

        result = await test_agent.execute_task(task)

        assert result.success is False
        assert "任务验证失败" in result.error
        assert test_agent.stats["tasks_processed"] == 0

    @pytest.mark.asyncio
    async def test_execute_task_agent_error_state(self, test_agent):
        """测试智能体错误状态"""
        await test_agent.initialize()
        test_agent.state = AgentState.ERROR

        task = Task(
            task_id="test_task_001",
            agent_id=test_agent.agent_id,
            operation="process_test",
        )

        result = await test_agent.execute_task(task)

        assert result.success is False
        assert "智能体处于错误状态" in result.error

    @pytest.mark.asyncio
    async def test_execute_task_agent_processing_state(self, test_agent):
        """测试智能体正在处理状态"""
        await test_agent.initialize()
        test_agent.state = AgentState.PROCESSING

        task = Task(
            task_id="test_task_001",
            agent_id=test_agent.agent_id,
            operation="process_test",
        )

        result = await test_agent.execute_task(task)

        assert result.success is False
        assert "正在处理其他任务" in result.error

    @pytest.mark.asyncio
    async def test_health_check(self, test_agent):
        """测试健康检查"""
        await test_agent.initialize()

        health_info = await test_agent.health_check()

        assert health_info["agent_id"] == test_agent.agent_id
        assert health_info["name"] == test_agent.name
        assert health_info["state"] == test_agent.state
        assert health_info["healthy"] is True
        assert health_info["initialized"] is True
        assert "stats" in health_info
        assert health_info["last_active"] is None

    @pytest.mark.asyncio
    async def test_agent_info(self, test_agent):
        """测试获取智能体信息"""
        await test_agent.initialize()

        info = test_agent.get_info()

        assert info["agent_id"] == test_agent.agent_id
        assert info["name"] == test_agent.name
        assert info["state"] == test_agent.state
        assert info["created_at"] == test_agent.created_at
        assert info["initialized"] is True
        assert len(info["capabilities"]) == 1

    def test_agent_string_representation(self, test_agent):
        """测试智能体字符串表示"""
        str_repr = str(test_agent)
        assert test_agent.name in str_repr
        assert test_agent.agent_id in str_repr
        assert "AgentState.IDLE" in str_repr or "idle" in str_repr

        repr_repr = repr(test_agent)
        assert test_agent.__class__.__name__ in repr_repr
        assert test_agent.agent_id in repr_repr


class TestAgentStats:
    """测试智能体统计信息"""

    @pytest.mark.asyncio
    async def test_stats_update(self):
        """测试统计信息更新"""
        agent = TestExpertAgent()

        # 创建模拟任务
        task = Task(
            task_id="test_task_001",
            agent_id=agent.agent_id,
            operation="process_test",
        )

        # 执行多个任务
        results = []
        for i in range(3):
            task.task_id = f"test_task_{i:03d}"
            result = await agent.execute_task(task)
            results.append(result)

        # 检查统计信息
        assert agent.stats["tasks_processed"] == 3
        assert agent.stats["tasks_succeeded"] == 3
        assert agent.stats["tasks_failed"] == 0
        assert agent.stats["total_processing_time"] > 0
        assert agent.stats["avg_processing_time"] > 0

    @pytest.mark.asyncio
    async def test_stats_with_failed_tasks(self):
        """测试包含失败任务的统计信息"""
        agent = TestExpertAgent()

        # 覆盖process_task使其失败
        async def failing_process(task: Task) -> TaskResult:
            return TaskResult(
                task_id=task.task_id,
                agent_id=agent.agent_id,
                success=False,
                error="模拟失败",
            )

        agent.process_task = failing_process

        # 执行任务
        task = Task(
            task_id="test_task_001",
            agent_id=agent.agent_id,
            operation="process_test",
        )

        result = await agent.execute_task(task)

        # 检查统计信息
        assert result.success is False
        assert agent.stats["tasks_processed"] == 1
        assert agent.stats["tasks_succeeded"] == 0
        assert agent.stats["tasks_failed"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])