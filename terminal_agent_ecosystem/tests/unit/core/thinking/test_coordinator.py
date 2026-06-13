"""协调引擎测试

测试Agent协调功能。
"""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch

from src.core.thinking.coordinator import (
    Coordinator,
    TaskDecomposer,
    ExecutionMonitor,
    ResultMerger,
)
from src.core.thinking.types import (
    CoordinationStrategy,
    SubTaskAssignment,
    CoordinationResult,
    Step,
    Plan,
)


class MockRegistry:
    """模拟注册中心"""

    def __init__(self):
        self.agents = {}

    def add_agent(self, agent_id: str, operations: list):
        from dataclasses import dataclass
        @dataclass
        class MockInfo:
            agent_id: str
            operations: set
            state: str = "idle"
        self.agents[agent_id] = MockInfo(agent_id, set(operations))

    def find_agents_by_operation(self, operation: str):
        return [a for a in self.agents.values() if operation in a.operations]

    def get_agent_instance(self, agent_id: str):
        return None


class MockCommunicator:
    """模拟通信器"""

    def __init__(self):
        self.sent_messages = []
        self.responses = {}

    async def send(self, receiver, message_type, payload, **kwargs):
        self.sent_messages.append({
            "receiver": receiver,
            "type": message_type,
            "payload": payload
        })
        # 返回模拟响应
        if receiver in self.responses:
            return self.responses[receiver]
        return {"success": True, "result": f"Processed by {receiver}"}

    async def receive(self):
        return []

    def set_response(self, agent_id: str, response: dict):
        self.responses[agent_id] = response


class TestTaskDecomposer:
    """测试任务分解器"""

    def test_decompose_data_processing_task(self):
        """测试分解数据处理任务"""
        decomposer = TaskDecomposer()

        task = {
            "type": "process_data",
            "file": "data.csv",
            "operations": ["clean", "analyze"]
        }

        subtasks = decomposer.decompose(task)

        assert len(subtasks) >= 1
        assert all("operation" in st for st in subtasks)

    def test_decompose_simple_task(self):
        """测试分解简单任务"""
        decomposer = TaskDecomposer()

        task = {
            "type": "simple_read",
            "file": "test.csv"
        }

        subtasks = decomposer.decompose(task)

        # 简单任务可能只有一个子任务
        assert isinstance(subtasks, list)


class TestExecutionMonitor:
    """测试执行监控器"""

    @pytest.mark.asyncio
    async def test_monitor_single_task(self):
        """测试监控单个任务"""
        monitor = ExecutionMonitor()
        communicator = MockCommunicator()

        assignment = SubTaskAssignment(
            subtask_id="sub_001",
            agent_id="reader_001",
            operation="read",
            parameters={"file": "test.csv"},
            dependencies=[],
            status="assigned"
        )

        result = await monitor.execute_subtask(assignment, communicator)

        assert result is not None
        assert "success" in result or "error" in result

    @pytest.mark.asyncio
    async def test_monitor_with_timeout(self):
        """测试超时处理"""
        monitor = ExecutionMonitor(timeout=0.1)
        communicator = MockCommunicator()

        assignment = SubTaskAssignment(
            subtask_id="sub_002",
            agent_id="slow_agent",
            operation="process",
            parameters={},
            dependencies=[],
            status="assigned"
        )

        result = await monitor.execute_subtask(assignment, communicator)

        # 即使快速执行也应该返回结果
        assert result is not None


class TestResultMerger:
    """测试结果整合器"""

    def test_merge_successful_results(self):
        """测试合并成功的结果"""
        merger = ResultMerger()

        results = {
            "reader": {
                "success": True,
                "data": {"rows": 100, "columns": 5},
                "agent_id": "reader_001"
            },
            "cleaner": {
                "success": True,
                "data": {"cleaned_rows": 95},
                "agent_id": "cleaner_001"
            }
        }

        merged = merger.merge(results)

        assert merged["success"] is True
        assert "subtask_results" in merged

    def test_merge_with_failure(self):
        """测试包含失败的合并"""
        merger = ResultMerger()

        results = {
            "reader": {
                "success": True,
                "data": {"rows": 100},
                "agent_id": "reader_001"
            },
            "cleaner": {
                "success": False,
                "error": "Encoding error",
                "agent_id": "cleaner_001"
            }
        }

        merged = merger.merge(results)

        # 有失败时整体可能失败
        assert "success" in merged
        assert merged["success"] is False


class TestCoordinator:
    """测试协调器主类"""

    def test_create_coordinator(self):
        """测试创建协调器"""
        registry = MockRegistry()
        communicator = MockCommunicator()

        coordinator = Coordinator(registry, communicator)

        assert coordinator.registry is not None
        assert coordinator.communicator is not None

    @pytest.mark.asyncio
    async def test_coordinate_simple_task(self):
        """测试协调简单任务"""
        registry = MockRegistry()
        registry.add_agent("reader_001", ["read", "parse"])

        communicator = MockCommunicator()

        coordinator = Coordinator(registry, communicator)

        task = {
            "type": "read_data",
            "file": "test.csv",
            "operation": "read"
        }

        result = await coordinator.coordinate_task(task)

        assert result is not None
        assert hasattr(result, "success")

    @pytest.mark.asyncio
    async def test_find_best_agent(self):
        """测试找最佳Agent"""
        registry = MockRegistry()
        registry.add_agent("reader_001", ["read", "parse"])
        registry.add_agent("reader_002", ["read", "write"])

        communicator = MockCommunicator()
        coordinator = Coordinator(registry, communicator)

        agent = coordinator.find_best_agent("read")

        assert agent is not None
        assert agent.agent_id in ["reader_001", "reader_002"]

    @pytest.mark.asyncio
    async def test_find_best_agent_no_match(self):
        """测试没有匹配的Agent"""
        registry = MockRegistry()
        registry.add_agent("reader_001", ["read"])

        communicator = MockCommunicator()
        coordinator = Coordinator(registry, communicator)

        agent = coordinator.find_best_agent("nonexistent_operation")

        assert agent is None


class TestCoordinationStrategies:
    """测试协调策略"""

    @pytest.mark.asyncio
    async def test_sequential_execution(self):
        """测试顺序执行策略"""
        registry = MockRegistry()
        registry.add_agent("agent_1", ["step1"])
        registry.add_agent("agent_2", ["step2"])

        communicator = MockCommunicator()
        coordinator = Coordinator(registry, communicator)

        steps = [
            Step(step_id="s1", description="Step 1", agent_type="agent_1",
                 operation="step1", parameters={}),
            Step(step_id="s2", description="Step 2", agent_type="agent_2",
                 operation="step2", parameters={}),
        ]

        plan = Plan(
            plan_id="p1",
            goal="Sequential test",
            steps=steps,
            dependencies={"s2": ["s1"]},
            strategy=CoordinationStrategy.SEQUENTIAL
        )

        result = await coordinator.execute_plan(plan)

        assert result is not None

    @pytest.mark.asyncio
    async def test_parallel_execution(self):
        """测试并行执行策略"""
        registry = MockRegistry()
        registry.add_agent("agent_1", ["task1"])
        registry.add_agent("agent_2", ["task2"])

        communicator = MockCommunicator()
        coordinator = Coordinator(registry, communicator)

        steps = [
            Step(step_id="s1", description="Task 1", agent_type="agent_1",
                 operation="task1", parameters={}),
            Step(step_id="s2", description="Task 2", agent_type="agent_2",
                 operation="task2", parameters={}),
        ]

        plan = Plan(
            plan_id="p1",
            goal="Parallel test",
            steps=steps,
            dependencies={},  # 无依赖，可并行
            strategy=CoordinationStrategy.PARALLEL
        )

        result = await coordinator.execute_plan(plan)

        assert result is not None
