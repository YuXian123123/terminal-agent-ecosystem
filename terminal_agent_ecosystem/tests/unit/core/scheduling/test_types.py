"""任务调度系统类型定义测试

测试核心类型：
- TaskPriority: 任务优先级枚举
- TaskStatus: 任务状态枚举
- ScheduledTask: 调度任务数据类
- SchedulerStats: 调度器统计数据类
"""

import pytest
from datetime import datetime


class TestTaskPriority:
    """测试任务优先级枚举"""

    def test_priority_values(self):
        """测试优先级值是递增的整数"""
        from src.core.scheduling.types import TaskPriority

        assert TaskPriority.LOW == 1
        assert TaskPriority.NORMAL == 5
        assert TaskPriority.HIGH == 10
        assert TaskPriority.URGENT == 20

    def test_priority_comparison(self):
        """测试优先级可以比较大小"""
        from src.core.scheduling.types import TaskPriority

        assert TaskPriority.URGENT > TaskPriority.HIGH
        assert TaskPriority.HIGH > TaskPriority.NORMAL
        assert TaskPriority.NORMAL > TaskPriority.LOW

    def test_priority_sorting(self):
        """测试优先级排序"""
        from src.core.scheduling.types import TaskPriority

        priorities = [
            TaskPriority.NORMAL,
            TaskPriority.URGENT,
            TaskPriority.LOW,
            TaskPriority.HIGH
        ]

        sorted_priorities = sorted(priorities, reverse=True)
        assert sorted_priorities == [
            TaskPriority.URGENT,
            TaskPriority.HIGH,
            TaskPriority.NORMAL,
            TaskPriority.LOW
        ]


class TestTaskStatus:
    """测试任务状态枚举"""

    def test_status_values(self):
        """测试状态值"""
        from src.core.scheduling.types import TaskStatus

        assert TaskStatus.PENDING == "pending"
        assert TaskStatus.QUEUED == "queued"
        assert TaskStatus.ANALYZING == "analyzing"
        assert TaskStatus.PLANNING == "planning"
        assert TaskStatus.EXECUTING == "executing"
        assert TaskStatus.COMPLETED == "completed"
        assert TaskStatus.FAILED == "failed"
        assert TaskStatus.CANCELLED == "cancelled"
        assert TaskStatus.TIMEOUT == "timeout"

    def test_status_is_string_enum(self):
        """测试状态是字符串枚举"""
        from src.core.scheduling.types import TaskStatus

        status = TaskStatus.PENDING
        assert isinstance(status.value, str)
        assert isinstance(status, str)


class TestScheduledTask:
    """测试调度任务数据类"""

    def test_create_task_with_defaults(self):
        """测试使用默认值创建任务"""
        from src.core.scheduling.types import ScheduledTask, TaskPriority, TaskStatus

        task = ScheduledTask(task_id="test_001", request="测试任务")

        assert task.task_id == "test_001"
        assert task.request == "测试任务"
        assert task.priority == TaskPriority.NORMAL
        assert task.status == TaskStatus.PENDING
        assert task.parsed_params == {}
        assert task.dependencies == []
        assert task.timeout == 300.0
        assert task.retry_count == 0
        assert task.max_retries == 3
        assert task.error is None
        assert task.warnings == []

    def test_create_task_with_custom_values(self):
        """测试使用自定义值创建任务"""
        from src.core.scheduling.types import ScheduledTask, TaskPriority, TaskStatus

        task = ScheduledTask(
            task_id="test_002",
            request="高优先级任务",
            priority=TaskPriority.HIGH,
            timeout=600.0,
            max_retries=5
        )

        assert task.task_id == "test_002"
        assert task.priority == TaskPriority.HIGH
        assert task.timeout == 600.0
        assert task.max_retries == 5

    def test_task_has_timestamps(self):
        """测试任务有时间戳"""
        from src.core.scheduling.types import ScheduledTask

        task = ScheduledTask(task_id="test_003", request="时间戳测试")

        # created_at 应该有值
        assert task.created_at is not None
        assert isinstance(task.created_at, str)

        # started_at 和 completed_at 初始为 None
        assert task.started_at is None
        assert task.completed_at is None

    def test_task_thinking_agent_fields(self):
        """测试 ThinkingAgent 相关字段"""
        from src.core.scheduling.types import ScheduledTask

        task = ScheduledTask(task_id="test_004", request="思考测试")

        # ThinkingAgent 处理结果字段初始为 None
        assert task.analysis is None
        assert task.thinking_session_id is None
        assert task.execution_plan_id is None
        assert task.coordination_result_id is None
        assert task.final_result is None

    def test_task_can_add_warning(self):
        """测试任务可以添加警告"""
        from src.core.scheduling.types import ScheduledTask

        task = ScheduledTask(task_id="test_005", request="警告测试")
        task.warnings.append("这是一个警告")

        assert len(task.warnings) == 1
        assert "这是一个警告" in task.warnings


class TestSchedulerStats:
    """测试调度器统计数据类"""

    def test_create_stats_with_defaults(self):
        """测试使用默认值创建统计"""
        from src.core.scheduling.types import SchedulerStats

        stats = SchedulerStats()

        assert stats.total_tasks == 0
        assert stats.pending_tasks == 0
        assert stats.running_tasks == 0
        assert stats.completed_tasks == 0
        assert stats.failed_tasks == 0
        assert stats.avg_wait_time == 0.0
        assert stats.avg_execution_time == 0.0

    def test_stats_to_dict(self):
        """测试统计转换为字典"""
        from src.core.scheduling.types import SchedulerStats

        stats = SchedulerStats(
            total_tasks=10,
            completed_tasks=8,
            failed_tasks=2
        )

        result = stats.to_dict()

        assert result["total_tasks"] == 10
        assert result["completed_tasks"] == 8
        assert result["failed_tasks"] == 2
        assert result["success_rate"] == 0.8
        assert "avg_wait_time" in result
        assert "avg_execution_time" in result

    def test_stats_success_rate_zero_when_no_tasks(self):
        """测试没有任务时成功率为 0"""
        from src.core.scheduling.types import SchedulerStats

        stats = SchedulerStats()
        result = stats.to_dict()

        assert result["success_rate"] == 0

    def test_stats_success_rate_calculation(self):
        """测试成功率计算"""
        from src.core.scheduling.types import SchedulerStats

        # 50% 成功率
        stats = SchedulerStats(total_tasks=10, completed_tasks=5)
        result = stats.to_dict()
        assert result["success_rate"] == 0.5

        # 100% 成功率
        stats = SchedulerStats(total_tasks=10, completed_tasks=10)
        result = stats.to_dict()
        assert result["success_rate"] == 1.0
