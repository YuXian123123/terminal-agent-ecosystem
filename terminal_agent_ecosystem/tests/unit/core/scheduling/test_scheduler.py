"""核心调度器测试

测试 TaskScheduler 的核心功能：
- 任务提交
- 任务执行流水线
- 与 ThinkingAgent 集成
"""

import pytest
import asyncio


class TestTaskScheduler:
    """测试核心调度器"""

    def test_create_scheduler(self):
        """测试创建调度器"""
        from src.core.scheduling.scheduler import TaskScheduler

        scheduler = TaskScheduler(registry=None, thinker=None)
        assert scheduler is not None

    def test_submit_string_request(self):
        """测试提交字符串请求"""
        from src.core.scheduling.scheduler import TaskScheduler
        from src.core.scheduling.types import TaskStatus

        scheduler = TaskScheduler(registry=None, thinker=None)

        task = asyncio.run(scheduler.submit("分析 data.csv 文件"))

        assert task.request == "分析 data.csv 文件"
        assert task.status == TaskStatus.QUEUED
        assert task.task_id in scheduler._tasks

    def test_submit_dict_request(self):
        """测试提交字典请求"""
        from src.core.scheduling.scheduler import TaskScheduler
        from src.core.scheduling.types import TaskPriority

        scheduler = TaskScheduler(registry=None, thinker=None)

        task = asyncio.run(scheduler.submit({
            "operation": "analyze",
            "file": "data.csv",
            "priority": "high"
        }))

        assert task.priority == TaskPriority.HIGH
        assert "analyze" in task.request

    def test_get_status(self):
        """测试获取任务状态"""
        from src.core.scheduling.scheduler import TaskScheduler

        scheduler = TaskScheduler(registry=None, thinker=None)
        submitted = asyncio.run(scheduler.submit("测试任务"))

        status = scheduler.get_status(submitted.task_id)

        assert status is not None
        assert status.task_id == submitted.task_id

    def test_get_status_nonexistent(self):
        """测试获取不存在任务的状态"""
        from src.core.scheduling.scheduler import TaskScheduler

        scheduler = TaskScheduler(registry=None, thinker=None)

        status = scheduler.get_status("nonexistent_task")

        assert status is None

    def test_get_stats(self):
        """测试获取调度器统计"""
        from src.core.scheduling.scheduler import TaskScheduler

        scheduler = TaskScheduler(registry=None, thinker=None)

        # 提交一些任务
        asyncio.run(scheduler.submit("任务1"))
        asyncio.run(scheduler.submit("任务2"))

        stats = scheduler.get_stats()

        assert stats.total_tasks == 2
        assert stats.pending_tasks == 2

    def test_shutdown(self):
        """测试关闭调度器"""
        from src.core.scheduling.scheduler import TaskScheduler

        scheduler = TaskScheduler(registry=None, thinker=None)

        asyncio.run(scheduler.shutdown())

        assert scheduler._running is False


class TestTaskSchedulerIntegration:
    """测试调度器集成"""

    def test_execute_simple_task(self):
        """测试执行简单任务（无协调）"""
        from src.core.scheduling.scheduler import TaskScheduler
        from src.core.scheduling.types import TaskStatus
        from unittest.mock import AsyncMock, MagicMock

        # 创建 mock thinker
        mock_thinker = MagicMock()
        mock_thinker.agent_id = "thinker_001"
        mock_thinker.initialize = AsyncMock()

        # 模拟 analyze 操作返回
        from src.core.types import TaskResult
        mock_thinker.process_task = AsyncMock(return_value=TaskResult(
            task_id="analyze_001",
            agent_id="thinker_001",
            success=True,
            statistics={"type": "analysis"}
        ))

        # 模拟 think 操作返回
        from src.core.thinking.types import ThinkingSession, ThinkingMode
        mock_session = ThinkingSession(
            session_id="session_001",
            problem="测试",
            context={},
            thinking_mode=ThinkingMode.ANALYTICAL
        )
        mock_session.plans = []  # 简单任务，无计划
        mock_session.conclusion = "分析完成"
        mock_thinker.think = AsyncMock(return_value=mock_session)

        scheduler = TaskScheduler(registry=None, thinker=mock_thinker)

        # 提交并执行任务
        task = asyncio.run(scheduler.submit("测试任务"))
        result = asyncio.run(scheduler.execute(task.task_id))

        assert result.success is True
        assert task.status == TaskStatus.COMPLETED
