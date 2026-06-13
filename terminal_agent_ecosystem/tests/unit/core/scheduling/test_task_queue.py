"""任务队列测试

测试 TaskQueue 的核心功能：
- 入队/出队操作
- 优先级排序
- 任务状态管理
"""

import pytest
import asyncio


class TestTaskQueue:
    """测试任务队列"""

    def test_create_queue(self):
        """测试创建队列"""
        from src.core.scheduling.task_queue import TaskQueue

        queue = TaskQueue()
        assert queue is not None
        assert queue.get_pending_count() == 0

    def test_enqueue_task(self):
        """测试入队操作"""
        from src.core.scheduling.task_queue import TaskQueue
        from src.core.scheduling.types import ScheduledTask, TaskStatus

        queue = TaskQueue()
        task = ScheduledTask(task_id="test_001", request="测试任务")

        # 同步运行异步方法
        asyncio.run(queue.enqueue(task))

        assert queue.get_pending_count() == 1
        stored_task = queue.get_task("test_001")
        assert stored_task is not None
        assert stored_task.task_id == "test_001"

    def test_dequeue_task(self):
        """测试出队操作"""
        from src.core.scheduling.task_queue import TaskQueue
        from src.core.scheduling.types import ScheduledTask, TaskStatus

        queue = TaskQueue()
        task = ScheduledTask(task_id="test_002", request="测试任务")

        asyncio.run(queue.enqueue(task))
        dequeued = asyncio.run(queue.dequeue())

        assert dequeued is not None
        assert dequeued.task_id == "test_002"
        assert queue.get_pending_count() == 0

    def test_dequeue_empty_queue(self):
        """测试空队列出队"""
        from src.core.scheduling.task_queue import TaskQueue

        queue = TaskQueue()
        result = asyncio.run(queue.dequeue())
        assert result is None

    def test_priority_ordering(self):
        """测试优先级排序 - 高优先级先出队"""
        from src.core.scheduling.task_queue import TaskQueue
        from src.core.scheduling.types import ScheduledTask, TaskPriority

        queue = TaskQueue()

        # 按随机顺序添加不同优先级的任务
        low_task = ScheduledTask(
            task_id="low_001",
            request="低优先级任务",
            priority=TaskPriority.LOW
        )
        high_task = ScheduledTask(
            task_id="high_001",
            request="高优先级任务",
            priority=TaskPriority.HIGH
        )
        normal_task = ScheduledTask(
            task_id="normal_001",
            request="普通优先级任务",
            priority=TaskPriority.NORMAL
        )
        urgent_task = ScheduledTask(
            task_id="urgent_001",
            request="紧急任务",
            priority=TaskPriority.URGENT
        )

        asyncio.run(queue.enqueue(low_task))
        asyncio.run(queue.enqueue(high_task))
        asyncio.run(queue.enqueue(normal_task))
        asyncio.run(queue.enqueue(urgent_task))

        # 应该按优先级从高到低出队
        first = asyncio.run(queue.dequeue())
        assert first.task_id == "urgent_001"

        second = asyncio.run(queue.dequeue())
        assert second.task_id == "high_001"

        third = asyncio.run(queue.dequeue())
        assert third.task_id == "normal_001"

        fourth = asyncio.run(queue.dequeue())
        assert fourth.task_id == "low_001"

    def test_get_all_tasks(self):
        """测试获取所有任务"""
        from src.core.scheduling.task_queue import TaskQueue
        from src.core.scheduling.types import ScheduledTask

        queue = TaskQueue()

        task1 = ScheduledTask(task_id="task_001", request="任务1")
        task2 = ScheduledTask(task_id="task_002", request="任务2")

        asyncio.run(queue.enqueue(task1))
        asyncio.run(queue.enqueue(task2))

        all_tasks = queue.get_all_tasks()
        assert len(all_tasks) == 2
        task_ids = {t.task_id for t in all_tasks}
        assert "task_001" in task_ids
        assert "task_002" in task_ids

    def test_task_status_changes_on_enqueue(self):
        """测试入队后状态变为 QUEUED"""
        from src.core.scheduling.task_queue import TaskQueue
        from src.core.scheduling.types import ScheduledTask, TaskStatus

        queue = TaskQueue()
        task = ScheduledTask(task_id="test_003", request="测试任务")

        asyncio.run(queue.enqueue(task))
        stored = queue.get_task("test_003")

        assert stored.status == TaskStatus.QUEUED
