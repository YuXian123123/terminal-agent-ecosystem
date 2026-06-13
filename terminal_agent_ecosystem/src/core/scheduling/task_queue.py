"""任务队列模块

提供优先级任务队列管理功能。
"""

import asyncio
from typing import Dict, List, Optional

from .types import TaskPriority, TaskStatus, ScheduledTask


class TaskQueue:
    """优先级任务队列

    支持按优先级出队的高优先级优先队列。
    """

    def __init__(self):
        """初始化任务队列"""
        # 为每个优先级创建一个队列
        self._queues: Dict[TaskPriority, asyncio.Queue] = {
            p: asyncio.Queue() for p in TaskPriority
        }
        self._tasks: Dict[str, ScheduledTask] = {}
        self._lock = asyncio.Lock()

    async def enqueue(self, task: ScheduledTask) -> None:
        """
        入队操作

        Args:
            task: 要入队的任务
        """
        async with self._lock:
            # 更新状态为 QUEUED
            task.status = TaskStatus.QUEUED
            self._tasks[task.task_id] = task
            await self._queues[task.priority].put(task.task_id)

    async def dequeue(self) -> Optional[ScheduledTask]:
        """
        出队操作（高优先级优先）

        Returns:
            优先级最高的任务，队列为空时返回 None
        """
        async with self._lock:
            # 按优先级从高到低检查
            for priority in sorted(TaskPriority, reverse=True):
                queue = self._queues[priority]
                if not queue.empty():
                    task_id = await queue.get()
                    return self._tasks.get(task_id)
        return None

    def get_pending_count(self) -> int:
        """
        获取等待处理的任务数量

        Returns:
            队列中的任务总数
        """
        return sum(q.qsize() for q in self._queues.values())

    def get_task(self, task_id: str) -> Optional[ScheduledTask]:
        """
        获取指定任务

        Args:
            task_id: 任务ID

        Returns:
            任务对象，不存在时返回 None
        """
        return self._tasks.get(task_id)

    def get_all_tasks(self) -> List[ScheduledTask]:
        """
        获取所有任务

        Returns:
            所有任务列表
        """
        return list(self._tasks.values())

    def update_status(self, task_id: str, status: TaskStatus) -> bool:
        """
        更新任务状态

        Args:
            task_id: 任务ID
            status: 新状态

        Returns:
            是否更新成功
        """
        task = self._tasks.get(task_id)
        if task:
            task.status = status
            return True
        return False

    def remove_task(self, task_id: str) -> Optional[ScheduledTask]:
        """
        移除任务

        Args:
            task_id: 任务ID

        Returns:
            被移除的任务，不存在时返回 None
        """
        return self._tasks.pop(task_id, None)

    def clear(self) -> None:
        """清空队列"""
        self._tasks.clear()
        for queue in self._queues.values():
            while not queue.empty():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
