"""调度监控模块

提供调度器统计和监控功能。
"""

from datetime import datetime
from typing import Dict, List, Any, Optional

from .types import ScheduledTask, TaskStatus, SchedulerStats


class SchedulerMonitor:
    """调度监控器

    收集和报告调度器运行统计。
    """

    def __init__(self):
        """初始化监控器"""
        self._start_time: Optional[str] = None
        self._task_times: Dict[str, Dict[str, str]] = {}

    def start(self) -> None:
        """记录开始时间"""
        self._start_time = datetime.now().isoformat()

    def record_task_start(self, task_id: str) -> None:
        """记录任务开始时间"""
        self._task_times[task_id] = {
            "started": datetime.now().isoformat()
        }

    def record_task_complete(self, task_id: str, success: bool) -> None:
        """记录任务完成时间"""
        if task_id in self._task_times:
            self._task_times[task_id]["completed"] = datetime.now().isoformat()
            self._task_times[task_id]["success"] = success

    def get_stats(self, tasks: Dict[str, ScheduledTask]) -> SchedulerStats:
        """
        计算调度器统计

        Args:
            tasks: 任务字典

        Returns:
            SchedulerStats 实例
        """
        task_list = list(tasks.values())

        total = len(task_list)
        pending = sum(1 for t in task_list if t.status in [TaskStatus.PENDING, TaskStatus.QUEUED])
        running = sum(1 for t in task_list if t.status in [
            TaskStatus.ANALYZING, TaskStatus.PLANNING, TaskStatus.EXECUTING
        ])
        completed = sum(1 for t in task_list if t.status == TaskStatus.COMPLETED)
        failed = sum(1 for t in task_list if t.status == TaskStatus.FAILED)

        # 计算平均等待和执行时间
        total_wait = 0.0
        total_exec = 0.0
        count = 0

        for task in task_list:
            if task.started_at and task.created_at:
                try:
                    created = datetime.fromisoformat(task.created_at)
                    started = datetime.fromisoformat(task.started_at)
                    wait_time = (started - created).total_seconds()
                    total_wait += wait_time
                except (ValueError, TypeError):
                    pass

            if task.completed_at and task.started_at:
                try:
                    started = datetime.fromisoformat(task.started_at)
                    completed_time = datetime.fromisoformat(task.completed_at)
                    exec_time = (completed_time - started).total_seconds()
                    total_exec += exec_time
                    count += 1
                except (ValueError, TypeError):
                    pass

        return SchedulerStats(
            total_tasks=total,
            pending_tasks=pending,
            running_tasks=running,
            completed_tasks=completed,
            failed_tasks=failed,
            avg_wait_time=total_wait / total if total > 0 else 0.0,
            avg_execution_time=total_exec / count if count > 0 else 0.0
        )

    def get_task_timeline(self, task_id: str) -> Optional[Dict[str, str]]:
        """获取任务时间线"""
        return self._task_times.get(task_id)

    def get_health_status(self, tasks: Dict[str, ScheduledTask]) -> Dict[str, Any]:
        """
        获取调度器健康状态

        Args:
            tasks: 任务字典

        Returns:
            健康状态字典
        """
        stats = self.get_stats(tasks)

        # 计算健康指标
        success_rate = stats.completed_tasks / stats.total_tasks if stats.total_tasks > 0 else 1.0

        health = {
            "status": "healthy",
            "success_rate": success_rate,
            "pending_tasks": stats.pending_tasks,
            "running_tasks": stats.running_tasks,
            "uptime": self._start_time
        }

        # 判断健康状态
        if success_rate < 0.5:
            health["status"] = "degraded"
            health["warning"] = "Low success rate"
        elif stats.pending_tasks > 100:
            health["status"] = "overloaded"
            health["warning"] = "Too many pending tasks"

        return health

    def generate_report(self, tasks: Dict[str, ScheduledTask]) -> str:
        """
        生成监控报告

        Args:
            tasks: 任务字典

        Returns:
            HTML 格式报告
        """
        stats = self.get_stats(tasks)
        health = self.get_health_status(tasks)

        lines = [
            "<!DOCTYPE html>",
            "<html>",
            "<head>",
            "  <meta charset='utf-8'>",
            "  <title>Scheduler Monitor</title>",
            "  <style>",
            "    body { font-family: Arial, sans-serif; margin: 20px; }",
            "    .stat-box { background: #f5f5f5; padding: 15px; margin: 10px 0; border-radius: 5px; }",
            "    .healthy { color: green; }",
            "    .degraded { color: orange; }",
            "    .overloaded { color: red; }",
            "  </style>",
            "</head>",
            "<body>",
            "  <h1>Scheduler Monitor Report</h1>",
            f"  <div class='stat-box'>",
            f"    <h2>Status: <span class='{health['status']}'>{health['status'].upper()}</span></h2>",
            f"    <p>Uptime: {health['uptime'] or 'N/A'}</p>",
            f"  </div>",
            "",
            "  <div class='stat-box'>",
            "    <h2>Task Statistics</h2>",
            f"    <p>Total tasks: {stats.total_tasks}</p>",
            f"    <p>Pending: {stats.pending_tasks}</p>",
            f"    <p>Running: {stats.running_tasks}</p>",
            f"    <p>Completed: {stats.completed_tasks}</p>",
            f"    <p>Failed: {stats.failed_tasks}</p>",
            f"    <p>Success rate: {health['success_rate']:.1%}</p>",
            "  </div>",
            "",
            "  <div class='stat-box'>",
            "    <h2>Performance</h2>",
            f"    <p>Average wait time: {stats.avg_wait_time:.2f}s</p>",
            f"    <p>Average execution time: {stats.avg_execution_time:.2f}s</p>",
            "  </div>",
            "</body>",
            "</html>"
        ]

        return "\n".join(lines)
