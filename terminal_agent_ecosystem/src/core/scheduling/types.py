"""任务调度系统类型定义

提供任务调度系统的核心类型定义。
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime


class TaskPriority(int, Enum):
    """任务优先级"""
    LOW = 1
    NORMAL = 5
    HIGH = 10
    URGENT = 20


class TaskStatus(str, Enum):
    """任务状态"""
    PENDING = "pending"           # 等待处理
    QUEUED = "queued"             # 已入队
    ANALYZING = "analyzing"       # 正在分析
    PLANNING = "planning"         # 正在规划
    EXECUTING = "executing"       # 正在执行
    COMPLETED = "completed"       # 已完成
    FAILED = "failed"             # 失败
    CANCELLED = "cancelled"       # 已取消
    TIMEOUT = "timeout"           # 超时


@dataclass
class ScheduledTask:
    """调度任务"""
    task_id: str
    request: str                          # 原始请求（自然语言或结构化）
    priority: TaskPriority = TaskPriority.NORMAL
    status: TaskStatus = TaskStatus.PENDING
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    started_at: Optional[str] = None
    completed_at: Optional[str] = None

    # 解析后的参数
    parsed_params: Dict[str, Any] = field(default_factory=dict)

    # ThinkingAgent 处理结果
    analysis: Optional[Dict] = None       # 任务分析结果
    thinking_session_id: Optional[str] = None
    execution_plan_id: Optional[str] = None

    # 执行结果
    coordination_result_id: Optional[str] = None
    final_result: Optional[Dict] = None

    # 调度信息
    dependencies: List[str] = field(default_factory=list)
    timeout: float = 300.0                # 默认5分钟超时
    retry_count: int = 0
    max_retries: int = 3

    # 错误信息
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


@dataclass
class SchedulerStats:
    """调度器统计"""
    total_tasks: int = 0
    pending_tasks: int = 0
    running_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0

    avg_wait_time: float = 0.0
    avg_execution_time: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "total_tasks": self.total_tasks,
            "pending_tasks": self.pending_tasks,
            "running_tasks": self.running_tasks,
            "completed_tasks": self.completed_tasks,
            "failed_tasks": self.failed_tasks,
            "success_rate": (
                self.completed_tasks / self.total_tasks
                if self.total_tasks > 0 else 0
            ),
            "avg_wait_time": self.avg_wait_time,
            "avg_execution_time": self.avg_execution_time
        }
