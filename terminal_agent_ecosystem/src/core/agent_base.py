"""智能体基类模块

提供专家智能体的基础框架，所有具体智能体都应继承此类。
"""

import asyncio
import uuid
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
from datetime import datetime

from .types import AgentState, AgentCapability, Task, TaskResult, generate_task_id


class ExpertAgent(ABC):
    """专家智能体基类

    所有专家智能体都应继承此类，实现统一的接口和行为。
    """

    def __init__(self, agent_id: Optional[str] = None, name: Optional[str] = None):
        """
        初始化智能体

        Args:
            agent_id: 智能体ID，如果不提供则自动生成
            name: 智能体名称，用于显示
        """
        self.agent_id = agent_id or f"agent_{uuid.uuid4().hex[:8]}"
        self.name = name or self.__class__.__name__
        self.capabilities: List[AgentCapability] = []
        self.state: AgentState = AgentState.IDLE
        self.created_at: str = datetime.now().isoformat()
        self.last_active: Optional[str] = None
        self.stats: Dict[str, Any] = {
            "tasks_processed": 0,
            "tasks_succeeded": 0,
            "tasks_failed": 0,
            "total_processing_time": 0.0,
            "avg_processing_time": 0.0,
        }
        self._initialized: bool = False

    async def initialize(self) -> None:
        """初始化智能体

        子类应该在此方法中初始化资源、加载配置等。
        """
        if not self._initialized:
            await self._load_capabilities()
            self._initialized = True

    @abstractmethod
    async def process_task(self, task: Task) -> TaskResult:
        """处理任务

        智能体的核心功能，处理传入的任务。

        Args:
            task: 要处理的任务

        Returns:
            TaskResult: 任务处理结果
        """
        pass

    @abstractmethod
    async def get_capabilities(self) -> List[AgentCapability]:
        """获取智能体能力描述

        Returns:
            智能体支持的能力列表
        """
        pass

    async def health_check(self) -> Dict[str, Any]:
        """健康检查

        Returns:
            包含健康状态信息的字典
        """
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "state": self.state,
            "healthy": self.state != AgentState.ERROR,
            "initialized": self._initialized,
            "stats": self.stats,
            "last_active": self.last_active,
            "timestamp": datetime.now().isoformat(),
        }

    async def _load_capabilities(self) -> None:
        """加载智能体能力"""
        self.capabilities = await self.get_capabilities()

    def _validate_task(self, task: Task) -> Optional[str]:
        """验证任务

        Args:
            task: 要验证的任务

        Returns:
            错误消息，如果验证通过则返回None
        """
        if not task.task_id:
            return "任务ID不能为空"

        if not task.operation:
            return "操作类型不能为空"

        if not task.agent_id:
            return "智能体ID不能为空"

        # 检查智能体是否支持该操作
        if not self._supports_operation(task.operation):
            return f"智能体不支持操作: {task.operation}"

        return None

    def _supports_operation(self, operation: str) -> bool:
        """检查是否支持特定操作

        Args:
            operation: 操作名称

        Returns:
            是否支持该操作
        """
        for capability in self.capabilities:
            if operation in capability.supported_operations:
                return True
        return False

    async def _process_with_timing(self, task: Task) -> TaskResult:
        """带计时处理任务

        Args:
            task: 要处理的任务

        Returns:
            包含处理时间的任务结果
        """
        start_time = asyncio.get_event_loop().time()

        try:
            self.state = AgentState.PROCESSING
            self.last_active = datetime.now().isoformat()
            result = await self.process_task(task)
        except Exception as e:
            result = TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=False,
                error=f"处理任务时发生异常: {str(e)}",
            )
        finally:
            self.state = AgentState.IDLE

        end_time = asyncio.get_event_loop().time()
        result.processing_time = end_time - start_time

        await self._update_stats(result)
        return result

    async def _update_stats(self, result: TaskResult) -> None:
        """更新统计信息"""
        self.stats["tasks_processed"] += 1

        if result.success:
            self.stats["tasks_succeeded"] += 1
        else:
            self.stats["tasks_failed"] += 1

        self.stats["total_processing_time"] += result.processing_time

        # 计算平均处理时间
        total_tasks = self.stats["tasks_processed"]
        if total_tasks > 0:
            self.stats["avg_processing_time"] = (
                self.stats["total_processing_time"] / total_tasks
            )

    async def execute_task(self, task: Task) -> TaskResult:
        """执行任务（对外接口）

        这是智能体的主要对外接口，调用此方法执行任务。

        Args:
            task: 要执行的任务

        Returns:
            任务执行结果
        """
        # 确保智能体已初始化
        if not self._initialized:
            await self.initialize()

        # 验证任务
        error = self._validate_task(task)
        if error:
            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=False,
                error=f"任务验证失败: {error}",
            )

        # 检查智能体状态
        if self.state == AgentState.ERROR:
            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=False,
                error="智能体处于错误状态",
            )

        if self.state == AgentState.PROCESSING:
            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=False,
                error="智能体正在处理其他任务",
            )

        # 处理任务
        return await self._process_with_timing(task)

    def get_info(self) -> Dict[str, Any]:
        """获取智能体信息

        Returns:
            智能体基本信息
        """
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "state": self.state,
            "capabilities": [
                {
                    "name": cap.name,
                    "description": cap.description,
                    "supported_operations": cap.supported_operations,
                }
                for cap in self.capabilities
            ],
            "created_at": self.created_at,
            "initialized": self._initialized,
        }

    def __str__(self) -> str:
        """字符串表示"""
        return f"{self.name}(id={self.agent_id}, state={self.state})"

    def __repr__(self) -> str:
        """详细表示"""
        return (
            f"{self.__class__.__name__}(agent_id={self.agent_id!r}, "
            f"name={self.name!r}, state={self.state!r}, "
            f"capabilities={len(self.capabilities)})"
        )