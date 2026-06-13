"""核心调度器模块

整合所有组件，实现完整的任务处理流水线。
支持 NLU Agent 增强的自然语言理解。
"""

import asyncio
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any, Union, TYPE_CHECKING

from .types import ScheduledTask, TaskStatus, SchedulerStats
from .task_queue import TaskQueue
from .input_handler import TaskInputHandler
from .result_handler import ResultHandler
from .monitor import SchedulerMonitor

# 导入现有类型
from ..types import Task, TaskResult

if TYPE_CHECKING:
    from ..nlu import NLUAgent


class TaskScheduler:
    """任务调度器 - 系统核心入口

    整合 ThinkingAgent、AgentRegistry、HTMLCommunicator、NLUAgent，
    实现完整的任务处理流水线。

    流程:
    1. 任务输入解析 (TaskInputHandler + NLUAgent)
    2. 任务分析 (ThinkingAgent.analyze)
    3. 深度思考 (ThinkingAgent.think)
    4. 协调执行 (ThinkingAgent.coordinate)
    5. 结果整合 (ResultHandler)
    """

    def __init__(
        self,
        registry=None,  # AgentRegistry
        thinker=None,   # ThinkingAgent
        nlu_agent: "NLUAgent" = None,  # NLU Agent
        message_store: str = "messages",
        max_concurrent: int = 5
    ):
        """
        初始化调度器

        Args:
            registry: Agent 注册中心
            thinker: 思考 Agent（核心大脑）
            nlu_agent: 自然语言理解 Agent
            message_store: 消息存储路径
            max_concurrent: 最大并发任务数
        """
        self.registry = registry
        self.thinker = thinker
        self.nlu_agent = nlu_agent
        self.queue = TaskQueue()
        self.input_handler = TaskInputHandler(nlu_agent)
        self.result_handler = ResultHandler(message_store)
        self.monitor = SchedulerMonitor()

        self.max_concurrent = max_concurrent
        self._running = False
        self._tasks: Dict[str, ScheduledTask] = {}

    async def initialize(self) -> None:
        """初始化调度器"""
        self.monitor.start()
        if self.thinker:
            await self.thinker.initialize()

    async def submit(self, request: Union[str, Dict]) -> ScheduledTask:
        """
        提交任务请求

        Args:
            request: 自然语言字符串或结构化字典

        Returns:
            ScheduledTask: 创建的调度任务
        """
        # 解析输入（使用 NLU Agent 增强理解）
        if self.nlu_agent and isinstance(request, str):
            task = await self.input_handler.parse_async(request)
        else:
            task = self.input_handler.parse(request)

        # 入队
        await self.queue.enqueue(task)

        # 存储任务
        self._tasks[task.task_id] = task

        return task

    async def execute(self, task_id: str) -> TaskResult:
        """
        执行单个任务（完整流水线）

        流程:
        1. 任务分析 (ThinkingAgent.analyze)
        2. 深度思考 (ThinkingAgent.think)
        3. 协调执行 (ThinkingAgent.coordinate)
        4. 结果整合

        Args:
            task_id: 任务ID

        Returns:
            TaskResult: 执行结果
        """
        task = self._tasks.get(task_id)
        if not task:
            raise ValueError(f"Task not found: {task_id}")

        self.monitor.record_task_start(task_id)

        try:
            task.status = TaskStatus.ANALYZING
            task.started_at = datetime.now().isoformat()

            # Step 1: 任务分析（如果有 thinker）
            if self.thinker:
                analysis = await self._analyze_task(task)
                task.analysis = analysis

                # Step 2: 深度思考
                task.status = TaskStatus.PLANNING
                session = await self.thinker.think(
                    problem=task.request,
                    context=task.analysis
                )
                task.thinking_session_id = session.session_id

                # Step 3: 协调执行
                task.status = TaskStatus.EXECUTING
                if session.plans:
                    plan = session.plans[0]
                    task.execution_plan_id = plan.plan_id
                    result = await self.thinker.coordinate_task({
                        "type": "scheduled_task",
                        "request": task.request,
                        "plan_id": plan.plan_id
                    })
                    task.coordination_result_id = result.coordination_id

                    # Step 4: 结果整合
                    final = self.result_handler.process(task, result)
                    task.final_result = final
                else:
                    # 简单任务，直接返回思考结果
                    task.final_result = {
                        "success": True,
                        "conclusion": session.conclusion
                    }
                    task.status = TaskStatus.COMPLETED
                    task.completed_at = datetime.now().isoformat()
            else:
                # 无 thinker，简单完成
                task.final_result = {
                    "success": True,
                    "message": "Task submitted (no thinker configured)"
                }
                task.status = TaskStatus.COMPLETED
                task.completed_at = datetime.now().isoformat()

            self.monitor.record_task_complete(task_id, True)

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            self.monitor.record_task_complete(task_id, False)

        return self._to_task_result(task)

    async def _analyze_task(self, task: ScheduledTask) -> Dict:
        """使用 ThinkingAgent 分析任务"""
        if not self.thinker:
            return {}

        analyze_task = Task(
            task_id=f"{task.task_id}_analyze",
            agent_id=self.thinker.agent_id,
            operation="analyze",
            parameters={"problem": task.request}
        )

        result = await self.thinker.process_task(analyze_task)
        return result.statistics if result.success else {}

    async def run(self) -> None:
        """启动调度器主循环"""
        self._running = True
        self.monitor.start()

        while self._running:
            task = await self.queue.dequeue()
            if task:
                await self.execute(task.task_id)
            else:
                await asyncio.sleep(0.1)

    async def shutdown(self) -> None:
        """关闭调度器"""
        self._running = False

    def get_status(self, task_id: str) -> Optional[ScheduledTask]:
        """获取任务状态"""
        return self._tasks.get(task_id)

    def get_stats(self) -> SchedulerStats:
        """获取调度器统计"""
        return self.monitor.get_stats(self._tasks)

    def get_all_tasks(self) -> List[ScheduledTask]:
        """获取所有任务"""
        return list(self._tasks.values())

    def cancel_task(self, task_id: str) -> bool:
        """取消任务"""
        task = self._tasks.get(task_id)
        if task and task.status in [TaskStatus.PENDING, TaskStatus.QUEUED]:
            task.status = TaskStatus.CANCELLED
            return True
        return False

    def _to_task_result(self, task: ScheduledTask) -> TaskResult:
        """转换为 TaskResult"""
        return TaskResult(
            task_id=task.task_id,
            agent_id="scheduler",
            success=task.status == TaskStatus.COMPLETED,
            statistics=task.final_result or {},
            error=task.error
        )

    async def submit_and_execute(self, request: Union[str, Dict]) -> TaskResult:
        """
        提交并执行任务（便捷方法）

        Args:
            request: 任务请求

        Returns:
            TaskResult: 执行结果
        """
        task = await self.submit(request)
        return await self.execute(task.task_id)
