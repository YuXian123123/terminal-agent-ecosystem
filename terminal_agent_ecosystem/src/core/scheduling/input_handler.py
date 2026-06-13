"""输入处理器模块

解析用户输入（自然语言或结构化数据）并创建调度任务。
支持 NLU Agent 增强的自然语言理解。
"""

import uuid
from typing import Dict, Any, Union, TYPE_CHECKING

from .types import ScheduledTask, TaskPriority, TaskStatus

if TYPE_CHECKING:
    from ..nlu import NLUAgent


class TaskInputHandler:
    """任务输入处理器

    支持两种输入格式：
    1. 自然语言字符串（可通过 NLU Agent 增强）
    2. 结构化字典
    """

    # 优先级字符串映射
    PRIORITY_MAP = {
        "low": TaskPriority.LOW,
        "normal": TaskPriority.NORMAL,
        "high": TaskPriority.HIGH,
        "urgent": TaskPriority.URGENT,
    }

    def __init__(self, nlu_agent: "NLUAgent" = None):
        """
        初始化输入处理器

        Args:
            nlu_agent: 可选的 NLU Agent，用于增强自然语言理解
        """
        self.nlu_agent = nlu_agent

    def parse(self, request: Union[str, Dict[str, Any]]) -> ScheduledTask:
        """
        解析输入请求（同步方法）

        Args:
            request: 自然语言字符串或结构化字典

        Returns:
            创建的调度任务
        """
        if isinstance(request, str):
            return self._parse_natural_language(request)
        elif isinstance(request, dict):
            return self._parse_structured(request)
        else:
            raise ValueError(f"Unsupported request type: {type(request)}")

    async def parse_async(
        self,
        request: Union[str, Dict[str, Any]]
    ) -> ScheduledTask:
        """
        异步解析输入请求（支持 NLU Agent）

        Args:
            request: 自然语言字符串或结构化字典

        Returns:
            创建的调度任务
        """
        if isinstance(request, str) and self.nlu_agent:
            # 使用 NLU Agent 增强理解
            return await self._parse_with_nlu(request)
        elif isinstance(request, dict):
            return self._parse_structured(request)
        else:
            # 回退到同步解析
            return self.parse(request)

    async def _parse_with_nlu(self, text: str) -> ScheduledTask:
        """
        使用 NLU Agent 解析自然语言

        Args:
            text: 自然语言文本

        Returns:
            创建的调度任务
        """
        task_id = self._generate_task_id()

        # 使用 NLU Agent 理解文本
        nlu_result = await self.nlu_agent.understand(text)

        # 从 NLU 结果推断优先级
        priority = self._infer_priority_from_nlu(nlu_result)

        return ScheduledTask(
            task_id=task_id,
            request=text,
            priority=priority,
            status=TaskStatus.PENDING,
            parsed_params=nlu_result.to_task_params()
        )

    def _parse_natural_language(self, text: str) -> ScheduledTask:
        """
        解析自然语言请求（简单版本）

        Args:
            text: 自然语言文本

        Returns:
            创建的调度任务
        """
        task_id = self._generate_task_id()

        return ScheduledTask(
            task_id=task_id,
            request=text,
            priority=TaskPriority.NORMAL,
            status=TaskStatus.PENDING
        )

    def _parse_structured(self, data: Dict[str, Any]) -> ScheduledTask:
        """
        解析结构化请求

        Args:
            data: 结构化数据字典

        Returns:
            创建的调度任务
        """
        task_id = self._generate_task_id()

        # 提取请求文本
        request = data.get("request") or data.get("operation", "")
        if data.get("file"):
            request = f"{request} {data.get('file')}".strip()

        # 解析优先级
        priority = self._parse_priority(data.get("priority"))

        # 提取参数
        parsed_params = {}
        for key in ["operation", "file", "parameters"]:
            if key in data:
                parsed_params[key] = data[key]

        return ScheduledTask(
            task_id=task_id,
            request=request,
            priority=priority,
            status=TaskStatus.PENDING,
            parsed_params=parsed_params,
            timeout=data.get("timeout", 300.0),
            dependencies=data.get("dependencies", []),
            max_retries=data.get("max_retries", 3)
        )

    def _parse_priority(self, value: Any) -> TaskPriority:
        """
        解析优先级

        Args:
            value: 优先级值（字符串或枚举）

        Returns:
            TaskPriority 枚举值
        """
        if isinstance(value, TaskPriority):
            return value

        if isinstance(value, str):
            return self.PRIORITY_MAP.get(value.lower(), TaskPriority.NORMAL)

        return TaskPriority.NORMAL

    def _infer_priority_from_nlu(self, nlu_result) -> TaskPriority:
        """
        从 NLU 结果推断优先级

        Args:
            nlu_result: NLU 理解结果

        Returns:
            推断的优先级
        """
        text = nlu_result.text.lower()

        # 检查紧急关键词
        urgent_keywords = ["紧急", "立即", "马上", "urgent", "immediately", "asap"]
        if any(kw in text for kw in urgent_keywords):
            return TaskPriority.URGENT

        # 检查高优先级关键词
        high_keywords = ["重要", "优先", "尽快", "important", "priority", "quickly"]
        if any(kw in text for kw in high_keywords):
            return TaskPriority.HIGH

        # 检查低优先级关键词
        low_keywords = ["稍后", "不急", "后台", "later", "background", "low priority"]
        if any(kw in text for kw in low_keywords):
            return TaskPriority.LOW

        return TaskPriority.NORMAL

    def _generate_task_id(self) -> str:
        """生成唯一任务ID"""
        return f"task_{uuid.uuid4().hex[:8]}"
