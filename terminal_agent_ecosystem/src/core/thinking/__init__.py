"""思考模块

提供思考Agent的核心功能：
- 推理引擎 (Reasoner)
- 决策引擎 (Decider)
- 计划引擎 (Planner)
- 协调引擎 (Coordinator)
- 反思引擎 (Reflector)
- 知识管理器 (KnowledgeManager)
- 工作记忆系统 (WorkingMemory)
- 思考Agent主类 (ThinkingAgent)
"""

from .types import (
    # 枚举类型
    ThoughtType,
    ThinkingMode,
    CoordinationStrategy,

    # 核心数据结构
    Evidence,
    Thought,
    ReasoningChain,
    Option,
    Criterion,
    Risk,
    Decision,
    Step,
    Plan,
    SubTaskAssignment,
    CoordinationResult,
    ThinkingSession,
    MemoryItem,
)

from .coordinator import (
    Coordinator,
    TaskDecomposer,
    ExecutionMonitor,
    ResultMerger,
)

from .thinking_agent import (
    ThinkingAgent,
    WorkingMemory,
)

__all__ = [
    # 枚举
    "ThoughtType",
    "ThinkingMode",
    "CoordinationStrategy",

    # 数据结构
    "Evidence",
    "Thought",
    "ReasoningChain",
    "Option",
    "Criterion",
    "Risk",
    "Decision",
    "Step",
    "Plan",
    "SubTaskAssignment",
    "CoordinationResult",
    "ThinkingSession",
    "MemoryItem",

    # 协调器
    "Coordinator",
    "TaskDecomposer",
    "ExecutionMonitor",
    "ResultMerger",

    # 思考Agent
    "ThinkingAgent",
    "WorkingMemory",
]
