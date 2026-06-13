"""终端多智能体生态系统 - 核心模块

提供智能体系统的基础框架和通用功能。
"""

__version__ = "0.1.0"
__author__ = "AI开发者"
__description__ = "终端多智能体生态系统 - 数据处理专家智能体"

from .types import (
    AgentState,
    FileFormat,
    DataType,
    MissingValueStrategy,
    AnalysisType,
    ValidationResult,
    CleanConfig,
    Analysis,
    AnalysisResult,
    Transformation,
    DataReadError,
    AgentCapability,
    Task,
    TaskResult,
    Event,
    DataFrame,
    FilePath,
    AgentID,
    TaskID,
    EventID,
)

from .agent_base import ExpertAgent
from .event_bus import EventBus, EventLogger, get_global_event_bus, publish_global_event, subscribe_global_event
from .agent_registry import AgentRegistry, AgentInfo, RegistryConfig
from .communication import (
    AgentCommunicator,
    AgentMessage,
    MessageType,
    MessagePriority,
    InMemoryChannel,
    FileChannel,
)
from .html_communication import (
    HTMLMessage,
    HTMLMessageStore,
    HTMLCommunicator,
    generate_index_html,
)

__all__ = [
    # 类型定义
    "AgentState",
    "FileFormat",
    "DataType",
    "MissingValueStrategy",
    "AnalysisType",
    "ValidationResult",
    "CleanConfig",
    "Analysis",
    "AnalysisResult",
    "Transformation",
    "DataReadError",
    "AgentCapability",
    "Task",
    "TaskResult",
    "Event",
    "DataFrame",
    "FilePath",
    "AgentID",
    "TaskID",
    "EventID",

    # Agent基类
    "ExpertAgent",

    # 事件总线
    "EventBus",
    "EventLogger",
    "get_global_event_bus",
    "publish_global_event",
    "subscribe_global_event",

    # Agent注册中心
    "AgentRegistry",
    "AgentInfo",
    "RegistryConfig",

    # 通信系统
    "AgentCommunicator",
    "AgentMessage",
    "MessageType",
    "MessagePriority",
    "InMemoryChannel",
    "FileChannel",

    # HTML通信
    "HTMLMessage",
    "HTMLMessageStore",
    "HTMLCommunicator",
    "generate_index_html",

    # 元数据
    "__version__",
    "__author__",
    "__description__",
]