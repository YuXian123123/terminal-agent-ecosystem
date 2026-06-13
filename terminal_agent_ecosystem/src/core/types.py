"""核心类型定义模块

提供项目中使用的所有类型定义，确保类型安全和代码清晰。
"""

from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass, field
from enum import Enum
import pandas as pd
from datetime import datetime


class AgentState(str, Enum):
    """智能体状态枚举"""
    IDLE = "idle"
    PROCESSING = "processing"
    ERROR = "error"
    OFFLINE = "offline"


class FileFormat(str, Enum):
    """文件格式枚举"""
    CSV = "csv"
    JSON = "json"
    EXCEL = "excel"
    TEXT = "text"
    AUTO = "auto"  # 自动检测


class DataType(str, Enum):
    """数据类型枚举"""
    STRING = "string"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    CATEGORY = "category"


class MissingValueStrategy(str, Enum):
    """缺失值处理策略"""
    DROP = "drop"      # 删除包含缺失值的行
    FILL = "fill"      # 填充缺失值
    IGNORE = "ignore"  # 忽略缺失值


class AnalysisType(str, Enum):
    """分析类型枚举"""
    DESCRIPTIVE = "descriptive"  # 描述性统计
    CORRELATION = "correlation"  # 相关性分析
    DISTRIBUTION = "distribution"  # 分布分析
    AGGREGATION = "aggregation"  # 聚合分析


@dataclass
class ValidationResult:
    """验证结果"""
    valid: bool
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    def add_warning(self, warning: str) -> None:
        """添加警告"""
        self.warnings.append(warning)

    def is_valid_with_warnings(self) -> bool:
        """检查是否有警告但验证通过"""
        return self.valid and len(self.warnings) > 0


@dataclass
class CleanConfig:
    """数据清洗配置"""
    handle_missing: bool = True
    remove_duplicates: bool = True
    convert_types: bool = True
    format_data: bool = True

    missing_strategy: MissingValueStrategy = MissingValueStrategy.FILL
    duplicate_columns: List[str] = field(default_factory=list)
    type_mapping: Dict[str, DataType] = field(default_factory=dict)
    format_rules: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Analysis:
    """数据分析配置"""
    type: AnalysisType
    columns: List[str] = field(default_factory=list)
    group_by: List[str] = field(default_factory=list)
    aggregations: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class AnalysisResult:
    """分析结果"""
    success: bool
    data: Optional[pd.DataFrame] = None
    statistics: Dict[str, Any] = field(default_factory=dict)
    charts: List[str] = field(default_factory=list)  # 图表文件路径
    error: Optional[str] = None


@dataclass
class Transformation:
    """数据转换配置"""
    operation: str  # 操作类型，如"pivot", "melt", "join"
    parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DataReadError(Exception):
    """数据读取错误"""
    message: str
    file_path: str
    format: Optional[str] = None

    def __str__(self) -> str:
        base = f"数据读取错误: {self.message} (文件: {self.file_path}"
        if self.format:
            return f"{base}, 格式: {self.format})"
        return f"{base})"


@dataclass
class AgentCapability:
    """智能体能力描述"""
    name: str
    description: str
    input_formats: List[FileFormat] = field(default_factory=list)
    output_formats: List[FileFormat] = field(default_factory=list)
    supported_operations: List[str] = field(default_factory=list)


@dataclass
class Task:
    """任务定义"""
    task_id: str
    agent_id: str
    operation: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    data: Optional[pd.DataFrame] = None
    input_file: Optional[str] = None
    output_format: Optional[FileFormat] = None


@dataclass
class TaskResult:
    """任务结果"""
    task_id: str
    agent_id: str
    success: bool
    data: Optional[pd.DataFrame] = None
    output_file: Optional[str] = None
    statistics: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    processing_time: float = 0.0
    warnings: List[str] = field(default_factory=list)

    def add_warning(self, warning: str) -> None:
        """添加警告"""
        self.warnings.append(warning)


@dataclass
class Event:
    """事件定义"""
    event_id: str
    event_type: str
    source: str
    timestamp: str
    payload: Dict[str, Any] = field(default_factory=dict)


# 类型别名，提高代码可读性
DataFrame = pd.DataFrame
FilePath = str
AgentID = str
TaskID = str
EventID = str


# 工具函数
def generate_task_id(prefix: str = "task") -> str:
    """生成任务ID"""
    from uuid import uuid4
    return f"{prefix}_{uuid4().hex[:8]}"


def generate_event_id(prefix: str = "event") -> str:
    """生成事件ID"""
    from uuid import uuid4
    return f"{prefix}_{uuid4().hex[:8]}"


def get_current_timestamp() -> str:
    """获取当前时间戳（ISO格式）"""
    return datetime.now().isoformat()