"""数据处理专家智能体

提供多格式数据处理能力，支持CSV、JSON、Excel、文本文件。
"""

from .core.reader import DataReader

__all__ = [
    "DataReader",
]

__version__ = "0.1.0"