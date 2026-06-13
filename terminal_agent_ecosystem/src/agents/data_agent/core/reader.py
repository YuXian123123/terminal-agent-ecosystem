"""数据读取器模块

提供统一的数据读取接口，支持多种文件格式。
实现"训练数据不挑食"的核心能力。
"""

import os
import asyncio
from typing import Dict, Optional, Any
from pathlib import Path

import pandas as pd

from ..formats.csv_handler import CSVHandler
from ..formats.json_handler import JSONHandler
from ..formats.excel_handler import ExcelHandler
from ..formats.text_handler import TextHandler

from src.core.types import FileFormat, ValidationResult, DataReadError


class DataReader:
    """数据读取器

    支持多种文件格式的统一读取接口，自动检测文件格式，
    实现"训练数据不挑食"的能力。
    """

    def __init__(self):
        """初始化数据读取器"""
        self.handlers = {
            FileFormat.CSV: CSVHandler(),
            FileFormat.JSON: JSONHandler(),
            FileFormat.EXCEL: ExcelHandler(),
            FileFormat.TEXT: TextHandler(),
        }

        # 文件扩展名到格式的映射
        self.extension_map = {
            '.csv': FileFormat.CSV,
            '.tsv': FileFormat.CSV,
            '.json': FileFormat.JSON,
            '.jsonl': FileFormat.JSON,
            '.xlsx': FileFormat.EXCEL,
            '.xls': FileFormat.EXCEL,
            '.txt': FileFormat.TEXT,
            '.text': FileFormat.TEXT,
        }

        # 读取统计
        self.stats = {
            "total_files_read": 0,
            "successful_reads": 0,
            "failed_reads": 0,
            "format_counts": {},
        }

    def detect_format(self, file_path: str) -> FileFormat:
        """自动检测文件格式

        Args:
            file_path: 文件路径

        Returns:
            检测到的文件格式
        """
        # 获取文件扩展名
        extension = Path(file_path).suffix.lower()

        # 从映射表中查找格式
        format_type = self.extension_map.get(extension)

        if format_type:
            return format_type

        # 如果无法识别，默认为文本格式
        return FileFormat.TEXT

    async def validate_file(self, file_path: str) -> ValidationResult:
        """验证文件

        Args:
            file_path: 文件路径

        Returns:
            验证结果
        """
        # 检查文件是否存在
        if not os.path.exists(file_path):
            return ValidationResult(
                valid=False,
                error=f"文件不存在: {file_path}"
            )

        # 检查是否为文件
        if not os.path.isfile(file_path):
            return ValidationResult(
                valid=False,
                error=f"路径不是文件: {file_path}"
            )

        # 检查文件大小（限制100MB）
        file_size = os.path.getsize(file_path)
        max_size = 100 * 1024 * 1024  # 100MB

        if file_size > max_size:
            return ValidationResult(
                valid=False,
                error=f"文件太大: {file_size / (1024*1024):.2f}MB (最大100MB)"
            )

        # 检查文件是否为空
        if file_size == 0:
            return ValidationResult(
                valid=False,
                error="文件为空"
            )

        # 获取文件格式并验证
        format_type = self.detect_format(file_path)

        # 使用对应的处理器验证
        handler = self.handlers.get(format_type)
        if handler:
            try:
                result = await handler.validate(file_path)
                return result
            except Exception as e:
                return ValidationResult(
                    valid=False,
                    error=f"文件验证失败: {str(e)}"
                )

        return ValidationResult(valid=True)

    async def read(
        self,
        file_path: str,
        format_type: Optional[FileFormat] = FileFormat.AUTO,
        **kwargs
    ) -> pd.DataFrame:
        """读取数据文件

        Args:
            file_path: 文件路径
            format_type: 文件格式，AUTO表示自动检测
            **kwargs: 额外的读取参数

        Returns:
            读取的DataFrame

        Raises:
            DataReadError: 数据读取失败
        """
        # 自动检测格式
        if format_type == FileFormat.AUTO:
            format_type = self.detect_format(file_path)

        # 验证文件
        validation = await self.validate_file(file_path)
        if not validation.valid:
            raise DataReadError(
                message=validation.error,
                file_path=file_path,
                format=format_type.value
            )

        # 获取对应的处理器
        handler = self.handlers.get(format_type)

        if not handler:
            raise DataReadError(
                message=f"不支持的文件格式: {format_type}",
                file_path=file_path,
                format=format_type.value
            )

        # 读取数据
        try:
            self.stats["total_files_read"] += 1

            df = await handler.read(file_path, **kwargs)

            # 更新统计
            self.stats["successful_reads"] += 1
            format_name = format_type.value
            self.stats["format_counts"][format_name] = \
                self.stats["format_counts"].get(format_name, 0) + 1

            return df

        except Exception as e:
            self.stats["failed_reads"] += 1

            raise DataReadError(
                message=f"读取文件失败: {str(e)}",
                file_path=file_path,
                format=format_type.value
            )

    async def read_multiple(
        self,
        file_paths: list[str],
        format_type: Optional[FileFormat] = FileFormat.AUTO
    ) -> Dict[str, pd.DataFrame]:
        """读取多个文件

        Args:
            file_paths: 文件路径列表
            format_type: 文件格式

        Returns:
            文件路径到DataFrame的映射字典
        """
        results = {}

        for file_path in file_paths:
            try:
                df = await self.read(file_path, format_type)
                results[file_path] = df
            except DataReadError as e:
                # 记录错误但继续处理其他文件
                results[file_path] = None
                print(f"警告: {e}")

        return results

    def get_supported_formats(self) -> list[FileFormat]:
        """获取支持的文件格式列表

        Returns:
            支持的文件格式列表
        """
        return list(self.handlers.keys())

    def get_stats(self) -> Dict[str, Any]:
        """获取读取统计信息

        Returns:
            统计信息字典
        """
        return self.stats.copy()

    def reset_stats(self) -> None:
        """重置统计信息"""
        self.stats = {
            "total_files_read": 0,
            "successful_reads": 0,
            "failed_reads": 0,
            "format_counts": {},
        }

    def __str__(self) -> str:
        """字符串表示"""
        return (
            f"DataReader(supported_formats={len(self.handlers)}, "
            f"total_reads={self.stats['total_files_read']})"
        )

    def __repr__(self) -> str:
        """详细表示"""
        return (
            f"DataReader(handlers={list(self.handlers.keys())}, "
            f"stats={self.stats})"
        )