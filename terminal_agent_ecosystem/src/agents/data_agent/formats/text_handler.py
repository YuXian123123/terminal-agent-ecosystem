"""文本文件处理器

处理文本格式的数据文件，支持多种分隔符和格式。
"""

import asyncio
from typing import Optional, Any, Dict
from pathlib import Path

import pandas as pd

from src.core.types import ValidationResult


class TextHandler:
    """文本文件处理器

    支持各种文本格式，自动检测分隔符。
    """

    def __init__(self):
        """初始化文本处理器"""
        self.supported_extensions = ['.txt', '.text', '.dat', '.data']
        self.common_delimiters = [',', '\t', ';', '|', ' ', ':']

    async def read(self, file_path: str, **kwargs) -> pd.DataFrame:
        """读取文本文件

        Args:
            file_path: 文件路径
            **kwargs: 额外参数
                - delimiter: 分隔符
                - header: 是否有标题行
                - encoding: 文件编码

        Returns:
            读取的DataFrame

        Raises:
            Exception: 读取失败
        """
        # 获取参数
        delimiter = kwargs.get('delimiter')
        header = kwargs.get('header', 'auto')  # auto, infer, None
        encoding = kwargs.get('encoding', 'utf-8')

        try:
            # 如果指定了分隔符，直接读取
            if delimiter:
                return await self._read_with_delimiter(
                    file_path, delimiter, header, encoding
                )

            # 否则自动检测分隔符
            return await self._read_auto_detect(file_path, header, encoding)

        except Exception as e:
            # 如果自动检测失败，作为纯文本处理
            return await self._read_as_plain_text(file_path, encoding)

    async def _read_with_delimiter(
        self,
        file_path: str,
        delimiter: str,
        header: str,
        encoding: str
    ) -> pd.DataFrame:
        """使用指定分隔符读取文本文件

        Args:
            file_path: 文件路径
            delimiter: 分隔符
            header: 标题行设置
            encoding: 文件编码

        Returns:
            DataFrame
        """
        try:
            # 确定标题行
            header_param = 0 if header in ['auto', 'infer'] else None

            df = pd.read_csv(
                file_path,
                sep=delimiter,
                header=header_param,
                encoding=encoding,
                on_bad_lines='skip',
                engine='python'
            )

            return df

        except Exception as e:
            raise Exception(f"使用分隔符'{delimiter}'读取失败: {str(e)}")

    async def _read_auto_detect(
        self,
        file_path: str,
        header: str,
        encoding: str
    ) -> pd.DataFrame:
        """自动检测分隔符读取文本文件

        Args:
            file_path: 文件路径
            header: 标题行设置
            encoding: 文件编码

        Returns:
            DataFrame
        """
        try:
            # 读取前几行
            with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
                sample_lines = [f.readline() for _ in range(10)]

            # 检测分隔符
            best_delimiter = await self._detect_delimiter(sample_lines)

            # 使用检测到的分隔符读取
            df = await self._read_with_delimiter(
                file_path, best_delimiter, header, encoding
            )

            return df

        except Exception as e:
            raise Exception(f"自动检测分隔符读取失败: {str(e)}")

    async def _read_as_plain_text(self, file_path: str, encoding: str) -> pd.DataFrame:
        """作为纯文本读取（每行作为一个记录）

        Args:
            file_path: 文件路径
            encoding: 文件编码

        Returns:
            DataFrame
        """
        try:
            with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
                lines = f.readlines()

            # 去除空行
            lines = [line.strip() for line in lines if line.strip()]

            # 创建DataFrame
            df = pd.DataFrame({'text': lines})

            return df

        except Exception as e:
            raise Exception(f"读取纯文本失败: {str(e)}")

    async def _detect_delimiter(self, sample_lines: list) -> str:
        """检测分隔符

        Args:
            sample_lines: 样本行列表

        Returns:
            检测到的分隔符
        """
        if not sample_lines:
            return ','

        # 统计各分隔符的出现频率
        delimiter_scores = {}

        for delimiter in self.common_delimiters:
            # 计算该分隔符在每行中的出现次数
            counts = [line.count(delimiter) for line in sample_lines if line.strip()]

            if not counts:
                continue

            # 计算一致性分数
            # 1. 所有行应该有相似的分隔符数量
            if len(set(counts)) == 1 and counts[0] > 0:
                # 完全一致
                score = 10.0
            elif max(counts) > 0 and min(counts) >= max(counts) * 0.8:
                # 基本一致
                score = 7.0
            else:
                # 不一致
                score = 3.0

            # 2. 平均出现次数（越多越可能是分隔符）
            avg_count = sum(counts) / len(counts) if counts else 0
            score += avg_count * 0.5

            delimiter_scores[delimiter] = score

        # 选择得分最高的分隔符
        if delimiter_scores:
            best_delimiter = max(delimiter_scores, key=delimiter_scores.get)
            if delimiter_scores[best_delimiter] > 5:
                return best_delimiter

        # 默认使用逗号
        return ','

    async def validate(self, file_path: str) -> ValidationResult:
        """验证文本文件

        Args:
            file_path: 文件路径

        Returns:
            验证结果
        """
        warnings = []

        # 检查文件扩展名
        extension = Path(file_path).suffix.lower()
        if extension not in self.supported_extensions:
            warnings.append(f"文件扩展名不是常见的文本格式: {extension}")

        try:
            # 尝试读取文件
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                first_lines = [f.readline() for _ in range(5)]

            if not any(first_lines):
                return ValidationResult(
                    valid=False,
                    error="文本文件为空"
                )

            # 检测分隔符
            delimiter = await self._detect_delimiter(first_lines)

            if delimiter != ' ':
                warnings.append(f"检测到分隔符: '{delimiter}'")

            # 尝试读取几行
            try:
                df = pd.read_csv(
                    file_path,
                    sep=delimiter,
                    nrows=5,
                    encoding='utf-8',
                    on_bad_lines='skip',
                    engine='python'
                )

                if len(df.columns) == 1:
                    warnings.append("文本文件可能只有一列，或分隔符检测不正确")

            except Exception:
                warnings.append("无法使用检测到的分隔符读取，将作为纯文本处理")

        except Exception as e:
            return ValidationResult(
                valid=False,
                error=f"文本文件验证失败: {str(e)}"
            )

        return ValidationResult(
            valid=True,
            warnings=warnings
        )

    async def get_info(self, file_path: str) -> Dict[str, Any]:
        """获取文本文件信息

        Args:
            file_path: 文件路径

        Returns:
            文件信息字典
        """
        info = {
            "file_path": file_path,
            "file_name": Path(file_path).name,
            "extension": Path(file_path).suffix,
        }

        try:
            # 读取文件
            df = await self.read(file_path)

            info.update({
                "rows": len(df),
                "columns": len(df.columns),
                "column_names": list(df.columns),
                "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
                "memory_usage": df.memory_usage(deep=True).sum(),
                "null_counts": df.isnull().sum().to_dict(),
            })

            # 获取文件大小
            file_size = Path(file_path).stat().st_size
            info["file_size_mb"] = file_size / (1024 * 1024)

        except Exception as e:
            info["error"] = str(e)

        return info

    def __str__(self) -> str:
        """字符串表示"""
        return f"TextHandler(extensions={len(self.supported_extensions)})"

    def __repr__(self) -> str:
        """详细表示"""
        return (
            f"TextHandler(supported_extensions={self.supported_extensions}, "
            f"common_delimiters={self.common_delimiters})"
        )