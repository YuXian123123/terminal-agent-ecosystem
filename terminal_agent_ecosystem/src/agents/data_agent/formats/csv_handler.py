"""CSV文件处理器

处理CSV格式的数据文件，支持多种编码和分隔符。
"""

import csv
import asyncio
from typing import Optional, Any, Dict
from pathlib import Path

import pandas as pd

from src.core.types import ValidationResult


class CSVHandler:
    """CSV文件处理器

    支持多种编码、分隔符，能够处理格式不规范的CSV文件。
    """

    def __init__(self):
        """初始化CSV处理器"""
        self.supported_encodings = ['utf-8', 'gbk', 'gb2312', 'latin1', 'iso-8859-1']
        self.common_separators = [',', ';', '\t', '|']

    async def read(self, file_path: str, **kwargs) -> pd.DataFrame:
        """读取CSV文件

        Args:
            file_path: 文件路径
            **kwargs: 额外参数
                - encoding: 指定编码
                - sep: 指定分隔符
                - header: 指定标题行
                - skiprows: 跳过的行数

        Returns:
            读取的DataFrame

        Raises:
            Exception: 读取失败
        """
        # 获取参数
        encoding = kwargs.get('encoding')
        separator = kwargs.get('sep')
        header = kwargs.get('header', 0)
        skiprows = kwargs.get('skiprows', None)

        # 如果指定了编码和分隔符，直接读取
        if encoding and separator:
            return await self._read_with_params(
                file_path, encoding, separator, header, skiprows
            )

        # 否则尝试自动检测
        return await self._read_auto_detect(file_path, header, skiprows)

    async def _read_with_params(
        self,
        file_path: str,
        encoding: str,
        separator: str,
        header: int,
        skiprows: Optional[int]
    ) -> pd.DataFrame:
        """使用指定参数读取CSV

        Args:
            file_path: 文件路径
            encoding: 文件编码
            separator: 分隔符
            header: 标题行
            skiprows: 跳过的行数

        Returns:
            DataFrame
        """
        try:
            df = pd.read_csv(
                file_path,
                encoding=encoding,
                sep=separator,
                header=header,
                skiprows=skiprows,
                on_bad_lines='skip',  # 跳过错误行
                engine='python'  # 使用Python引擎更宽容
            )
            return df
        except Exception as e:
            raise Exception(f"CSV读取失败 (编码: {encoding}, 分隔符: '{separator}'): {str(e)}")

    async def _read_auto_detect(
        self,
        file_path: str,
        header: int,
        skiprows: Optional[int]
    ) -> pd.DataFrame:
        """自动检测编码和分隔符读取CSV

        Args:
            file_path: 文件路径
            header: 标题行
            skiprows: 跳过的行数

        Returns:
            DataFrame
        """
        # 尝试不同的编码
        last_error = None

        for encoding in self.supported_encodings:
            try:
                # 检测分隔符
                separator = await self._detect_separator(file_path, encoding)

                # 尝试读取
                df = pd.read_csv(
                    file_path,
                    encoding=encoding,
                    sep=separator,
                    header=header,
                    skiprows=skiprows,
                    on_bad_lines='skip',
                    engine='python'
                )

                # 验证读取结果
                if not df.empty and len(df.columns) > 1:
                    return df

            except Exception as e:
                last_error = e
                continue

        # 如果所有编码都失败，尝试使用错误处理模式
        try:
            df = pd.read_csv(
                file_path,
                encoding='utf-8',
                sep=',',
                header=header,
                skiprows=skiprows,
                on_bad_lines='skip',
                encoding_errors='ignore',  # 忽略编码错误
                engine='python'
            )
            return df
        except Exception as e:
            raise Exception(f"无法读取CSV文件: {str(last_error or e)}")

    async def _detect_separator(self, file_path: str, encoding: str) -> str:
        """检测CSV分隔符

        Args:
            file_path: 文件路径
            encoding: 文件编码

        Returns:
            检测到的分隔符
        """
        try:
            # 读取前几行
            with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
                sample_lines = [f.readline() for _ in range(5)]

            # 使用csv模块检测
            sample_text = ''.join(sample_lines)
            sniffer = csv.Sniffer()
            dialect = sniffer.sniff(sample_text, delimiters=',;\t|')

            return dialect.delimiter

        except Exception:
            # 如果自动检测失败，统计常见分隔符的出现频率
            try:
                with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
                    first_line = f.readline()

                # 统计各分隔符的出现次数
                counts = {sep: first_line.count(sep) for sep in self.common_separators}

                # 选择出现次数最多的
                if max(counts.values()) > 0:
                    return max(counts, key=counts.get)

            except Exception:
                pass

        # 默认使用逗号
        return ','

    async def validate(self, file_path: str) -> ValidationResult:
        """验证CSV文件

        Args:
            file_path: 文件路径

        Returns:
            验证结果
        """
        warnings = []

        # 检查文件扩展名
        extension = Path(file_path).suffix.lower()
        if extension not in ['.csv', '.tsv']:
            warnings.append(f"文件扩展名不是.csv或.tsv: {extension}")

        # 检查是否能读取前几行
        try:
            # 尝试读取前5行
            df = pd.read_csv(
                file_path,
                nrows=5,
                encoding='utf-8',
                on_bad_lines='skip',
                engine='python'
            )

            if df.empty:
                return ValidationResult(
                    valid=False,
                    error="CSV文件为空或无法解析"
                )

            # 检查列数
            if len(df.columns) == 1:
                warnings.append("CSV文件可能只有一列，请检查分隔符是否正确")

            # 检查数据行数
            if len(df) < 5:
                warnings.append("CSV文件数据行数较少")

        except UnicodeDecodeError:
            warnings.append("UTF-8编码失败，将尝试其他编码")
        except Exception as e:
            return ValidationResult(
                valid=False,
                error=f"CSV验证失败: {str(e)}"
            )

        return ValidationResult(
            valid=True,
            warnings=warnings
        )

    async def get_info(self, file_path: str) -> Dict[str, Any]:
        """获取CSV文件信息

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

        except Exception as e:
            info["error"] = str(e)

        return info

    def __str__(self) -> str:
        """字符串表示"""
        return f"CSVHandler(encodings={len(self.supported_encodings)})"

    def __repr__(self) -> str:
        """详细表示"""
        return (
            f"CSVHandler(supported_encodings={self.supported_encodings}, "
            f"common_separators={self.common_separators})"
        )