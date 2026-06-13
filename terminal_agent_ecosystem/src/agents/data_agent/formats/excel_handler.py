"""Excel文件处理器

处理Excel格式的数据文件，支持.xlsx和.xls格式。
"""

import asyncio
from typing import Optional, Any, Dict, List
from pathlib import Path

import pandas as pd

from src.core.types import ValidationResult


class ExcelHandler:
    """Excel文件处理器

    支持多工作表、多种Excel格式。
    """

    def __init__(self):
        """初始化Excel处理器"""
        self.supported_extensions = ['.xlsx', '.xls']

    async def read(self, file_path: str, **kwargs) -> pd.DataFrame:
        """读取Excel文件

        Args:
            file_path: 文件路径
            **kwargs: 额外参数
                - sheet_name: 工作表名称或索引（默认0表示第一个工作表）
                - header: 标题行（默认0）
                - skiprows: 跳过的行数

        Returns:
            读取的DataFrame

        Raises:
            Exception: 读取失败
        """
        # 获取参数
        sheet_name = kwargs.get('sheet_name', 0)
        header = kwargs.get('header', 0)
        skiprows = kwargs.get('skiprows', None)

        try:
            # 读取Excel文件
            df = pd.read_excel(
                file_path,
                sheet_name=sheet_name,
                header=header,
                skiprows=skiprows,
                engine='openpyxl' if Path(file_path).suffix == '.xlsx' else 'xlrd'
            )

            # 如果读取了多个工作表，返回第一个
            if isinstance(df, dict):
                first_sheet_name = list(df.keys())[0]
                df = df[first_sheet_name]

            return df

        except Exception as e:
            raise Exception(f"Excel文件读取失败: {str(e)}")

    async def read_all_sheets(self, file_path: str, **kwargs) -> Dict[str, pd.DataFrame]:
        """读取所有工作表

        Args:
            file_path: 文件路径
            **kwargs: 额外参数

        Returns:
            工作表名称到DataFrame的映射字典
        """
        try:
            # 读取所有工作表
            sheets = pd.read_excel(
                file_path,
                sheet_name=None,  # 读取所有工作表
                **kwargs
            )

            return sheets

        except Exception as e:
            raise Exception(f"读取Excel所有工作表失败: {str(e)}")

    async def get_sheet_names(self, file_path: str) -> List[str]:
        """获取所有工作表名称

        Args:
            file_path: 文件路径

        Returns:
            工作表名称列表
        """
        try:
            excel_file = pd.ExcelFile(file_path)
            return excel_file.sheet_names

        except Exception as e:
            raise Exception(f"获取工作表名称失败: {str(e)}")

    async def validate(self, file_path: str) -> ValidationResult:
        """验证Excel文件

        Args:
            file_path: 文件路径

        Returns:
            验证结果
        """
        warnings = []

        # 检查文件扩展名
        extension = Path(file_path).suffix.lower()
        if extension not in self.supported_extensions:
            warnings.append(f"文件扩展名不是.xlsx或.xls: {extension}")

        try:
            # 尝试打开文件
            excel_file = pd.ExcelFile(file_path)
            sheet_names = excel_file.sheet_names

            if not sheet_names:
                return ValidationResult(
                    valid=False,
                    error="Excel文件没有工作表"
                )

            # 检查第一个工作表
            df = pd.read_excel(file_path, sheet_name=sheet_names[0], nrows=5)

            if df.empty:
                warnings.append("第一个工作表为空")

            if len(sheet_names) > 1:
                warnings.append(f"Excel文件包含{len(sheet_names)}个工作表，将只读取第一个")

        except Exception as e:
            return ValidationResult(
                valid=False,
                error=f"Excel文件验证失败: {str(e)}"
            )

        return ValidationResult(
            valid=True,
            warnings=warnings
        )

    async def get_info(self, file_path: str) -> Dict[str, Any]:
        """获取Excel文件信息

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
            # 获取工作表信息
            sheet_names = await self.get_sheet_names(file_path)
            info["sheet_names"] = sheet_names
            info["sheet_count"] = len(sheet_names)

            # 读取第一个工作表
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
        return f"ExcelHandler(extensions={len(self.supported_extensions)})"

    def __repr__(self) -> str:
        """详细表示"""
        return f"ExcelHandler(supported_extensions={self.supported_extensions})"