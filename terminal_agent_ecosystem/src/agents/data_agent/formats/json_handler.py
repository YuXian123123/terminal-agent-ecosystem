"""JSON文件处理器

处理JSON格式的数据文件，支持嵌套结构和多种JSON格式。
"""

import json
import asyncio
from typing import Optional, Any, Dict, List
from pathlib import Path

import pandas as pd

from src.core.types import ValidationResult


class JSONHandler:
    """JSON文件处理器

    支持标准JSON、JSONL、嵌套JSON等多种格式。
    实现"训练数据不挑食"的能力。
    """

    def __init__(self):
        """初始化JSON处理器"""
        self.supported_extensions = ['.json', '.jsonl']

    async def read(self, file_path: str, **kwargs) -> pd.DataFrame:
        """读取JSON文件

        Args:
            file_path: 文件路径
            **kwargs: 额外参数
                - lines: 是否为JSONL格式（每行一个JSON对象）
                - orient: JSON格式方向
                - encoding: 文件编码

        Returns:
            读取的DataFrame

        Raises:
            Exception: 读取失败
        """
        # 获取参数
        lines = kwargs.get('lines', False)
        orient = kwargs.get('orient', 'records')
        encoding = kwargs.get('encoding', 'utf-8')

        # 检查是否为JSONL格式
        extension = Path(file_path).suffix.lower()
        if extension == '.jsonl':
            lines = True

        try:
            if lines:
                return await self._read_jsonl(file_path, encoding)
            else:
                return await self._read_standard_json(file_path, orient, encoding)

        except Exception as e:
            # 尝试更宽松的读取方式
            return await self._read_flexible(file_path, encoding)

    async def _read_standard_json(
        self,
        file_path: str,
        orient: str,
        encoding: str
    ) -> pd.DataFrame:
        """读取标准JSON文件

        Args:
            file_path: 文件路径
            orient: JSON格式方向
            encoding: 文件编码

        Returns:
            DataFrame
        """
        try:
            # 读取JSON文件
            with open(file_path, 'r', encoding=encoding) as f:
                data = json.load(f)

            # 处理不同的JSON结构
            if isinstance(data, list):
                # 列表格式: [{}, {}, ...]
                df = pd.DataFrame(data)

            elif isinstance(data, dict):
                # 字典格式，尝试多种转换方式
                df = await self._handle_dict_json(data, orient)

            else:
                # 其他格式，包装为单行DataFrame
                df = pd.DataFrame([{'value': data}])

            return df

        except json.JSONDecodeError as e:
            raise Exception(f"JSON解析失败: {str(e)}")
        except Exception as e:
            raise Exception(f"读取标准JSON失败: {str(e)}")

    async def _read_jsonl(self, file_path: str, encoding: str) -> pd.DataFrame:
        """读取JSONL文件（每行一个JSON对象）

        Args:
            file_path: 文件路径
            encoding: 文件编码

        Returns:
            DataFrame
        """
        records = []

        try:
            with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()

                    if not line:  # 跳过空行
                        continue

                    try:
                        record = json.loads(line)
                        records.append(record)
                    except json.JSONDecodeError as e:
                        # 记录错误但继续处理其他行
                        print(f"警告: 第{line_num}行JSON解析失败: {e}")
                        continue

            if not records:
                raise Exception("JSONL文件中没有有效的JSON记录")

            df = pd.DataFrame(records)
            return df

        except Exception as e:
            raise Exception(f"读取JSONL失败: {str(e)}")

    async def _read_flexible(self, file_path: str, encoding: str) -> pd.DataFrame:
        """灵活读取JSON文件（处理格式不规范的情况）

        Args:
            file_path: 文件路径
            encoding: 文件编码

        Returns:
            DataFrame
        """
        try:
            # 尝试读取整个文件
            with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
                content = f.read()

            # 尝试修复常见的JSON格式问题
            content = content.strip()

            # 尝试作为JSONL处理
            if '\n' in content:
                lines = content.split('\n')
                records = []

                for line in lines:
                    line = line.strip()
                    if line:
                        try:
                            record = json.loads(line)
                            records.append(record)
                        except:
                            continue

                if records:
                    return pd.DataFrame(records)

            # 尝试标准JSON解析
            try:
                data = json.loads(content)
                return pd.DataFrame(data if isinstance(data, list) else [data])
            except:
                pass

            # 最后尝试：使用ijson流式解析
            try:
                import ijson
                items = []

                with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
                    for item in ijson.items(f, 'item'):
                        items.append(item)

                if items:
                    return pd.DataFrame(items)

            except ImportError:
                pass

            raise Exception("无法解析JSON文件")

        except Exception as e:
            raise Exception(f"灵活读取JSON失败: {str(e)}")

    async def _handle_dict_json(self, data: Dict, orient: str) -> pd.DataFrame:
        """处理字典格式的JSON

        Args:
            data: 字典数据
            orient: JSON格式方向

        Returns:
            DataFrame
        """
        # 检查是否为pandas导出的格式
        if orient == 'columns' or all(isinstance(v, dict) for v in data.values()):
            # 列格式: {"col1": {"0": "a", "1": "b"}, "col2": {...}}
            try:
                df = pd.DataFrame(data)
                return df
            except:
                pass

        # 检查是否有records键
        if 'records' in data and isinstance(data['records'], list):
            return pd.DataFrame(data['records'])

        # 检查是否有data键
        if 'data' in data and isinstance(data['data'], list):
            return pd.DataFrame(data['data'])

        # 尝试扁平化嵌套字典
        try:
            df = pd.json_normalize(data)
            return df
        except:
            pass

        # 最后：将字典作为单行DataFrame
        return pd.DataFrame([data])

    async def validate(self, file_path: str) -> ValidationResult:
        """验证JSON文件

        Args:
            file_path: 文件路径

        Returns:
            验证结果
        """
        warnings = []

        # 检查文件扩展名
        extension = Path(file_path).suffix.lower()
        if extension not in self.supported_extensions:
            warnings.append(f"文件扩展名不是.json或.jsonl: {extension}")

        try:
            # 尝试读取文件内容
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            # 检查是否为空
            if not content.strip():
                return ValidationResult(
                    valid=False,
                    error="JSON文件为空"
                )

            # 检查是否为JSONL格式
            lines = [line.strip() for line in content.split('\n') if line.strip()]

            if len(lines) > 1:
                # 可能是JSONL格式
                valid_lines = 0
                for line in lines[:5]:  # 检查前5行
                    try:
                        json.loads(line)
                        valid_lines += 1
                    except:
                        pass

                if valid_lines == len(lines[:5]):
                    warnings.append("检测到JSONL格式（每行一个JSON对象）")
                else:
                    warnings.append("文件包含多行但不是JSONL格式，可能格式不规范")
            else:
                # 单行JSON，尝试解析
                try:
                    json.loads(content)
                except json.JSONDecodeError as e:
                    return ValidationResult(
                        valid=False,
                        error=f"JSON格式错误: {str(e)}"
                    )

            # 检查JSON结构
            try:
                data = json.loads(content)

                if isinstance(data, list):
                    if len(data) == 0:
                        warnings.append("JSON数组为空")
                    elif not isinstance(data[0], dict):
                        warnings.append("JSON数组的元素不是对象，将作为单一值处理")

                elif isinstance(data, dict):
                    if len(data) == 0:
                        warnings.append("JSON对象为空")

            except:
                pass

        except Exception as e:
            return ValidationResult(
                valid=False,
                error=f"读取JSON文件失败: {str(e)}"
            )

        return ValidationResult(
            valid=True,
            warnings=warnings
        )

    async def get_info(self, file_path: str) -> Dict[str, Any]:
        """获取JSON文件信息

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

            # 尝试获取JSON结构信息
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                data = json.load(f)

            info["json_type"] = type(data).__name__

            if isinstance(data, list):
                info["array_length"] = len(data)
            elif isinstance(data, dict):
                info["object_keys"] = list(data.keys())

        except Exception as e:
            info["error"] = str(e)

        return info

    def __str__(self) -> str:
        """字符串表示"""
        return f"JSONHandler(extensions={len(self.supported_extensions)})"

    def __repr__(self) -> str:
        """详细表示"""
        return f"JSONHandler(supported_extensions={self.supported_extensions})"