"""数据清洗智能体

专门负责数据清洗和质量控制的专家智能体。
"""

import asyncio
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field

import pandas as pd
import numpy as np

from src.core.agent_base import ExpertAgent
from src.core.types import Task, TaskResult, AgentCapability, FileFormat
from src.core.types import MissingValueStrategy, CleanConfig


@dataclass
class DataQualityReport:
    """数据质量报告"""
    total_rows: int
    total_columns: int
    missing_values: Dict[str, int]
    duplicate_rows: int
    outliers: Dict[str, int]
    data_types: Dict[str, str]
    quality_score: float  # 0-100分
    issues: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)


class DataCleaningAgent(ExpertAgent):
    """数据清洗智能体

    专门负责数据清洗和质量控制的专家智能体。
    实现智能化的数据清洗流程。
    """

    def __init__(self, agent_id: Optional[str] = None):
        super().__init__(agent_id=agent_id, name="DataCleaningAgent")

    async def initialize(self) -> None:
        """初始化智能体"""
        await super().initialize()

    async def process_task(self, task: Task) -> TaskResult:
        """处理数据清洗任务"""
        operation = task.operation
        parameters = task.parameters
        data = task.data

        try:
            if operation == "clean_data":
                result_data = await self.clean_data(data, **parameters)
            elif operation == "assess_quality":
                result_data = await self.assess_quality(data)
            elif operation == "handle_missing_values":
                result_data = await self.handle_missing_values(data, **parameters)
            elif operation == "remove_duplicates":
                result_data = await self.remove_duplicates(data, **parameters)
            elif operation == "detect_outliers":
                result_data = await self.detect_outliers(data, **parameters)
            elif operation == "standardize_formats":
                result_data = await self.standardize_formats(data, **parameters)
            else:
                return TaskResult(
                    task_id=task.task_id,
                    agent_id=self.agent_id,
                    success=False,
                    error=f"不支持的操作: {operation}"
                )

            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=True,
                data=result_data,
                statistics={"operation": operation}
            )

        except Exception as e:
            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=False,
                error=f"数据清洗失败: {str(e)}"
            )

    async def get_capabilities(self) -> List[AgentCapability]:
        """获取智能体能力描述"""
        return [
            AgentCapability(
                name="数据清洗",
                description="执行完整的数据清洗流程",
                input_formats=[FileFormat.CSV, FileFormat.JSON, FileFormat.EXCEL],
                output_formats=[FileFormat.CSV, FileFormat.JSON],
                supported_operations=[
                    "clean_data",
                    "assess_quality",
                    "handle_missing_values",
                    "remove_duplicates",
                    "detect_outliers",
                    "standardize_formats"
                ]
            )
        ]

    async def assess_quality(self, data: pd.DataFrame) -> DataQualityReport:
        """评估数据质量

        Args:
            data: 要评估的DataFrame

        Returns:
            数据质量报告
        """
        issues = []
        recommendations = []

        # 基本统计
        total_rows = len(data)
        total_columns = len(data.columns)

        # 缺失值分析
        missing_values = data.isnull().sum().to_dict()
        total_missing = sum(missing_values.values())
        missing_percentage = (total_missing / (total_rows * total_columns)) * 100

        if missing_percentage > 20:
            issues.append(f"缺失值比例过高: {missing_percentage:.2f}%")
            recommendations.append("建议使用缺失值填充或删除策略")

        # 重复行分析
        duplicate_rows = data.duplicated().sum()
        duplicate_percentage = (duplicate_rows / total_rows) * 100

        if duplicate_percentage > 5:
            issues.append(f"重复行比例: {duplicate_percentage:.2f}%")
            recommendations.append("建议进行去重处理")

        # 异常值检测
        outliers = {}
        for col in data.select_dtypes(include=[np.number]).columns:
            outlier_count = await self._detect_outliers_in_column(data[col])
            outliers[col] = outlier_count

            if outlier_count > 0:
                outlier_percentage = (outlier_count / total_rows) * 100
                if outlier_percentage > 5:
                    issues.append(f"列 '{col}' 异常值比例: {outlier_percentage:.2f}%")

        # 数据类型分析
        data_types = {col: str(dtype) for col, dtype in data.dtypes.items()}

        # 计算质量分数
        quality_score = self._calculate_quality_score(
            missing_percentage,
            duplicate_percentage,
            outliers,
            total_rows
        )

        # 生成建议
        if quality_score < 70:
            recommendations.append("数据质量较差，建议进行全面的数据清洗")
        elif quality_score < 85:
            recommendations.append("数据质量一般，建议进行部分清洗")
        else:
            recommendations.append("数据质量良好，可以进行下一步分析")

        return DataQualityReport(
            total_rows=total_rows,
            total_columns=total_columns,
            missing_values=missing_values,
            duplicate_rows=duplicate_rows,
            outliers=outliers,
            data_types=data_types,
            quality_score=quality_score,
            issues=issues,
            recommendations=recommendations
        )

    async def clean_data(
        self,
        data: pd.DataFrame,
        config: Optional[CleanConfig] = None
    ) -> pd.DataFrame:
        """执行完整的数据清洗流程

        Args:
            data: 要清洗的DataFrame
            config: 清洗配置

        Returns:
            清洗后的DataFrame
        """
        if config is None:
            # 使用默认配置
            config = CleanConfig(
                handle_missing=True,
                remove_duplicates=True,
                convert_types=True,
                format_data=True
            )

        cleaned_data = data.copy()

        # 1. 处理缺失值
        if config.handle_missing:
            cleaned_data = await self.handle_missing_values(
                cleaned_data,
                strategy=config.missing_strategy
            )

        # 2. 去重
        if config.remove_duplicates:
            cleaned_data = await self.remove_duplicates(
                cleaned_data,
                columns=config.duplicate_columns
            )

        # 3. 类型转换
        if config.convert_types:
            cleaned_data = await self._convert_data_types(
                cleaned_data,
                type_mapping=config.type_mapping
            )

        # 4. 格式标准化
        if config.format_data:
            cleaned_data = await self._standardize_formats_internal(
                cleaned_data,
                rules=config.format_rules
            )

        return cleaned_data

    async def handle_missing_values(
        self,
        data: pd.DataFrame,
        strategy: MissingValueStrategy = MissingValueStrategy.FILL,
        fill_value: Optional[Any] = None,
        columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """处理缺失值

        Args:
            data: DataFrame
            strategy: 处理策略
            fill_value: 填充值
            columns: 指定列，None表示所有列

        Returns:
            处理后的DataFrame
        """
        cleaned_data = data.copy()

        # 如果没有指定列，处理所有列
        if columns is None:
            columns = cleaned_data.columns.tolist()

        for col in columns:
            if col not in cleaned_data.columns:
                continue

            missing_count = cleaned_data[col].isnull().sum()

            if missing_count == 0:
                continue

            if strategy == MissingValueStrategy.DROP:
                # 删除包含缺失值的行
                cleaned_data = cleaned_data.dropna(subset=[col])

            elif strategy == MissingValueStrategy.FILL:
                # 填充缺失值
                if fill_value is not None:
                    cleaned_data[col] = cleaned_data[col].fillna(fill_value)
                else:
                    # 根据数据类型智能填充
                    if pd.api.types.is_numeric_dtype(cleaned_data[col]):
                        # 数值类型：使用中位数填充
                        median_value = cleaned_data[col].median()
                        cleaned_data[col] = cleaned_data[col].fillna(median_value)
                    elif pd.api.types.is_string_dtype(cleaned_data[col]):
                        # 字符串类型：使用众数或空字符串
                        mode_value = cleaned_data[col].mode()
                        fill_val = mode_value.iloc[0] if len(mode_value) > 0 else ""
                        cleaned_data[col] = cleaned_data[col].fillna(fill_val)
                    else:
                        # 其他类型：使用空字符串
                        cleaned_data[col] = cleaned_data[col].fillna("")

            elif strategy == MissingValueStrategy.IGNORE:
                # 忽略缺失值
                pass

        return cleaned_data

    async def remove_duplicates(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None,
        keep: str = "first"
    ) -> pd.DataFrame:
        """删除重复行

        Args:
            data: DataFrame
            columns: 用于判断重复的列，None表示所有列
            keep: 保留哪个重复项 ('first', 'last', False)

        Returns:
            去重后的DataFrame
        """
        cleaned_data = data.copy()

        # 如果指定了列，但列表为空，则使用所有列
        if columns is not None and len(columns) == 0:
            columns = None

        # 删除完全相同的行
        before_count = len(cleaned_data)
        cleaned_data = cleaned_data.drop_duplicates(subset=columns, keep=keep)
        after_count = len(cleaned_data)

        removed_count = before_count - after_count

        return cleaned_data

    async def detect_outliers(
        self,
        data: pd.DataFrame,
        method: str = "iqr",
        threshold: float = 1.5
    ) -> Dict[str, List[int]]:
        """检测异常值

        Args:
            data: DataFrame
            method: 检测方法 ('iqr', 'zscore')
            threshold: 阈值

        Returns:
            字典：列名 -> 异常值索引列表
        """
        outliers = {}

        for col in data.select_dtypes(include=[np.number]).columns:
            outlier_indices = []

            if method == "iqr":
                # 使用IQR方法
                Q1 = data[col].quantile(0.25)
                Q3 = data[col].quantile(0.75)
                IQR = Q3 - Q1

                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR

                outlier_indices = data[
                    (data[col] < lower_bound) | (data[col] > upper_bound)
                ].index.tolist()

            elif method == "zscore":
                # 使用Z-score方法
                mean = data[col].mean()
                std = data[col].std()

                if std != 0:
                    z_scores = np.abs((data[col] - mean) / std)
                    outlier_indices = data[z_scores > threshold].index.tolist()

            outliers[col] = outlier_indices

        return outliers

    async def standardize_formats(
        self,
        data: pd.DataFrame,
        format_rules: Optional[Dict[str, Any]] = None
    ) -> pd.DataFrame:
        """标准化数据格式

        Args:
            data: DataFrame
            format_rules: 格式规则

        Returns:
            标准化后的DataFrame
        """
        cleaned_data = data.copy()

        # 字符串列：去除首尾空格
        for col in cleaned_data.select_dtypes(include=['object']).columns:
            cleaned_data[col] = cleaned_data[col].astype(str).str.strip()

        # 列名标准化：转小写，空格替换为下划线
        cleaned_data.columns = [
            col.lower().replace(' ', '_').replace('-', '_')
            for col in cleaned_data.columns
        ]

        return cleaned_data

    async def _convert_data_types(
        self,
        data: pd.DataFrame,
        type_mapping: Optional[Dict[str, str]] = None
    ) -> pd.DataFrame:
        """转换数据类型

        Args:
            data: DataFrame
            type_mapping: 列名 -> 数据类型映射

        Returns:
            类型转换后的DataFrame
        """
        cleaned_data = data.copy()

        if type_mapping:
            for col, dtype in type_mapping.items():
                if col in cleaned_data.columns:
                    try:
                        cleaned_data[col] = cleaned_data[col].astype(dtype)
                    except Exception:
                        pass

        # 自动类型推断
        for col in cleaned_data.columns:
            if cleaned_data[col].dtype == 'object':
                # 尝试转换为数值
                try:
                    cleaned_data[col] = pd.to_numeric(cleaned_data[col], errors='ignore')
                except Exception:
                    pass

        return cleaned_data

    async def _standardize_formats_internal(
        self,
        data: pd.DataFrame,
        rules: Optional[Dict[str, Any]] = None
    ) -> pd.DataFrame:
        """内部格式标准化方法"""
        return await self.standardize_formats(data, rules)

    async def _detect_outliers_in_column(self, column: pd.Series) -> int:
        """检测单列中的异常值数量"""
        try:
            Q1 = column.quantile(0.25)
            Q3 = column.quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outliers = column[(column < lower_bound) | (column > upper_bound)]
            return len(outliers)

        except Exception:
            return 0

    def _calculate_quality_score(
        self,
        missing_percentage: float,
        duplicate_percentage: float,
        outliers: Dict[str, int],
        total_rows: int
    ) -> float:
        """计算数据质量分数

        Args:
            missing_percentage: 缺失值百分比
            duplicate_percentage: 重复值百分比
            outliers: 异常值字典
            total_rows: 总行数

        Returns:
            质量分数 (0-100)
        """
        # 基础分100分
        score = 100.0

        # 缺失值扣分 (最多扣30分)
        score -= min(missing_percentage * 1.5, 30)

        # 重复值扣分 (最多扣20分)
        score -= min(duplicate_percentage * 2, 20)

        # 异常值扣分 (最多扣20分)
        total_outliers = sum(outliers.values())
        if total_rows > 0:
            outlier_percentage = (total_outliers / total_rows) * 100
            score -= min(outlier_percentage * 1, 20)

        # 数据类型一致性加分 (最多10分)
        # 这里简化处理，实际可以更复杂

        return max(score, 0.0)

    def __str__(self) -> str:
        """字符串表示"""
        return f"DataCleaningAgent(id={self.agent_id})"

    def __repr__(self) -> str:
        """详细表示"""
        return (
            f"DataCleaningAgent(agent_id={self.agent_id!r}, "
            f"capabilities={len(self.capabilities)})"
        )