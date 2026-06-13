"""数据分析智能体

专门负责数据分析和统计的专家智能体。
"""

import asyncio
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd
import numpy as np

from src.core.agent_base import ExpertAgent
from src.core.types import Task, TaskResult, AgentCapability, FileFormat
from src.core.types import Analysis, AnalysisType


@dataclass
class StatisticalSummary:
    """统计摘要"""
    count: int
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    q25: Optional[float] = None
    median: Optional[float] = None
    q75: Optional[float] = None
    max: Optional[float] = None
    mode: Optional[Any] = None
    unique_count: Optional[int] = None


@dataclass
class CorrelationResult:
    """相关性分析结果"""
    method: str
    correlation_matrix: pd.DataFrame
    strong_correlations: List[Dict[str, Any]]
    insights: List[str]


@dataclass
class DistributionResult:
    """分布分析结果"""
    column: str
    distribution_type: str
    statistics: Dict[str, Any]
    histogram_data: Optional[Dict[str, Any]] = None
    insights: List[str] = field(default_factory=list)


class DataAnalysisAgent(ExpertAgent):
    """数据分析智能体

    专门负责数据分析和统计的专家智能体。
    提供全面的数据分析功能。
    """

    def __init__(self, agent_id: Optional[str] = None):
        super().__init__(agent_id=agent_id, name="DataAnalysisAgent")

    async def initialize(self) -> None:
        """初始化智能体"""
        await super().initialize()

    async def process_task(self, task: Task) -> TaskResult:
        """处理数据分析任务"""
        operation = task.operation
        parameters = task.parameters
        data = task.data

        try:
            if operation == "analyze_data":
                result = await self.analyze_data(data, **parameters)
            elif operation == "descriptive_statistics":
                result = await self.descriptive_statistics(data, **parameters)
            elif operation == "correlation_analysis":
                result = await self.correlation_analysis(data, **parameters)
            elif operation == "distribution_analysis":
                result = await self.distribution_analysis(data, **parameters)
            elif operation == "aggregation_analysis":
                result = await self.aggregation_analysis(data, **parameters)
            elif operation == "compare_groups":
                result = await self.compare_groups(data, **parameters)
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
                data=result if isinstance(result, pd.DataFrame) else None,
                statistics={"result": result if not isinstance(result, pd.DataFrame) else None},
            )

        except Exception as e:
            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=False,
                error=f"数据分析失败: {str(e)}"
            )

    async def get_capabilities(self) -> List[AgentCapability]:
        """获取智能体能力描述"""
        return [
            AgentCapability(
                name="数据分析",
                description="执行全面的数据分析和统计",
                input_formats=[FileFormat.CSV, FileFormat.JSON, FileFormat.EXCEL],
                output_formats=[FileFormat.CSV, FileFormat.JSON],
                supported_operations=[
                    "analyze_data",
                    "descriptive_statistics",
                    "correlation_analysis",
                    "distribution_analysis",
                    "aggregation_analysis",
                    "compare_groups"
                ]
            )
        ]

    async def analyze_data(
        self,
        data: pd.DataFrame,
        analysis_type: AnalysisType = AnalysisType.DESCRIPTIVE,
        **kwargs
    ) -> Dict[str, Any]:
        """执行数据分析

        Args:
            data: 要分析的DataFrame
            analysis_type: 分析类型
            **kwargs: 额外参数

        Returns:
            分析结果字典
        """
        if analysis_type == AnalysisType.DESCRIPTIVE:
            return await self.descriptive_statistics(data, **kwargs)
        elif analysis_type == AnalysisType.CORRELATION:
            return await self.correlation_analysis(data, **kwargs)
        elif analysis_type == AnalysisType.DISTRIBUTION:
            return await self.distribution_analysis(data, **kwargs)
        elif analysis_type == AnalysisType.AGGREGATION:
            return await self.aggregation_analysis(data, **kwargs)
        else:
            return await self.descriptive_statistics(data, **kwargs)

    async def descriptive_statistics(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """描述性统计分析

        Args:
            data: DataFrame
            columns: 要分析的列，None表示所有数值列

        Returns:
            描述性统计结果
        """
        # 如果没有指定列，使用所有数值列
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns.tolist()

        results = {
            "summary": {},
            "insights": [],
            "recommendations": []
        }

        # 计算每列的统计信息
        for col in columns:
            if col not in data.columns:
                continue

            col_data = data[col]

            if pd.api.types.is_numeric_dtype(col_data):
                # 数值列统计
                stats = col_data.describe()

                summary = StatisticalSummary(
                    count=int(stats['count']),
                    mean=float(stats['mean']),
                    std=float(stats['std']),
                    min=float(stats['min']),
                    q25=float(stats['25%']),
                    median=float(stats['50%']),
                    q75=float(stats['75%']),
                    max=float(stats['max'])
                )

                # 计算众数
                mode_result = col_data.mode()
                if len(mode_result) > 0:
                    summary.mode = float(mode_result.iloc[0])

                # 计算唯一值数量
                summary.unique_count = int(col_data.nunique())

                results["summary"][col] = {
                    "count": summary.count,
                    "mean": summary.mean,
                    "std": summary.std,
                    "min": summary.min,
                    "q25": summary.q25,
                    "median": summary.median,
                    "q75": summary.q75,
                    "max": summary.max,
                    "mode": summary.mode,
                    "unique_count": summary.unique_count
                }

                # 生成洞察
                if summary.std == 0:
                    results["insights"].append(f"列 '{col}' 的标准差为0，数据没有变化")

                if summary.unique_count == summary.count:
                    results["insights"].append(f"列 '{col}' 的所有值都是唯一的")

            else:
                # 分类列统计
                value_counts = col_data.value_counts()

                results["summary"][col] = {
                    "count": len(col_data),
                    "unique_count": int(col_data.nunique()),
                    "most_frequent": str(value_counts.index[0]) if len(value_counts) > 0 else None,
                    "frequency": int(value_counts.iloc[0]) if len(value_counts) > 0 else 0
                }

        # 生成建议
        if len(results["summary"]) == 0:
            results["recommendations"].append("没有找到数值列进行分析")

        return results

    async def correlation_analysis(
        self,
        data: pd.DataFrame,
        method: str = "pearson",
        threshold: float = 0.7
    ) -> CorrelationResult:
        """相关性分析

        Args:
            data: DataFrame
            method: 相关性计算方法 ('pearson', 'spearman', 'kendall')
            threshold: 强相关性阈值

        Returns:
            相关性分析结果
        """
        # 只选择数值列
        numeric_data = data.select_dtypes(include=[np.number])

        if len(numeric_data.columns) < 2:
            raise ValueError("需要至少2个数值列才能进行相关性分析")

        # 计算相关系数矩阵
        correlation_matrix = numeric_data.corr(method=method)

        # 找出强相关性
        strong_correlations = []

        for i in range(len(correlation_matrix.columns)):
            for j in range(i + 1, len(correlation_matrix.columns)):
                col1 = correlation_matrix.columns[i]
                col2 = correlation_matrix.columns[j]
                corr_value = correlation_matrix.iloc[i, j]

                if abs(corr_value) >= threshold:
                    strong_correlations.append({
                        "column1": col1,
                        "column2": col2,
                        "correlation": float(corr_value),
                        "strength": "强正相关" if corr_value > 0 else "强负相关"
                    })

        # 生成洞察
        insights = []

        if len(strong_correlations) > 0:
            insights.append(f"发现 {len(strong_correlations)} 对强相关性变量")

            for corr in strong_correlations[:3]:  # 只显示前3个
                insights.append(
                    f"'{corr['column1']}' 和 '{corr['column2']}' 的相关系数为 {corr['correlation']:.3f} ({corr['strength']})"
                )
        else:
            insights.append("没有发现强相关性变量")

        return CorrelationResult(
            method=method,
            correlation_matrix=correlation_matrix,
            strong_correlations=strong_correlations,
            insights=insights
        )

    async def distribution_analysis(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None,
        bins: int = 10
    ) -> Dict[str, DistributionResult]:
        """分布分析

        Args:
            data: DataFrame
            columns: 要分析的列
            bins: 直方图箱数

        Returns:
            分布分析结果
        """
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns.tolist()

        results = {}

        for col in columns:
            if col not in data.columns:
                continue

            col_data = data[col]

            if pd.api.types.is_numeric_dtype(col_data):
                # 计算统计信息
                stats = {
                    "mean": float(col_data.mean()),
                    "median": float(col_data.median()),
                    "std": float(col_data.std()),
                    "skewness": float(col_data.skew()),
                    "kurtosis": float(col_data.kurtosis())
                }

                # 判断分布类型
                distribution_type = self._identify_distribution(
                    stats["skewness"],
                    stats["kurtosis"]
                )

                # 计算直方图数据
                hist, bin_edges = np.histogram(col_data.dropna(), bins=bins)

                histogram_data = {
                    "counts": hist.tolist(),
                    "bin_edges": bin_edges.tolist()
                }

                # 生成洞察
                insights = []

                if abs(stats["skewness"]) > 1:
                    if stats["skewness"] > 0:
                        insights.append("数据呈现右偏分布（正偏）")
                    else:
                        insights.append("数据呈现左偏分布（负偏）")
                else:
                    insights.append("数据分布相对对称")

                if abs(stats["kurtosis"]) > 3:
                    if stats["kurtosis"] > 0:
                        insights.append("数据具有尖峰分布")
                    else:
                        insights.append("数据具有平峰分布")

                results[col] = DistributionResult(
                    column=col,
                    distribution_type=distribution_type,
                    statistics=stats,
                    histogram_data=histogram_data,
                    insights=insights
                )

        return results

    async def aggregation_analysis(
        self,
        data: pd.DataFrame,
        group_by: List[str],
        aggregations: Dict[str, List[str]],
        **kwargs
    ) -> pd.DataFrame:
        """聚合分析

        Args:
            data: DataFrame
            group_by: 分组列
            aggregations: 聚合操作 {'列名': ['mean', 'sum', ...]}

        Returns:
            聚合结果DataFrame
        """
        # 验证分组列存在
        for col in group_by:
            if col not in data.columns:
                raise ValueError(f"分组列 '{col}' 不存在")

        # 验证聚合列存在
        for col in aggregations.keys():
            if col not in data.columns:
                raise ValueError(f"聚合列 '{col}' 不存在")

        # 执行分组聚合
        grouped = data.groupby(group_by)

        result = grouped.agg(aggregations)

        # 扁平化列名
        result.columns = ['_'.join(col).strip() for col in result.columns.values]
        result = result.reset_index()

        return result

    async def compare_groups(
        self,
        data: pd.DataFrame,
        group_column: str,
        value_column: str
    ) -> Dict[str, Any]:
        """组间比较分析

        Args:
            data: DataFrame
            group_column: 分组列名
            value_column: 数值列名

        Returns:
            组间比较结果
        """
        if group_column not in data.columns:
            raise ValueError(f"分组列 '{group_column}' 不存在")

        if value_column not in data.columns:
            raise ValueError(f"数值列 '{value_column}' 不存在")

        # 按组计算统计信息
        group_stats = data.groupby(group_column)[value_column].agg([
            'count', 'mean', 'std', 'min', 'max'
        ])

        results = {
            "group_statistics": group_stats.to_dict(),
            "comparison": {},
            "insights": []
        }

        # 找出最大和最小的组
        max_group = group_stats['mean'].idxmax()
        min_group = group_stats['mean'].idxmin()

        results["comparison"]["max_group"] = {
            "name": str(max_group),
            "mean": float(group_stats.loc[max_group, 'mean'])
        }

        results["comparison"]["min_group"] = {
            "name": str(min_group),
            "mean": float(group_stats.loc[min_group, 'mean'])
        }

        # 生成洞察
        max_mean = group_stats['mean'].max()
        min_mean = group_stats['mean'].min()
        difference = max_mean - min_mean

        results["insights"].append(
            f"组 '{max_group}' 的平均值最高: {max_mean:.2f}"
        )
        results["insights"].append(
            f"组 '{min_group}' 的平均值最低: {min_mean:.2f}"
        )
        results["insights"].append(
            f"组间差异: {difference:.2f}"
        )

        return results

    def _identify_distribution(self, skewness: float, kurtosis: float) -> str:
        """识别分布类型

        Args:
            skewness: 偏度
            kurtosis: 峰度

        Returns:
            分布类型描述
        """
        # 根据偏度和峰度判断分布类型
        if abs(skewness) < 0.5 and abs(kurtosis) < 3:
            return "近似正态分布"
        elif skewness > 1:
            return "右偏分布"
        elif skewness < -1:
            return "左偏分布"
        elif kurtosis > 3:
            return "尖峰分布"
        elif kurtosis < -3:
            return "平峰分布"
        else:
            return "一般分布"

    def __str__(self) -> str:
        """字符串表示"""
        return f"DataAnalysisAgent(id={self.agent_id})"

    def __repr__(self) -> str:
        """详细表示"""
        return (
            f"DataAnalysisAgent(agent_id={self.agent_id!r}, "
            f"capabilities={len(self.capabilities)})"
        )