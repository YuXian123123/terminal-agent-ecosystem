"""单元测试 - 数据分析智能体

测试数据分析智能体的核心功能。
"""

import pytest
import asyncio

import pandas as pd
import numpy as np

from src.agents.data_analysis_agent import (
    DataAnalysisAgent,
    StatisticalSummary,
    CorrelationResult,
    DistributionResult
)
from src.core.types import Task, AnalysisType


class TestDataAnalysisAgent:
    """测试数据分析智能体"""

    @pytest.fixture
    def agent(self):
        """创建数据分析智能体实例"""
        return DataAnalysisAgent()

    @pytest.fixture
    def sample_data(self):
        """创建测试数据"""
        np.random.seed(42)
        data = pd.DataFrame({
            'age': [25, 30, 35, 40, 45, 50, 55, 60],
            'salary': [50000, 60000, 70000, 80000, 90000, 100000, 110000, 120000],
            'experience': [2, 5, 8, 12, 15, 18, 22, 25],
            'department': ['技术', '市场', '技术', '市场', '技术', '市场', '技术', '市场']
        })
        return data

    @pytest.mark.asyncio
    async def test_agent_initialization(self, agent):
        """测试智能体初始化"""
        await agent.initialize()

        assert agent.name == "DataAnalysisAgent"
        assert agent._initialized is True
        assert len(agent.capabilities) > 0

    @pytest.mark.asyncio
    async def test_get_capabilities(self, agent):
        """测试获取能力"""
        capabilities = await agent.get_capabilities()

        assert len(capabilities) > 0
        capability = capabilities[0]
        assert capability.name == "数据分析"
        assert "analyze_data" in capability.supported_operations
        assert "descriptive_statistics" in capability.supported_operations

    @pytest.mark.asyncio
    async def test_descriptive_statistics(self, agent, sample_data):
        """测试描述性统计分析"""
        result = await agent.descriptive_statistics(sample_data)

        assert isinstance(result, dict)
        assert "summary" in result
        assert "insights" in result
        assert "recommendations" in result

        # 检查数值列统计
        assert "age" in result["summary"]
        assert "salary" in result["summary"]

        # 检查统计指标
        age_stats = result["summary"]["age"]
        assert "mean" in age_stats
        assert "std" in age_stats
        assert "median" in age_stats

    @pytest.mark.asyncio
    async def test_correlation_analysis(self, agent, sample_data):
        """测试相关性分析"""
        result = await agent.correlation_analysis(sample_data, method="pearson")

        assert isinstance(result, CorrelationResult)
        assert result.method == "pearson"
        assert isinstance(result.correlation_matrix, pd.DataFrame)
        assert isinstance(result.strong_correlations, list)
        assert isinstance(result.insights, list)

        # 检查相关系数矩阵
        assert len(result.correlation_matrix.columns) > 0

    @pytest.mark.asyncio
    async def test_correlation_analysis_with_high_threshold(self, agent, sample_data):
        """测试高阈值相关性分析"""
        # 使用很高的阈值，应该找不到强相关性（salary和experience应该有强相关）
        result = await agent.correlation_analysis(sample_data, threshold=0.99)

        # 可能没有发现强相关性
        assert isinstance(result.strong_correlations, list)

    @pytest.mark.asyncio
    async def test_distribution_analysis(self, agent, sample_data):
        """测试分布分析"""
        result = await agent.distribution_analysis(sample_data, columns=['age', 'salary'])

        assert isinstance(result, dict)
        assert "age" in result
        assert "salary" in result

        # 检查分布结果
        age_distribution = result["age"]
        assert isinstance(age_distribution, DistributionResult)
        assert age_distribution.column == "age"
        assert isinstance(age_distribution.statistics, dict)
        assert isinstance(age_distribution.insights, list)

    @pytest.mark.asyncio
    async def test_aggregation_analysis(self, agent, sample_data):
        """测试聚合分析"""
        result = await agent.aggregation_analysis(
            sample_data,
            group_by=['department'],
            aggregations={
                'salary': ['mean', 'sum', 'count'],
                'age': ['mean', 'min', 'max']
            }
        )

        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

        # 检查聚合结果列
        assert 'department' in result.columns
        assert 'salary_mean' in result.columns

    @pytest.mark.asyncio
    async def test_compare_groups(self, agent, sample_data):
        """测试组间比较"""
        result = await agent.compare_groups(
            sample_data,
            group_column='department',
            value_column='salary'
        )

        assert isinstance(result, dict)
        assert "group_statistics" in result
        assert "comparison" in result
        assert "insights" in result

        # 检查比较结果
        assert "max_group" in result["comparison"]
        assert "min_group" in result["comparison"]

    @pytest.mark.asyncio
    async def test_analyze_data_descriptive(self, agent, sample_data):
        """测试使用描述性统计进行分析"""
        result = await agent.analyze_data(
            sample_data,
            analysis_type=AnalysisType.DESCRIPTIVE
        )

        assert isinstance(result, dict)
        assert "summary" in result

    @pytest.mark.asyncio
    async def test_process_task_descriptive_statistics(self, agent, sample_data):
        """测试处理描述性统计任务"""
        await agent.initialize()

        task = Task(
            task_id="test_task_001",
            agent_id=agent.agent_id,
            operation="descriptive_statistics",
            parameters={},
            data=sample_data
        )

        result = await agent.execute_task(task)

        assert result.success is True
        assert result.statistics is not None

    @pytest.mark.asyncio
    async def test_process_task_correlation_analysis(self, agent, sample_data):
        """测试处理相关性分析任务"""
        await agent.initialize()

        task = Task(
            task_id="test_task_002",
            agent_id=agent.agent_id,
            operation="correlation_analysis",
            parameters={"method": "pearson"},
            data=sample_data
        )

        result = await agent.execute_task(task)

        assert result.success is True

    @pytest.mark.asyncio
    async def test_process_task_unsupported_operation(self, agent, sample_data):
        """测试不支持的操作"""
        await agent.initialize()

        task = Task(
            task_id="test_task_003",
            agent_id=agent.agent_id,
            operation="unsupported_operation",
            parameters={},
            data=sample_data
        )

        result = await agent.execute_task(task)

        assert result.success is False
        assert "不支持" in result.error or "unsupported" in result.error.lower()


class TestStatisticalSummary:
    """测试统计摘要"""

    def test_statistical_summary_creation(self):
        """测试统计摘要创建"""
        summary = StatisticalSummary(
            count=100,
            mean=50.5,
            std=10.2,
            min=20.0,
            max=80.0,
            median=50.0
        )

        assert summary.count == 100
        assert summary.mean == 50.5
        assert summary.std == 10.2


class TestCorrelationResult:
    """测试相关性分析结果"""

    def test_correlation_result_creation(self):
        """测试相关性结果创建"""
        import pandas as pd

        corr_matrix = pd.DataFrame({
            'a': [1.0, 0.8],
            'b': [0.8, 1.0]
        })

        result = CorrelationResult(
            method="pearson",
            correlation_matrix=corr_matrix,
            strong_correlations=[],
            insights=["测试洞察"]
        )

        assert result.method == "pearson"
        assert len(result.insights) == 1


class TestDistributionResult:
    """测试分布分析结果"""

    def test_distribution_result_creation(self):
        """测试分布结果创建"""
        result = DistributionResult(
            column="test_col",
            distribution_type="正态分布",
            statistics={"mean": 50.0},
            insights=["测试洞察"]
        )

        assert result.column == "test_col"
        assert result.distribution_type == "正态分布"
        assert len(result.insights) == 1


class TestDistributionIdentification:
    """测试分布识别"""

    @pytest.fixture
    def agent(self):
        return DataAnalysisAgent()

    def test_identify_normal_distribution(self, agent):
        """测试识别正态分布"""
        dist_type = agent._identify_distribution(
            skewness=0.1,  # 接近0
            kurtosis=2.5  # 在正常范围内
        )

        assert "正态" in dist_type or "对称" in dist_type

    def test_identify_right_skewed_distribution(self, agent):
        """测试识别右偏分布"""
        dist_type = agent._identify_distribution(
            skewness=1.5,  # 明显右偏
            kurtosis=0.0
        )

        assert "右偏" in dist_type

    def test_identify_left_skewed_distribution(self, agent):
        """测试识别左偏分布"""
        dist_type = agent._identify_distribution(
            skewness=-1.5,  # 明显左偏
            kurtosis=0.0
        )

        assert "左偏" in dist_type


class TestEdgeCases:
    """测试边界情况"""

    @pytest.fixture
    def agent(self):
        return DataAnalysisAgent()

    @pytest.fixture
    def empty_data(self):
        """空数据"""
        return pd.DataFrame()

    @pytest.fixture
    def single_column_data(self):
        """单列数据"""
        return pd.DataFrame({'col1': [1, 2, 3]})

    @pytest.mark.asyncio
    async def test_descriptive_statistics_empty_data(self, agent, empty_data):
        """测试空数据的描述性统计"""
        result = await agent.descriptive_statistics(empty_data)

        assert isinstance(result, dict)
        assert len(result["summary"]) == 0

    @pytest.mark.asyncio
    async def test_correlation_analysis_insufficient_columns(self, agent, single_column_data):
        """测试相关性分析列数不足"""
        with pytest.raises(ValueError):
            await agent.correlation_analysis(single_column_data)

    @pytest.mark.asyncio
    async def test_aggregation_analysis_invalid_column(self, agent):
        """测试聚合分析无效列"""
        data = pd.DataFrame({'col1': [1, 2, 3]})

        with pytest.raises(ValueError):
            await agent.aggregation_analysis(
                data,
                group_by=['nonexistent_col'],
                aggregations={'col1': ['mean']}
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])