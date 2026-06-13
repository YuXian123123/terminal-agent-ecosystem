"""单元测试 - 数据清洗智能体

测试数据清洗智能体的核心功能。
"""

import pytest
import asyncio
from unittest.mock import Mock

import pandas as pd
import numpy as np

from src.agents.data_cleaning_agent import DataCleaningAgent, DataQualityReport
from src.core.types import Task, CleanConfig, MissingValueStrategy


class TestDataCleaningAgent:
    """测试数据清洗智能体"""

    @pytest.fixture
    def agent(self):
        """创建数据清洗智能体实例"""
        return DataCleaningAgent()

    @pytest.fixture
    def sample_data(self):
        """创建测试数据"""
        data = pd.DataFrame({
            'name': ['张三', '李四', '王五', None, '赵六'],
            'age': [25, 30, None, 35, 40],
            'salary': [50000, 60000, 55000, 1000000, 70000],  # 包含异常值
            'city': ['北京', '上海', '深圳', '广州', '广州']  # 包含重复
        })
        return data

    @pytest.mark.asyncio
    async def test_agent_initialization(self, agent):
        """测试智能体初始化"""
        await agent.initialize()

        assert agent.name == "DataCleaningAgent"
        assert agent._initialized is True
        assert len(agent.capabilities) > 0

    @pytest.mark.asyncio
    async def test_get_capabilities(self, agent):
        """测试获取能力"""
        capabilities = await agent.get_capabilities()

        assert len(capabilities) > 0
        capability = capabilities[0]
        assert capability.name == "数据清洗"
        assert "clean_data" in capability.supported_operations
        assert "assess_quality" in capability.supported_operations

    @pytest.mark.asyncio
    async def test_assess_quality(self, agent, sample_data):
        """测试数据质量评估"""
        report = await agent.assess_quality(sample_data)

        assert isinstance(report, DataQualityReport)
        assert report.total_rows == 5
        assert report.total_columns == 4
        assert report.quality_score >= 0
        assert report.quality_score <= 100
        assert isinstance(report.issues, list)
        assert isinstance(report.recommendations, list)

        # 检查缺失值统计
        assert 'name' in report.missing_values
        assert 'age' in report.missing_values
        assert report.missing_values['name'] == 1
        assert report.missing_values['age'] == 1

    @pytest.mark.asyncio
    async def test_handle_missing_values_drop(self, agent, sample_data):
        """测试删除缺失值"""
        cleaned_data = await agent.handle_missing_values(
            sample_data,
            strategy=MissingValueStrategy.DROP
        )

        # 应该删除包含缺失值的行
        assert len(cleaned_data) < len(sample_data)
        assert cleaned_data.isnull().sum().sum() == 0

    @pytest.mark.asyncio
    async def test_handle_missing_values_fill(self, agent, sample_data):
        """测试填充缺失值"""
        cleaned_data = await agent.handle_missing_values(
            sample_data,
            strategy=MissingValueStrategy.FILL
        )

        # 检查是否填充了缺失值
        assert cleaned_data.isnull().sum().sum() == 0
        assert len(cleaned_data) == len(sample_data)

    @pytest.mark.asyncio
    async def test_remove_duplicates(self, agent, sample_data):
        """测试删除重复行"""
        # 添加完全重复的行
        data_with_duplicates = pd.concat([sample_data, sample_data.iloc[[0]]], ignore_index=True)

        cleaned_data = await agent.remove_duplicates(data_with_duplicates)

        # 应该删除重复行
        assert len(cleaned_data) < len(data_with_duplicates)

    @pytest.mark.asyncio
    async def test_detect_outliers(self, agent, sample_data):
        """测试异常值检测"""
        outliers = await agent.detect_outliers(sample_data, method="iqr")

        assert isinstance(outliers, dict)
        # salary列应该检测出异常值 (1000000)
        assert 'salary' in outliers
        assert len(outliers['salary']) > 0

    @pytest.mark.asyncio
    async def test_standardize_formats(self, agent, sample_data):
        """测试格式标准化"""
        # 添加一些需要标准化的数据
        sample_data['Name'] = sample_data['name']  # 添加大写列名

        cleaned_data = await agent.standardize_formats(sample_data)

        # 检查列名是否标准化（转小写）
        assert all(col == col.lower().replace(' ', '_') for col in cleaned_data.columns)

    @pytest.mark.asyncio
    async def test_clean_data_default_config(self, agent, sample_data):
        """测试使用默认配置清洗数据"""
        cleaned_data = await agent.clean_data(sample_data)

        # 检查数据是否被清洗
        assert isinstance(cleaned_data, pd.DataFrame)
        assert len(cleaned_data) > 0

    @pytest.mark.asyncio
    async def test_clean_data_custom_config(self, agent, sample_data):
        """测试使用自定义配置清洗数据"""
        config = CleanConfig(
            handle_missing=True,
            remove_duplicates=False,  # 不去重
            convert_types=False,
            format_data=False
        )

        cleaned_data = await agent.clean_data(sample_data, config=config)

        assert isinstance(cleaned_data, pd.DataFrame)

    @pytest.mark.asyncio
    async def test_process_task_assess_quality(self, agent, sample_data):
        """测试处理质量评估任务"""
        await agent.initialize()

        task = Task(
            task_id="test_task_001",
            agent_id=agent.agent_id,
            operation="assess_quality",
            parameters={},
            data=sample_data
        )

        result = await agent.execute_task(task)

        assert result.success is True
        assert result.data is not None

    @pytest.mark.asyncio
    async def test_process_task_clean_data(self, agent, sample_data):
        """测试处理数据清洗任务"""
        await agent.initialize()

        task = Task(
            task_id="test_task_002",
            agent_id=agent.agent_id,
            operation="clean_data",
            parameters={},
            data=sample_data
        )

        result = await agent.execute_task(task)

        assert result.success is True
        assert isinstance(result.data, pd.DataFrame)

    @pytest.mark.asyncio
    async def test_process_task_handle_missing_values(self, agent, sample_data):
        """测试处理缺失值处理任务"""
        await agent.initialize()

        task = Task(
            task_id="test_task_003",
            agent_id=agent.agent_id,
            operation="handle_missing_values",
            parameters={"strategy": "fill"},
            data=sample_data
        )

        result = await agent.execute_task(task)

        assert result.success is True
        assert result.data.isnull().sum().sum() == 0

    @pytest.mark.asyncio
    async def test_process_task_unsupported_operation(self, agent, sample_data):
        """测试不支持的操作"""
        await agent.initialize()

        task = Task(
            task_id="test_task_004",
            agent_id=agent.agent_id,
            operation="unsupported_operation",
            parameters={},
            data=sample_data
        )

        result = await agent.execute_task(task)

        assert result.success is False
        # 检查错误信息中包含"不支持"相关内容
        assert "不支持" in result.error or "unsupported" in result.error.lower()


class TestDataQualityReport:
    """测试数据质量报告"""

    def test_report_creation(self):
        """测试报告创建"""
        report = DataQualityReport(
            total_rows=100,
            total_columns=5,
            missing_values={'col1': 10, 'col2': 5},
            duplicate_rows=3,
            outliers={'col1': 2},
            data_types={'col1': 'int64', 'col2': 'object'},
            quality_score=85.5,
            issues=['缺失值过多'],
            recommendations=['建议进行缺失值处理']
        )

        assert report.total_rows == 100
        assert report.total_columns == 5
        assert report.quality_score == 85.5
        assert len(report.issues) == 1
        assert len(report.recommendations) == 1


class TestQualityScoreCalculation:
    """测试质量分数计算"""

    @pytest.fixture
    def agent(self):
        return DataCleaningAgent()

    def test_calculate_quality_score_excellent(self, agent):
        """测试优秀质量分数"""
        score = agent._calculate_quality_score(
            missing_percentage=0.0,
            duplicate_percentage=0.0,
            outliers={},
            total_rows=100
        )

        # 没有问题，应该得高分
        assert score >= 90

    def test_calculate_quality_score_poor(self, agent):
        """测试较差质量分数"""
        score = agent._calculate_quality_score(
            missing_percentage=30.0,  # 高缺失值
            duplicate_percentage=20.0,  # 高重复率
            outliers={'col1': 50},  # 很多异常值
            total_rows=100
        )

        # 有很多问题，应该得低分
        assert score < 70

    def test_calculate_quality_score_medium(self, agent):
        """测试中等质量分数"""
        score = agent._calculate_quality_score(
            missing_percentage=5.0,
            duplicate_percentage=2.0,
            outliers={'col1': 5},
            total_rows=100
        )

        # 有一些问题，应该得中等分数
        assert 70 <= score <= 90


if __name__ == "__main__":
    pytest.main([__file__, "-v"])