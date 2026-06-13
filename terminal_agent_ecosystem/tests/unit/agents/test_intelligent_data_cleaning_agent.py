"""单元测试 - 智能数据清洗智能体

测试智能数据清洗智能体的核心功能。
"""

import pytest
import asyncio

import pandas as pd
import numpy as np

from src.agents.intelligent_data_cleaning_agent import (
    IntelligentDataCleaningAgent,
    PatternLearner,
    DataQualityReport
)
from src.core.types import Task


class TestPatternLearner:
    """测试模式学习器"""

    @pytest.fixture
    def learner(self):
        """创建模式学习器实例"""
        return PatternLearner()

    @pytest.fixture
    def numeric_data(self):
        """创建数值测试数据"""
        np.random.seed(42)
        return pd.Series(np.random.normal(100, 15, 100))

    @pytest.fixture
    def text_data(self):
        """创建文本测试数据"""
        return pd.Series([
            "user@example.com",
            "admin@example.com",
            "support@example.com",
            "info@example.com",
            "contact@example.com"
        ] * 20)

    @pytest.fixture
    def datetime_data(self):
        """创建日期时间测试数据"""
        return pd.Series(pd.date_range('2024-01-01', periods=100))

    def test_learner_initialization(self, learner):
        """测试学习器初始化"""
        assert learner is not None
        assert learner.confidence_threshold == 0.7

    def test_infer_numeric_data_type(self, learner, numeric_data):
        """测试推断数值数据类型"""
        data_type = learner._infer_data_type(numeric_data)
        assert data_type == "numeric"

    def test_infer_text_data_type(self, learner, text_data):
        """测试推断文本数据类型"""
        data_type = learner._infer_data_type(text_data)
        assert data_type == "text"

    def test_infer_datetime_data_type(self, learner, datetime_data):
        """测试推断日期时间数据类型"""
        data_type = learner._infer_data_type(datetime_data)
        assert data_type == "datetime"

    def test_learn_numeric_pattern(self, learner, numeric_data):
        """测试学习数值模式"""
        pattern_info = learner.learn_from_data(numeric_data)

        assert pattern_info["data_type"] == "numeric"
        assert "pattern" in pattern_info
        assert "mean" in pattern_info["pattern"]
        assert "std" in pattern_info["pattern"]
        assert "normal_range" in pattern_info["pattern"]

    def test_learn_text_pattern(self, learner, text_data):
        """测试学习文本模式"""
        pattern_info = learner.learn_from_data(text_data)

        assert pattern_info["data_type"] == "text"
        assert "pattern" in pattern_info
        assert "avg_length" in pattern_info["pattern"]

    def test_detect_email_pattern(self, learner):
        """测试检测邮箱模式"""
        email_data = pd.Series([
            "user@example.com",
            "admin@test.org",
            "info@domain.net"
        ] * 10)

        pattern_info = learner.learn_from_data(email_data)

        assert pattern_info["data_type"] == "text"
        # 应该识别出邮箱模式
        assert len(pattern_info["pattern"]["common_patterns"]) > 0

    def test_detect_numeric_anomalies(self, learner):
        """测试检测数值异常"""
        # 创建包含异常值的数据
        data = pd.Series([1, 2, 3, 4, 5, 100, 200])  # 100和200是异常值

        pattern_info = learner.learn_from_data(data)
        anomalies = learner.detect_anomalies(data, pattern_info)

        assert isinstance(anomalies, list)
        # 应该检测出异常值
        assert len(anomalies) > 0


class TestIntelligentDataCleaningAgent:
    """测试智能数据清洗智能体"""

    @pytest.fixture
    def agent(self):
        """创建智能数据清洗智能体实例"""
        return IntelligentDataCleaningAgent()

    @pytest.fixture
    def sample_data_with_issues(self):
        """创建包含问题的测试数据"""
        np.random.seed(42)
        data = pd.DataFrame({
            'age': [25, 30, np.nan, 35, 40, 500, 45],  # 包含缺失值和异常值
            'email': [
                'user1@example.com',
                'user2@example.com',
                'invalid-email',
                'user3@example.com',
                'user4@example.com',
                'user5@example.com',
                None  # 缺失值
            ],
            'salary': [50000, 60000, 55000, np.nan, 70000, 80000, 1000000],  # 缺失值和异常值
        })
        return data

    @pytest.mark.asyncio
    async def test_agent_initialization(self, agent):
        """测试智能体初始化"""
        await agent.initialize()

        assert agent.name == "IntelligentDataCleaningAgent"
        assert agent._initialized is True
        assert agent.pattern_learner is not None

    @pytest.mark.asyncio
    async def test_get_capabilities(self, agent):
        """测试获取能力"""
        capabilities = await agent.get_capabilities()

        assert len(capabilities) > 0
        capability = capabilities[0]
        assert capability.name == "智能数据清洗"
        assert "learn_and_clean" in capability.supported_operations

    @pytest.mark.asyncio
    async def test_learn_and_clean(self, agent, sample_data_with_issues):
        """测试学习和清洗流程"""
        await agent.initialize()

        cleaned_data = await agent.learn_and_clean(sample_data_with_issues)

        assert isinstance(cleaned_data, pd.DataFrame)
        # 检查是否学习了模式
        assert len(agent.learned_column_patterns) > 0

    @pytest.mark.asyncio
    async def test_assess_quality_intelligent(self, agent, sample_data_with_issues):
        """测试智能质量评估"""
        await agent.initialize()

        report = await agent.assess_quality_intelligent(sample_data_with_issues)

        assert isinstance(report, DataQualityReport)
        assert report.quality_score >= 0
        assert report.quality_score <= 100
        assert len(report.column_patterns) > 0

    @pytest.mark.asyncio
    async def test_detect_anomalies_intelligent(self, agent, sample_data_with_issues):
        """测试智能异常检测"""
        await agent.initialize()

        anomalies = await agent.detect_anomalies_intelligent(sample_data_with_issues)

        assert isinstance(anomalies, dict)
        # 应该检测到一些异常值
        assert len(anomalies) > 0

    @pytest.mark.asyncio
    async def test_infer_and_fill_missing(self, agent, sample_data_with_issues):
        """测试推断并填充缺失值"""
        await agent.initialize()

        filled_data = await agent.infer_and_fill_missing(sample_data_with_issues)

        assert isinstance(filled_data, pd.DataFrame)
        # 检查缺失值是否被填充
        assert filled_data.isnull().sum().sum() == 0

    @pytest.mark.asyncio
    async def test_process_task_learn_and_clean(self, agent, sample_data_with_issues):
        """测试处理学习和清洗任务"""
        await agent.initialize()

        task = Task(
            task_id="test_task_001",
            agent_id=agent.agent_id,
            operation="learn_and_clean",
            parameters={},
            data=sample_data_with_issues
        )

        result = await agent.execute_task(task)

        assert result.success is True
        assert result.data is not None

    @pytest.mark.asyncio
    async def test_process_task_assess_quality(self, agent, sample_data_with_issues):
        """测试处理质量评估任务"""
        await agent.initialize()

        task = Task(
            task_id="test_task_002",
            agent_id=agent.agent_id,
            operation="assess_quality_intelligent",
            parameters={},
            data=sample_data_with_issues
        )

        result = await agent.execute_task(task)

        assert result.success is True
        assert result.statistics is not None

    @pytest.mark.asyncio
    async def test_smart_fill_numeric_missing(self, agent):
        """测试智能填充数值缺失值"""
        await agent.initialize()

        data = pd.Series([10, 20, np.nan, 30, 40])
        pattern_info = agent.pattern_learner.learn_from_data(data)

        filled_data = await agent._smart_fill_missing(data, pattern_info, "smart")

        assert filled_data.isnull().sum() == 0
        # 应该使用中位数填充
        assert filled_data[2] == 25  # 中位数

    @pytest.mark.asyncio
    async def test_smart_fill_text_missing(self, agent):
        """测试智能填充文本缺失值"""
        await agent.initialize()

        data = pd.Series(['A', 'B', None, 'A', 'B'])
        pattern_info = agent.pattern_learner.learn_from_data(data)

        filled_data = await agent._smart_fill_missing(data, pattern_info, "smart")

        assert filled_data.isnull().sum() == 0

    def test_calculate_intelligent_quality_score(self, agent):
        """测试计算智能质量分数"""
        data = pd.DataFrame({
            'col1': [1, 2, 3, 4, 5],
            'col2': ['a', 'b', 'c', 'd', 'e']
        })

        column_patterns = {
            'col1': {'data_type': 'numeric', 'confidence': 0.9},
            'col2': {'data_type': 'text', 'confidence': 0.8}
        }

        missing_values = {'col1': 0, 'col2': 0}
        duplicate_rows = 0
        outliers = {'col1': 0, 'col2': 0}

        score = agent._calculate_intelligent_quality_score(
            data, column_patterns, missing_values, duplicate_rows, outliers
        )

        assert score >= 0
        assert score <= 100
        # 没有问题，应该得高分
        assert score > 80

    def test_generate_intelligent_recommendations(self, agent):
        """测试生成智能建议"""
        column_patterns = {
            'col1': {'data_type': 'numeric', 'confidence': 0.6},
            'col2': {'data_type': 'text', 'confidence': 0.9}
        }

        missing_values = {'col1': 5, 'col2': 0}
        outliers = {'col1': 2, 'col2': 0}

        issues, recommendations = agent._generate_intelligent_recommendations(
            column_patterns, missing_values, outliers
        )

        assert isinstance(issues, list)
        assert isinstance(recommendations, list)
        # 应该识别出问题
        assert len(issues) > 0
        assert len(recommendations) > 0


class TestIntelligentCleaningVsRuleBased:
    """测试智能清洗vs基于规则的清洗"""

    @pytest.fixture
    def agent(self):
        return IntelligentDataCleaningAgent()

    @pytest.fixture
    def unseen_data(self):
        """创建未见过的数据类型"""
        return pd.DataFrame({
            'ip_address': [
                '192.168.1.1',
                '10.0.0.1',
                '172.16.0.1',
                'invalid-ip',
                None
            ],
            'url': [
                'https://example.com',
                'http://test.org',
                'invalid-url',
                'https://another.com',
                None
            ],
            'custom_id': [
                'ID-001',
                'ID-002',
                'ID-003',
                'invalid-id',
                None
            ]
        })

    @pytest.mark.asyncio
    async def test_handle_unseen_data_patterns(self, agent, unseen_data):
        """测试处理未见过的数据模式"""
        await agent.initialize()

        # 学习数据模式
        cleaned_data = await agent.learn_and_clean(unseen_data)

        assert isinstance(cleaned_data, pd.DataFrame)
        # 应该能够学习到新的数据模式
        assert len(agent.learned_column_patterns) == 3

    @pytest.mark.asyncio
    async def test_pattern_learning_on_unseen_data(self, agent, unseen_data):
        """测试在未见过的数据上学习模式"""
        await agent.initialize()

        # 评估质量（会触发模式学习）
        report = await agent.assess_quality_intelligent(unseen_data)

        assert isinstance(report, DataQualityReport)
        # 应该识别出数据类型和模式
        for col, pattern_info in report.column_patterns.items():
            assert "data_type" in pattern_info
            assert "confidence" in pattern_info


if __name__ == "__main__":
    pytest.main([__file__, "-v"])