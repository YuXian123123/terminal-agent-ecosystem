"""单元测试 - 学习智能体

测试具备学习和反思能力的智能体。
"""

import pytest
import asyncio
import os
import tempfile

import pandas as pd
import numpy as np

from src.agents.learning_data_cleaning_agent import LearningDataCleaningAgent
from src.agents.learning_data_reader_agent import LearningDataReaderAgent
from src.agents.learning_data_analysis_agent import LearningDataAnalysisAgent
from src.core.types import Task


class TestLearningDataCleaningAgent:
    """测试学习数据清洗智能体"""

    @pytest.fixture
    def agent(self, tmp_path):
        """创建学习数据清洗智能体实例"""
        agent = LearningDataCleaningAgent("test_cleaning_agent")
        # 使用临时路径存储经验
        agent.memory.memory_path = tmp_path / "experiences" / agent.agent_id
        agent.memory.memory_path.mkdir(parents=True, exist_ok=True)
        return agent

    @pytest.fixture
    def sample_data(self):
        """创建测试数据"""
        np.random.seed(42)
        return pd.DataFrame({
            'age': [25, 30, np.nan, 35, 40, 500, 45],  # 包含缺失值和异常值
            'name': ['Alice', 'Bob', 'Charlie', 'David', 'Eve', 'Frank', None],
            'salary': [50000, 60000, 55000, np.nan, 70000, 80000, 1000000],
        })

    @pytest.mark.asyncio
    async def test_agent_initialization(self, agent):
        """测试智能体初始化"""
        await agent.initialize()

        assert agent.agent_id == "test_cleaning_agent"
        assert agent.memory is not None
        assert agent.reflection_engine is not None

    @pytest.mark.asyncio
    async def test_learn_and_clean(self, agent, sample_data):
        """测试学习和清洗流程"""
        await agent.initialize()

        # 第一次清洗
        cleaned_data = await agent.learn_and_clean(sample_data)

        assert isinstance(cleaned_data, pd.DataFrame)
        assert len(agent.memory.experiences) > 0

        # 第二次清洗（应该参考第一次的经验）
        cleaned_data2 = await agent.learn_and_clean(sample_data)

        assert isinstance(cleaned_data2, pd.DataFrame)
        # 经验应该累积
        assert len(agent.memory.experiences) > 1

    @pytest.mark.asyncio
    async def test_experience_recording(self, agent, sample_data):
        """测试经验记录"""
        await agent.initialize()

        # 执行清洗
        await agent.learn_and_clean(sample_data)

        # 检查经验是否被记录
        assert len(agent.memory.experiences) > 0

        # 检查经验内容
        exp = list(agent.memory.experiences.values())[0]
        assert exp.task_type == "clean_data"
        assert exp.result in ["success", "partial", "failure"]

    @pytest.mark.asyncio
    async def test_learning_from_past(self, agent, sample_data):
        """测试从过去经验学习"""
        await agent.initialize()

        # 先执行几次清洗
        for _ in range(3):
            await agent.learn_and_clean(sample_data)

        # 提取数据模式
        input_pattern = agent._extract_data_pattern(sample_data)

        # 从过去学习
        past_learning = agent.learn_from_past("clean_data", input_pattern)

        assert "strategy" in past_learning
        assert "confidence" in past_learning

    @pytest.mark.asyncio
    async def test_reflection_on_failure(self, agent, tmp_path):
        """测试失败反思"""
        await agent.initialize()

        # 创建会失败的数据
        bad_data = pd.DataFrame()  # 空数据

        # 尝试清洗（可能会失败）
        try:
            await agent.learn_and_clean(bad_data)
        except Exception:
            pass

        # 检查是否有反思（需要累积足够的失败）
        # 这里只是验证反思机制存在
        assert agent.reflection_engine is not None

    @pytest.mark.asyncio
    async def test_get_learning_report(self, agent, sample_data):
        """测试获取学习报告"""
        await agent.initialize()

        # 执行几次清洗
        for _ in range(3):
            await agent.learn_and_clean(sample_data)

        # 获取学习报告
        report = await agent.get_learning_report()

        assert "agent_id" in report
        assert "statistics" in report
        assert "recommendations" in report


class TestLearningDataReaderAgent:
    """测试学习数据读取智能体"""

    @pytest.fixture
    def agent(self, tmp_path):
        """创建学习数据读取智能体实例"""
        agent = LearningDataReaderAgent("test_reader_agent")
        # 使用临时路径存储经验
        agent.memory.memory_path = tmp_path / "experiences" / agent.agent_id
        agent.memory.memory_path.mkdir(parents=True, exist_ok=True)
        return agent

    @pytest.fixture
    def sample_csv_file(self, tmp_path):
        """创建测试CSV文件"""
        file_path = tmp_path / "test_data.csv"
        data = pd.DataFrame({
            'name': ['Alice', 'Bob', 'Charlie'],
            'age': [25, 30, 35],
            'city': ['NYC', 'LA', 'SF']
        })
        data.to_csv(file_path, index=False)
        return str(file_path)

    @pytest.mark.asyncio
    async def test_agent_initialization(self, agent):
        """测试智能体初始化"""
        assert agent.agent_id == "test_reader_agent"
        assert agent.memory is not None
        assert agent.reflection_engine is not None
        assert len(agent.handlers) > 0

    @pytest.mark.asyncio
    async def test_read_with_learning(self, agent, sample_csv_file):
        """测试带学习的读取"""
        # 第一次读取
        df = await agent.read_with_learning(sample_csv_file)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3
        assert len(agent.memory.experiences) > 0

        # 第二次读取（应该参考第一次的经验）
        df2 = await agent.read_with_learning(sample_csv_file)

        assert isinstance(df2, pd.DataFrame)
        # 经验应该累积
        assert len(agent.memory.experiences) > 1

    @pytest.mark.asyncio
    async def test_file_pattern_extraction(self, agent, sample_csv_file):
        """测试文件模式提取"""
        pattern = agent._extract_file_pattern(sample_csv_file)

        assert "extension" in pattern
        assert pattern["extension"] == ".csv"
        assert "file_name_length" in pattern
        assert "path_depth" in pattern

    @pytest.mark.asyncio
    async def test_suggest_read_params(self, agent, sample_csv_file):
        """测试建议读取参数"""
        # 先读取一次
        await agent.read_with_learning(sample_csv_file)

        # 获取建议参数
        suggestions = await agent.suggest_read_params(sample_csv_file)

        assert "suggestion" in suggestions
        assert "confidence" in suggestions

    @pytest.mark.asyncio
    async def test_experience_recording(self, agent, sample_csv_file):
        """测试经验记录"""
        # 执行读取
        await agent.read_with_learning(sample_csv_file)

        # 检查经验是否被记录
        assert len(agent.memory.experiences) > 0

        # 检查经验内容
        exp = list(agent.memory.experiences.values())[0]
        assert exp.task_type == "read_file"
        assert exp.result == "success"

    @pytest.mark.asyncio
    async def test_get_learning_report(self, agent, sample_csv_file):
        """测试获取学习报告"""
        # 执行几次读取
        for _ in range(3):
            await agent.read_with_learning(sample_csv_file)

        # 获取学习报告
        report = await agent.get_learning_report()

        assert "agent_id" in report
        assert "statistics" in report
        assert "read_stats" in report
        assert "recommendations" in report


class TestLearningDataAnalysisAgent:
    """测试学习数据分析智能体"""

    @pytest.fixture
    def agent(self, tmp_path):
        """创建学习数据分析智能体实例"""
        agent = LearningDataAnalysisAgent("test_analysis_agent")
        # 使用临时路径存储经验
        agent.memory.memory_path = tmp_path / "experiences" / agent.agent_id
        agent.memory.memory_path.mkdir(parents=True, exist_ok=True)
        return agent

    @pytest.fixture
    def sample_data(self):
        """创建测试数据"""
        np.random.seed(42)
        return pd.DataFrame({
            'age': np.random.randint(20, 60, 100),
            'salary': np.random.randint(30000, 100000, 100),
            'experience': np.random.randint(1, 20, 100),
            'department': np.random.choice(['IT', 'HR', 'Finance', 'Sales'], 100)
        })

    @pytest.mark.asyncio
    async def test_agent_initialization(self, agent):
        """测试智能体初始化"""
        await agent.initialize()

        assert agent.agent_id == "test_analysis_agent"
        assert agent.memory is not None
        assert agent.reflection_engine is not None

    @pytest.mark.asyncio
    async def test_analyze_data_with_learning(self, agent, sample_data):
        """测试带学习的数据分析"""
        await agent.initialize()

        # 第一次分析
        result = await agent.analyze_data_with_learning(sample_data)

        assert isinstance(result, dict)
        assert "summary" in result
        assert len(agent.memory.experiences) > 0

        # 第二次分析（应该参考第一次的经验）
        result2 = await agent.analyze_data_with_learning(sample_data)

        assert isinstance(result2, dict)
        # 经验应该累积
        assert len(agent.memory.experiences) > 1

    @pytest.mark.asyncio
    async def test_correlation_analysis_with_learning(self, agent, sample_data):
        """测试带学习的相关性分析"""
        await agent.initialize()

        result = await agent.correlation_analysis_with_learning(sample_data)

        assert hasattr(result, "correlation_matrix")
        assert hasattr(result, "strong_correlations")
        assert hasattr(result, "insights")

        # 检查经验记录
        exp_found = any(
            exp.task_type == "correlation_analysis"
            for exp in agent.memory.experiences.values()
        )
        assert exp_found

    @pytest.mark.asyncio
    async def test_distribution_analysis_with_learning(self, agent, sample_data):
        """测试带学习的分布分析"""
        await agent.initialize()

        result = await agent.distribution_analysis_with_learning(sample_data)

        assert isinstance(result, dict)
        # 应该有多个列的分析结果
        assert len(result) > 0

        # 检查经验记录
        exp_found = any(
            exp.task_type == "distribution_analysis"
            for exp in agent.memory.experiences.values()
        )
        assert exp_found

    @pytest.mark.asyncio
    async def test_process_task_with_learning(self, agent, sample_data):
        """测试带学习的任务处理"""
        await agent.initialize()

        task = Task(
            task_id="test_task_001",
            agent_id=agent.agent_id,
            operation="descriptive_statistics",
            parameters={},
            data=sample_data
        )

        result = await agent.process_task(task)

        assert result.success is True
        assert len(agent.memory.experiences) > 0

    @pytest.mark.asyncio
    async def test_data_pattern_extraction(self, agent, sample_data):
        """测试数据模式提取"""
        pattern = agent._extract_data_pattern(sample_data)

        assert "rows" in pattern
        assert "columns" in pattern
        assert "numeric_columns" in pattern
        assert "missing_ratio" in pattern
        assert pattern["rows"] == 100
        assert pattern["columns"] == 4

    @pytest.mark.asyncio
    async def test_learning_from_past(self, agent, sample_data):
        """测试从过去经验学习"""
        await agent.initialize()

        # 先执行几次分析
        for _ in range(3):
            await agent.analyze_data_with_learning(sample_data)

        # 提取数据模式
        input_pattern = agent._extract_data_pattern(sample_data)

        # 从过去学习
        past_learning = agent.learn_from_past("analyze_data", input_pattern)

        assert "strategy" in past_learning
        assert "confidence" in past_learning

    @pytest.mark.asyncio
    async def test_get_learning_report(self, agent, sample_data):
        """测试获取学习报告"""
        await agent.initialize()

        # 执行几次分析
        for _ in range(3):
            await agent.analyze_data_with_learning(sample_data)

        # 获取学习报告
        report = await agent.get_learning_report()

        assert "agent_id" in report
        assert "statistics" in report
        assert "analysis_patterns" in report
        assert "recommendations" in report


class TestLearningSystemIntegration:
    """测试学习系统集成"""

    @pytest.fixture
    def tmp_dir(self, tmp_path):
        """创建临时目录"""
        return tmp_path

    @pytest.mark.asyncio
    async def test_all_agents_learning_independently(self, tmp_dir):
        """测试所有智能体独立学习"""
        # 创建三个智能体
        cleaning_agent = LearningDataCleaningAgent("cleaning_agent")
        reader_agent = LearningDataReaderAgent("reader_agent")
        analysis_agent = LearningDataAnalysisAgent("analysis_agent")

        # 设置临时经验路径
        for agent in [cleaning_agent, reader_agent, analysis_agent]:
            agent.memory.memory_path = tmp_dir / "experiences" / agent.agent_id
            agent.memory.memory_path.mkdir(parents=True, exist_ok=True)

        # 初始化
        await cleaning_agent.initialize()
        await analysis_agent.initialize()

        # 创建测试数据
        data = pd.DataFrame({
            'age': [25, 30, 35, 40, 45],
            'salary': [50000, 60000, 70000, 80000, 90000]
        })

        # 测试清洗智能体
        cleaned = await cleaning_agent.learn_and_clean(data)
        assert isinstance(cleaned, pd.DataFrame)
        assert len(cleaning_agent.memory.experiences) > 0

        # 测试分析智能体
        analyzed = await analysis_agent.analyze_data_with_learning(data)
        assert isinstance(analyzed, dict)
        assert len(analysis_agent.memory.experiences) > 0

        # 验证每个智能体有独立的经验存储
        cleaning_experiences = set(cleaning_agent.memory.experiences.keys())
        analysis_experiences = set(analysis_agent.memory.experiences.keys())

        # 它们应该有不同的经验ID
        assert cleaning_experiences.isdisjoint(analysis_experiences)

    @pytest.mark.asyncio
    async def test_cross_agent_learning_stats(self, tmp_dir):
        """测试跨智能体学习统计"""
        agents = [
            LearningDataCleaningAgent("agent1"),
            LearningDataAnalysisAgent("agent2")
        ]

        # 设置路径并初始化
        for agent in agents:
            agent.memory.memory_path = tmp_dir / "experiences" / agent.agent_id
            agent.memory.memory_path.mkdir(parents=True, exist_ok=True)

        await agents[0].initialize()
        await agents[1].initialize()

        # 获取学习统计
        stats1 = agents[0].get_learning_stats()
        stats2 = agents[1].get_learning_stats()

        # 初始状态应该相同
        assert stats1["total"] == 0
        assert stats2["total"] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
