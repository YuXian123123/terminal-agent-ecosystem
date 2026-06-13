"""单元测试 - 核心框架模块

测试核心框架的功能和类型定义。
"""

import pytest
import asyncio
from datetime import datetime
from uuid import uuid4

from src.core.types import (
    AgentState,
    FileFormat,
    DataType,
    MissingValueStrategy,
    AnalysisType,
    ValidationResult,
    CleanConfig,
    Analysis,
    AnalysisResult,
    DataReadError,
    AgentCapability,
    Task,
    TaskResult,
    generate_task_id,
    generate_event_id,
    get_current_timestamp,
)


class TestTypes:
    """测试类型定义"""

    def test_agent_state_enum(self):
        """测试智能体状态枚举"""
        assert AgentState.IDLE == "idle"
        assert AgentState.PROCESSING == "processing"
        assert AgentState.ERROR == "error"
        assert AgentState.OFFLINE == "offline"

    def test_file_format_enum(self):
        """测试文件格式枚举"""
        assert FileFormat.CSV == "csv"
        assert FileFormat.JSON == "json"
        assert FileFormat.EXCEL == "excel"
        assert FileFormat.TEXT == "text"
        assert FileFormat.AUTO == "auto"

    def test_validation_result(self):
        """测试验证结果"""
        # 有效结果
        valid_result = ValidationResult(valid=True)
        assert valid_result.valid is True
        assert valid_result.error is None
        assert valid_result.warnings == []

        # 无效结果
        invalid_result = ValidationResult(valid=False, error="测试错误")
        assert invalid_result.valid is False
        assert invalid_result.error == "测试错误"

        # 添加警告
        result_with_warnings = ValidationResult(valid=True)
        result_with_warnings.add_warning("测试警告")
        assert len(result_with_warnings.warnings) == 1
        assert result_with_warnings.warnings[0] == "测试警告"

    def test_clean_config(self):
        """测试数据清洗配置"""
        config = CleanConfig(
            handle_missing=True,
            remove_duplicates=True,
            missing_strategy=MissingValueStrategy.FILL,
            duplicate_columns=["id", "name"],
        )

        assert config.handle_missing is True
        assert config.remove_duplicates is True
        assert config.missing_strategy == MissingValueStrategy.FILL
        assert config.duplicate_columns == ["id", "name"]
        assert isinstance(config.type_mapping, dict)
        assert isinstance(config.format_rules, dict)

    def test_analysis(self):
        """测试数据分析配置"""
        analysis = Analysis(
            type=AnalysisType.DESCRIPTIVE,
            columns=["age", "salary"],
            group_by=["department"],
            aggregations={"salary": ["mean", "sum"]},
        )

        assert analysis.type == AnalysisType.DESCRIPTIVE
        assert analysis.columns == ["age", "salary"]
        assert analysis.group_by == ["department"]
        assert analysis.aggregations == {"salary": ["mean", "sum"]}

    def test_data_read_error(self):
        """测试数据读取错误"""
        error = DataReadError(
            message="文件不存在",
            file_path="/path/to/file.csv",
            format="csv",
        )

        assert str(error) == "数据读取错误: 文件不存在 (文件: /path/to/file.csv, 格式: csv)"

    def test_generate_task_id(self):
        """测试生成任务ID"""
        task_id = generate_task_id()
        assert task_id.startswith("task_")
        assert len(task_id) == 13  # task_ + 8个字符

    def test_generate_event_id(self):
        """测试生成事件ID"""
        event_id = generate_event_id()
        assert event_id.startswith("event_")
        assert len(event_id) == 14  # event_ + 8个字符

    def test_get_current_timestamp(self):
        """测试获取当前时间戳"""
        timestamp = get_current_timestamp()
        # 检查是否为有效的ISO格式时间戳
        datetime.fromisoformat(timestamp)  # 不应该抛出异常


class TestTaskAndResult:
    """测试任务和结果"""

    def test_task_creation(self):
        """测试任务创建"""
        task = Task(
            task_id="test_task_123",
            agent_id="data_agent_001",
            operation="read_csv",
            parameters={"file_path": "data.csv"},
        )

        assert task.task_id == "test_task_123"
        assert task.agent_id == "data_agent_001"
        assert task.operation == "read_csv"
        assert task.parameters == {"file_path": "data.csv"}

    def test_task_result(self):
        """测试任务结果"""
        result = TaskResult(
            task_id="test_task_123",
            agent_id="data_agent_001",
            success=True,
            processing_time=1.5,
        )

        assert result.task_id == "test_task_123"
        assert result.agent_id == "data_agent_001"
        assert result.success is True
        assert result.processing_time == 1.5

        # 测试添加警告
        result.add_warning("处理警告")
        assert len(result.warnings) == 1
        assert result.warnings[0] == "处理警告"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])