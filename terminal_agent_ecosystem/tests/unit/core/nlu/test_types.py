"""NLU 类型定义测试

测试核心类型：
- Intent: 意图
- Entity: 实体
- NLUResult: NLU 结果
"""

import pytest


class TestIntent:
    """测试意图类型"""

    def test_create_intent(self):
        """测试创建意图"""
        from src.core.nlu.types import Intent

        intent = Intent(
            name="analyze",
            confidence=0.9,
            raw_text="分析 data.csv"
        )

        assert intent.name == "analyze"
        assert intent.confidence == 0.9
        assert intent.raw_text == "分析 data.csv"

    def test_intent_with_sub_intents(self):
        """测试带子意图"""
        from src.core.nlu.types import Intent

        intent = Intent(
            name="process",
            confidence=0.8,
            sub_intents=["read", "clean", "analyze"],
            raw_text="处理数据"
        )

        assert len(intent.sub_intents) == 3
        assert "clean" in intent.sub_intents

    def test_intent_default_values(self):
        """测试默认值"""
        from src.core.nlu.types import Intent

        intent = Intent(name="unknown")

        assert intent.confidence == 0.0
        assert intent.sub_intents == []
        assert intent.raw_text == ""


class TestEntity:
    """测试实体类型"""

    def test_create_entity(self):
        """测试创建实体"""
        from src.core.nlu.types import Entity

        entity = Entity(
            entity_type="file",
            value="data.csv",
            start=3,
            end=11,
            confidence=0.95
        )

        assert entity.entity_type == "file"
        assert entity.value == "data.csv"
        assert entity.start == 3
        assert entity.end == 11
        assert entity.confidence == 0.95

    def test_entity_default_confidence(self):
        """测试默认置信度"""
        from src.core.nlu.types import Entity

        entity = Entity(
            entity_type="column",
            value="price",
            start=0,
            end=5
        )

        assert entity.confidence == 1.0

    def test_entity_str_representation(self):
        """测试字符串表示"""
        from src.core.nlu.types import Entity

        entity = Entity(
            entity_type="file",
            value="test.csv",
            start=0,
            end=8
        )

        assert "file" in str(entity)
        assert "test.csv" in str(entity)


class TestNLUResult:
    """测试 NLU 结果"""

    def test_create_result(self):
        """测试创建结果"""
        from src.core.nlu.types import NLUResult, Intent, Entity

        intent = Intent(name="analyze", confidence=0.9)
        entities = [
            Entity(entity_type="file", value="data.csv", start=0, end=8)
        ]

        result = NLUResult(
            text="分析 data.csv",
            intent=intent,
            entities=entities,
            parameters={"file": "data.csv"},
            confidence=0.85
        )

        assert result.text == "分析 data.csv"
        assert result.intent.name == "analyze"
        assert len(result.entities) == 1
        assert result.parameters["file"] == "data.csv"

    def test_to_task_params(self):
        """测试转换为任务参数"""
        from src.core.nlu.types import NLUResult, Intent, Entity

        intent = Intent(name="clean", confidence=0.9)
        entities = [
            Entity(entity_type="file", value="data.csv", start=0, end=8),
            Entity(entity_type="column", value="price", start=10, end=15)
        ]

        result = NLUResult(
            text="清洗 data.csv",
            intent=intent,
            entities=entities,
            parameters={"file": "data.csv"},
            confidence=0.85
        )

        params = result.to_task_params()

        assert params["operation"] == "clean"
        assert params["parameters"]["file"] == "data.csv"
        assert params["entities"]["file"] == "data.csv"
        assert params["confidence"] == 0.85

    def test_result_with_alternatives(self):
        """测试备选意图"""
        from src.core.nlu.types import NLUResult, Intent

        primary = Intent(name="analyze", confidence=0.7)
        alt1 = Intent(name="query", confidence=0.5)
        alt2 = Intent(name="read", confidence=0.3)

        result = NLUResult(
            text="查看数据",
            intent=primary,
            entities=[],
            parameters={},
            confidence=0.7,
            alternatives=[alt1, alt2]
        )

        assert len(result.alternatives) == 2
        assert result.alternatives[0].name == "query"

    def test_result_default_values(self):
        """测试默认值"""
        from src.core.nlu.types import NLUResult, Intent

        result = NLUResult(
            text="测试",
            intent=Intent(name="unknown"),
            entities=[],
            parameters={}
        )

        assert result.confidence == 0.0
        assert result.alternatives == []
