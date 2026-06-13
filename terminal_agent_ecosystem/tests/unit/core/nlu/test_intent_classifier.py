"""意图分类器测试

测试 IntentClassifier 的核心功能：
- 意图识别
- 置信度计算
- 多语言支持
"""

import pytest


class TestIntentClassifier:
    """测试意图分类器"""

    def test_create_classifier(self):
        """测试创建分类器"""
        from src.core.nlu.intent_classifier import IntentClassifier

        classifier = IntentClassifier()
        assert classifier is not None

    def test_classify_analyze_intent(self):
        """测试识别分析意图"""
        from src.core.nlu.intent_classifier import IntentClassifier
        import asyncio

        classifier = IntentClassifier()

        intent = asyncio.run(classifier.classify("分析 sales.csv 文件"))

        assert intent.name == "analyze"
        assert intent.confidence > 0

    def test_classify_clean_intent(self):
        """测试识别清洗意图"""
        from src.core.nlu.intent_classifier import IntentClassifier
        import asyncio

        classifier = IntentClassifier()

        intent = asyncio.run(classifier.classify("清洗数据文件"))

        assert intent.name == "clean"
        assert intent.confidence > 0

    def test_classify_read_intent(self):
        """测试识别读取意图"""
        from src.core.nlu.intent_classifier import IntentClassifier
        import asyncio

        classifier = IntentClassifier()

        intent = asyncio.run(classifier.classify("读取 data.csv"))

        assert intent.name == "read"

    def test_classify_report_intent(self):
        """测试识别报告意图"""
        from src.core.nlu.intent_classifier import IntentClassifier
        import asyncio

        classifier = IntentClassifier()

        intent = asyncio.run(classifier.classify("生成分析报告"))

        assert intent.name == "report"

    def test_classify_english_intent(self):
        """测试英文意图识别"""
        from src.core.nlu.intent_classifier import IntentClassifier
        import asyncio

        classifier = IntentClassifier()

        intent = asyncio.run(classifier.classify("analyze the data"))

        assert intent.name == "analyze"

    def test_classify_unknown_intent(self):
        """测试未知意图"""
        from src.core.nlu.intent_classifier import IntentClassifier
        import asyncio

        classifier = IntentClassifier()

        intent = asyncio.run(classifier.classify("随便说说"))

        # 未知意图应该返回 unknown 或置信度很低
        assert intent.name in ["unknown", "query"] or intent.confidence < 0.5

    def test_classify_with_sub_intents(self):
        """测试带子意图的分类"""
        from src.core.nlu.intent_classifier import IntentClassifier
        import asyncio

        classifier = IntentClassifier()

        # 复杂请求可能有子意图
        intent = asyncio.run(classifier.classify("读取并分析数据"))

        # 应该识别出主要意图
        assert intent.name in ["read", "analyze", "process"]

    def test_get_all_intents(self):
        """测试获取所有意图"""
        from src.core.nlu.intent_classifier import IntentClassifier

        classifier = IntentClassifier()
        intents = classifier.get_supported_intents()

        assert "analyze" in intents
        assert "clean" in intents
        assert "read" in intents
        assert "report" in intents
