"""实体提取器测试

测试 EntityExtractor 的核心功能：
- 文件实体提取
- 列名实体提取
- 数值实体提取
- 日期实体提取
"""

import pytest


class TestEntityExtractor:
    """测试实体提取器"""

    def test_create_extractor(self):
        """测试创建提取器"""
        from src.core.nlu.entity_extractor import EntityExtractor

        extractor = EntityExtractor()
        assert extractor is not None

    def test_extract_file_entity_csv(self):
        """测试提取 CSV 文件实体"""
        from src.core.nlu.entity_extractor import EntityExtractor
        import asyncio

        extractor = EntityExtractor()

        entities = asyncio.run(extractor.extract("分析 sales.csv 文件"))

        files = [e for e in entities if e.entity_type == "file"]
        assert len(files) > 0
        assert "sales.csv" in files[0].value

    def test_extract_file_entity_json(self):
        """测试提取 JSON 文件实体"""
        from src.core.nlu.entity_extractor import EntityExtractor
        import asyncio

        extractor = EntityExtractor()

        entities = asyncio.run(extractor.extract("读取 data.json"))

        files = [e for e in entities if e.entity_type == "file"]
        assert len(files) > 0
        assert "data.json" in files[0].value

    def test_extract_file_entity_excel(self):
        """测试提取 Excel 文件实体"""
        from src.core.nlu.entity_extractor import EntityExtractor
        import asyncio

        extractor = EntityExtractor()

        entities = asyncio.run(extractor.extract("导入 report.xlsx"))

        files = [e for e in entities if e.entity_type == "file"]
        assert len(files) > 0

    def test_extract_column_entity(self):
        """测试提取列名实体"""
        from src.core.nlu.entity_extractor import EntityExtractor
        import asyncio

        extractor = EntityExtractor()

        entities = asyncio.run(extractor.extract("分析 price 列"))

        columns = [e for e in entities if e.entity_type == "column"]
        assert len(columns) > 0

    def test_extract_number_entity(self):
        """测试提取数值实体"""
        from src.core.nlu.entity_extractor import EntityExtractor
        import asyncio

        extractor = EntityExtractor()

        entities = asyncio.run(extractor.extract("取前 100 行数据"))

        numbers = [e for e in entities if e.entity_type == "number"]
        assert len(numbers) > 0
        assert "100" in numbers[0].value

    def test_extract_date_entity(self):
        """测试提取日期实体"""
        from src.core.nlu.entity_extractor import EntityExtractor
        import asyncio

        extractor = EntityExtractor()

        entities = asyncio.run(extractor.extract("2024-01-15 到 2024-12-31"))

        dates = [e for e in entities if e.entity_type == "date"]
        assert len(dates) >= 2

    def test_extract_multiple_entities(self):
        """测试提取多个实体"""
        from src.core.nlu.entity_extractor import EntityExtractor
        import asyncio

        extractor = EntityExtractor()

        entities = asyncio.run(extractor.extract(
            "分析 sales.csv 的 price 列，取 100 行"
        ))

        assert len(entities) >= 2  # 至少有文件和数值

    def test_entity_positions(self):
        """测试实体位置"""
        from src.core.nlu.entity_extractor import EntityExtractor
        import asyncio

        extractor = EntityExtractor()

        text = "分析 data.csv"
        entities = asyncio.run(extractor.extract(text))

        for entity in entities:
            # 验证位置有效
            assert entity.start >= 0
            assert entity.end <= len(text)
            assert entity.start < entity.end

    def test_no_entities(self):
        """测试无实体的文本"""
        from src.core.nlu.entity_extractor import EntityExtractor
        import asyncio

        extractor = EntityExtractor()

        entities = asyncio.run(extractor.extract("你好世界"))

        # 可能没有实体或者实体很少
        assert isinstance(entities, list)
