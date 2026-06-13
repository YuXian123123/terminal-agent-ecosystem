"""单元测试 - 数据读取器

测试数据读取器的核心功能。
"""

import pytest
import asyncio
from pathlib import Path

from src.agents.data_agent.core.reader import DataReader
from src.core.types import FileFormat


class TestDataReader:
    """测试数据读取器"""

    @pytest.fixture
    def reader(self):
        """创建数据读取器实例"""
        return DataReader()

    @pytest.fixture
    def test_data_dir(self):
        """测试数据目录"""
        return Path("config/test_data")

    def test_reader_initialization(self, reader):
        """测试读取器初始化"""
        assert reader is not None
        assert len(reader.handlers) == 4
        assert FileFormat.CSV in reader.handlers
        assert FileFormat.JSON in reader.handlers
        assert FileFormat.EXCEL in reader.handlers
        assert FileFormat.TEXT in reader.handlers

    def test_supported_formats(self, reader):
        """测试支持的格式"""
        formats = reader.get_supported_formats()

        assert len(formats) == 4
        assert FileFormat.CSV in formats
        assert FileFormat.JSON in formats
        assert FileFormat.EXCEL in formats
        assert FileFormat.TEXT in formats

    def test_detect_format_csv(self, reader):
        """测试CSV格式检测"""
        assert reader.detect_format("test.csv") == FileFormat.CSV
        assert reader.detect_format("test.tsv") == FileFormat.CSV

    def test_detect_format_json(self, reader):
        """测试JSON格式检测"""
        assert reader.detect_format("test.json") == FileFormat.JSON
        assert reader.detect_format("test.jsonl") == FileFormat.JSON

    def test_detect_format_excel(self, reader):
        """测试Excel格式检测"""
        assert reader.detect_format("test.xlsx") == FileFormat.EXCEL
        assert reader.detect_format("test.xls") == FileFormat.EXCEL

    def test_detect_format_text(self, reader):
        """测试文本格式检测"""
        assert reader.detect_format("test.txt") == FileFormat.TEXT
        assert reader.detect_format("test.text") == FileFormat.TEXT

    def test_detect_format_unknown(self, reader):
        """测试未知格式检测"""
        # 未知格式默认为TEXT
        assert reader.detect_format("test.xyz") == FileFormat.TEXT

    @pytest.mark.asyncio
    async def test_validate_file_not_exist(self, reader):
        """测试验证不存在的文件"""
        result = await reader.validate_file("nonexistent.csv")

        assert result.valid is False
        assert "文件不存在" in result.error

    @pytest.mark.asyncio
    async def test_read_csv_file(self, reader, test_data_dir):
        """测试读取CSV文件"""
        csv_file = test_data_dir / "sample.csv"

        if csv_file.exists():
            df = await reader.read(str(csv_file), format_type=FileFormat.CSV)

            assert df is not None
            assert len(df) > 0
            assert len(df.columns) > 0

            # 检查统计信息
            stats = reader.get_stats()
            assert stats["total_files_read"] >= 1
            assert stats["successful_reads"] >= 1

    @pytest.mark.asyncio
    async def test_read_json_file(self, reader, test_data_dir):
        """测试读取JSON文件"""
        json_file = test_data_dir / "sample.json"

        if json_file.exists():
            df = await reader.read(str(json_file), format_type=FileFormat.JSON)

            assert df is not None
            assert len(df) > 0
            assert len(df.columns) > 0

    @pytest.mark.asyncio
    async def test_read_auto_detect_format(self, reader, test_data_dir):
        """测试自动检测格式读取"""
        csv_file = test_data_dir / "sample.csv"

        if csv_file.exists():
            # 使用AUTO格式，让读取器自动检测
            df = await reader.read(str(csv_file), format_type=FileFormat.AUTO)

            assert df is not None
            assert len(df) > 0

    @pytest.mark.asyncio
    async def test_reader_stats(self, reader):
        """测试读取器统计信息"""
        stats = reader.get_stats()

        assert "total_files_read" in stats
        assert "successful_reads" in stats
        assert "failed_reads" in stats
        assert "format_counts" in stats

    @pytest.mark.asyncio
    async def test_reset_stats(self, reader):
        """测试重置统计信息"""
        reader.reset_stats()
        stats = reader.get_stats()

        assert stats["total_files_read"] == 0
        assert stats["successful_reads"] == 0
        assert stats["failed_reads"] == 0

    def test_reader_string_representation(self, reader):
        """测试读取器字符串表示"""
        str_repr = str(reader)
        assert "DataReader" in str_repr

        repr_repr = repr(reader)
        assert "DataReader" in repr_repr
        assert "handlers" in repr_repr


class TestCSVHandler:
    """测试CSV处理器"""

    @pytest.fixture
    def handler(self):
        """创建CSV处理器实例"""
        from src.agents.data_agent.formats.csv_handler import CSVHandler
        return CSVHandler()

    @pytest.fixture
    def test_data_dir(self):
        """测试数据目录"""
        return Path("config/test_data")

    def test_handler_initialization(self, handler):
        """测试处理器初始化"""
        assert handler is not None
        assert len(handler.supported_encodings) > 0
        assert len(handler.common_separators) > 0

    @pytest.mark.asyncio
    async def test_validate_csv(self, handler, test_data_dir):
        """测试验证CSV文件"""
        csv_file = test_data_dir / "sample.csv"

        if csv_file.exists():
            result = await handler.validate(str(csv_file))
            assert result.valid is True


class TestJSONHandler:
    """测试JSON处理器"""

    @pytest.fixture
    def handler(self):
        """创建JSON处理器实例"""
        from src.agents.data_agent.formats.json_handler import JSONHandler
        return JSONHandler()

    @pytest.fixture
    def test_data_dir(self):
        """测试数据目录"""
        return Path("config/test_data")

    def test_handler_initialization(self, handler):
        """测试处理器初始化"""
        assert handler is not None
        assert len(handler.supported_extensions) > 0

    @pytest.mark.asyncio
    async def test_validate_json(self, handler, test_data_dir):
        """测试验证JSON文件"""
        json_file = test_data_dir / "sample.json"

        if json_file.exists():
            result = await handler.validate(str(json_file))
            assert result.valid is True


class TestExcelHandler:
    """测试Excel处理器"""

    @pytest.fixture
    def handler(self):
        """创建Excel处理器实例"""
        from src.agents.data_agent.formats.excel_handler import ExcelHandler
        return ExcelHandler()

    def test_handler_initialization(self, handler):
        """测试处理器初始化"""
        assert handler is not None
        assert len(handler.supported_extensions) > 0


class TestTextHandler:
    """测试文本处理器"""

    @pytest.fixture
    def handler(self):
        """创建文本处理器实例"""
        from src.agents.data_agent.formats.text_handler import TextHandler
        return TextHandler()

    def test_handler_initialization(self, handler):
        """测试处理器初始化"""
        assert handler is not None
        assert len(handler.supported_extensions) > 0
        assert len(handler.common_delimiters) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])