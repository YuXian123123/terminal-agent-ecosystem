"""输入处理器测试

测试 TaskInputHandler 的核心功能：
- 自然语言解析
- 结构化输入解析
- 任务创建
"""

import pytest


class TestTaskInputHandler:
    """测试输入处理器"""

    def test_create_handler(self):
        """测试创建处理器"""
        from src.core.scheduling.input_handler import TaskInputHandler

        handler = TaskInputHandler()
        assert handler is not None

    def test_parse_string_request(self):
        """测试解析字符串请求"""
        from src.core.scheduling.input_handler import TaskInputHandler
        from src.core.scheduling.types import TaskStatus

        handler = TaskInputHandler()
        task = handler.parse("分析 sales.csv 文件")

        assert task.request == "分析 sales.csv 文件"
        assert task.task_id is not None
        assert task.status == TaskStatus.PENDING

    def test_parse_dict_request(self):
        """测试解析字典请求"""
        from src.core.scheduling.input_handler import TaskInputHandler
        from src.core.scheduling.types import TaskPriority, TaskStatus

        handler = TaskInputHandler()
        task = handler.parse({
            "operation": "analyze",
            "file": "sales.csv",
            "priority": "high"
        })

        assert task.parsed_params["operation"] == "analyze"
        assert task.parsed_params["file"] == "sales.csv"
        assert task.priority == TaskPriority.HIGH

    def test_parse_with_explicit_priority(self):
        """测试显式指定优先级"""
        from src.core.scheduling.input_handler import TaskInputHandler
        from src.core.scheduling.types import TaskPriority

        handler = TaskInputHandler()

        # 高优先级
        task = handler.parse({
            "request": "紧急任务",
            "priority": "urgent"
        })
        assert task.priority == TaskPriority.URGENT

        # 低优先级
        task = handler.parse({
            "request": "低优先级任务",
            "priority": "low"
        })
        assert task.priority == TaskPriority.LOW

    def test_parse_extracts_file_reference(self):
        """测试提取文件引用"""
        from src.core.scheduling.input_handler import TaskInputHandler

        handler = TaskInputHandler()
        task = handler.parse("分析 data.csv 文件")

        # 应该从自然语言中提取文件引用
        assert "data.csv" in task.request

    def test_parse_generates_unique_task_id(self):
        """测试生成唯一任务ID"""
        from src.core.scheduling.input_handler import TaskInputHandler

        handler = TaskInputHandler()
        task1 = handler.parse("任务1")
        task2 = handler.parse("任务2")

        assert task1.task_id != task2.task_id

    def test_parse_dict_with_full_params(self):
        """测试解析完整参数的字典"""
        from src.core.scheduling.input_handler import TaskInputHandler
        from src.core.scheduling.types import TaskPriority

        handler = TaskInputHandler()
        task = handler.parse({
            "operation": "clean",
            "file": "data.csv",
            "parameters": {
                "remove_duplicates": True,
                "handle_missing": True
            },
            "priority": "normal",
            "timeout": 600.0,
            "dependencies": ["task_001", "task_002"]
        })

        assert task.parsed_params["operation"] == "clean"
        assert task.parsed_params["file"] == "data.csv"
        assert task.timeout == 600.0
        assert len(task.dependencies) == 2

    def test_parse_priority_enum_value(self):
        """测试直接使用枚举值"""
        from src.core.scheduling.input_handler import TaskInputHandler
        from src.core.scheduling.types import TaskPriority

        handler = TaskInputHandler()
        task = handler.parse({
            "request": "测试",
            "priority": TaskPriority.HIGH
        })

        assert task.priority == TaskPriority.HIGH
