"""参数解析器模块

将意图和实体转换为结构化参数。
"""

from typing import Dict, List, Any, Optional

from .types import Intent, Entity


class ParamParser:
    """参数解析器

    将识别的意图和实体转换为结构化的任务参数。
    """

    # 意图到操作的映射
    INTENT_OPERATION_MAP = {
        "analyze": "analyze",
        "clean": "clean",
        "read": "read",
        "report": "generate_report",
        "compare": "compare",
        "query": "query",
        "update": "update",
        "delete": "delete",
        "export": "export",
        "process": "process",
    }

    def __init__(self):
        """初始化参数解析器"""
        pass

    def parse(
        self,
        intent: Intent,
        entities: List[Entity],
        context: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        解析参数

        Args:
            intent: 识别的意图
            entities: 提取的实体列表
            context: 可选的上下文信息

        Returns:
            结构化的参数字典
        """
        parameters = {}

        # 设置操作类型
        parameters["operation"] = self.INTENT_OPERATION_MAP.get(
            intent.name, intent.name
        )

        # 从实体中提取参数
        for entity in entities:
            if entity.entity_type == "file":
                parameters["file"] = entity.value
            elif entity.entity_type == "column":
                if "columns" not in parameters:
                    parameters["columns"] = []
                parameters["columns"].append(entity.value)
            elif entity.entity_type == "number":
                # 根据上下文确定数值的含义
                parameters.setdefault("values", []).append(entity.value)
            elif entity.entity_type == "date":
                if "dates" not in parameters:
                    parameters["dates"] = []
                parameters["dates"].append(entity.value)

        # 添加子意图
        if intent.sub_intents:
            parameters["sub_operations"] = [
                self.INTENT_OPERATION_MAP.get(i, i)
                for i in intent.sub_intents
            ]

        # 合并上下文
        if context:
            for key, value in context.items():
                if key not in parameters:
                    parameters[key] = value

        return parameters

    def parse_with_defaults(
        self,
        intent: Intent,
        entities: List[Entity],
        defaults: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        解析参数并应用默认值

        Args:
            intent: 识别的意图
            entities: 提取的实体列表
            defaults: 默认参数值

        Returns:
            结构化的参数字典
        """
        parameters = self.parse(intent, entities)

        # 应用默认值
        if defaults:
            for key, value in defaults.items():
                if key not in parameters:
                    parameters[key] = value

        return parameters

    def validate_parameters(
        self,
        parameters: Dict[str, Any],
        required: List[str] = None
    ) -> tuple[bool, List[str]]:
        """
        验证参数完整性

        Args:
            parameters: 参数字典
            required: 必需的参数名列表

        Returns:
            (是否有效, 缺失的参数列表)
        """
        if not required:
            return True, []

        missing = [p for p in required if p not in parameters]

        return len(missing) == 0, missing

    def merge_parameters(
        self,
        base: Dict[str, Any],
        override: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        合并参数

        Args:
            base: 基础参数
            override: 覆盖参数

        Returns:
            合并后的参数
        """
        result = base.copy()
        result.update(override)
        return result
