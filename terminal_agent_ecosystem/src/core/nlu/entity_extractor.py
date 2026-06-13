"""实体提取器模块

从自然语言中提取命名实体。
"""

import re
from typing import Dict, List

from .types import Entity


class EntityExtractor:
    """实体提取器

    使用正则表达式提取命名实体。
    支持：文件名、列名、数值、日期等。
    """

    # 实体模式定义（按优先级排序，日期优先于数字）
    ENTITY_PATTERNS: Dict[str, List[str]] = {
        "file": [
            # 文件名模式
            r"[\w\-]+\.(csv|json|excel|xlsx|xls|txt|parquet)",
            r"文件\s*[:：]?\s*([\w\-\.]+)",
            r"file\s*[:：]?\s*([\w\-\.]+)",
        ],
        "column": [
            # 列名模式
            r"['\"]([\w一-龥]+)['\"]\s*列",
            r"列\s*[:：]?\s*['\"]?([\w一-龥]+)['\"]?",
            r"字段\s*[:：]?\s*['\"]?([\w一-龥]+)['\"]?",
            r"column\s*[:：]?\s*['\"]?(\w+)['\"]?",
        ],
        "date": [
            # 日期模式（放在数字之前）
            r"\d{4}[-/]\d{1,2}[-/]\d{1,2}",  # 2024-01-15
            r"\d{1,2}[-/]\d{1,2}[-/]\d{4}",  # 01-15-2024
            r"\d{4}年\d{1,2}月\d{1,2}日",    # 2024年1月15日
            r"\d{1,2}月\d{1,2}日",           # 1月15日
        ],
        "time": [
            # 时间模式
            r"\d{1,2}:\d{2}(?::\d{2})?",     # 14:30:00
            r"\d{1,2}点\d{0,2}分?",           # 14点30分
        ],
        "number": [
            # 数值模式（排除日期格式）
            r"(?<!\d[-/])\b\d+(?:\.\d+)?(?:k|K|m|M)?\b(?![/-]\d)",  # 支持千/百万单位
        ],
        "email": [
            # 邮箱模式
            r"[\w\.-]+@[\w\.-]+\.\w+",
        ],
        "url": [
            # URL 模式
            r"https?://[\w\.-]+(?:/[\w\./-]*)?",
        ],
    }

    def __init__(self):
        """初始化实体提取器"""
        # 编译正则表达式
        self._compiled_patterns: Dict[str, List[re.Pattern]] = {}
        for entity_type, patterns in self.ENTITY_PATTERNS.items():
            self._compiled_patterns[entity_type] = [
                re.compile(p, re.IGNORECASE) for p in patterns
            ]

    async def extract(self, text: str) -> List[Entity]:
        """
        从文本中提取实体

        Args:
            text: 输入文本

        Returns:
            提取的实体列表
        """
        entities = []

        for entity_type, patterns in self._compiled_patterns.items():
            for pattern in patterns:
                for match in pattern.finditer(text):
                    entity = Entity(
                        entity_type=entity_type,
                        value=match.group(0),
                        start=match.start(),
                        end=match.end(),
                        confidence=0.9  # 模式匹配的默认置信度
                    )

                    # 避免重复提取同一位置的实体
                    if not self._is_overlapping(entity, entities):
                        entities.append(entity)

        # 按位置排序
        entities.sort(key=lambda e: e.start)

        return entities

    def _is_overlapping(
        self,
        new_entity: Entity,
        existing: List[Entity]
    ) -> bool:
        """
        检查实体是否与现有实体重叠

        如果重叠，保留更长或置信度更高的实体。

        Args:
            new_entity: 新实体
            existing: 现有实体列表

        Returns:
            是否应该跳过新实体
        """
        new_len = new_entity.end - new_entity.start

        for i, entity in enumerate(existing):
            # 检查位置重叠
            if (new_entity.start < entity.end and
                new_entity.end > entity.start):
                existing_len = entity.end - entity.start

                # 如果新实体更长或置信度更高，替换现有实体
                if (new_len > existing_len or
                    (new_len == existing_len and
                     new_entity.confidence > entity.confidence)):
                    existing.pop(i)
                    return False  # 不跳过，但会替换
                return True  # 跳过新实体

        return False

    def extract_by_type(
        self,
        text: str,
        entity_type: str
    ) -> List[Entity]:
        """
        提取指定类型的实体

        Args:
            text: 输入文本
            entity_type: 实体类型

        Returns:
            匹配的实体列表
        """
        import asyncio
        all_entities = asyncio.run(self.extract(text))
        return [e for e in all_entities if e.entity_type == entity_type]

    def add_entity_pattern(
        self,
        entity_type: str,
        patterns: List[str]
    ) -> None:
        """
        添加新的实体模式

        Args:
            entity_type: 实体类型
            patterns: 模式列表
        """
        if entity_type not in self.ENTITY_PATTERNS:
            self.ENTITY_PATTERNS[entity_type] = []
            self._compiled_patterns[entity_type] = []

        self.ENTITY_PATTERNS[entity_type].extend(patterns)
        self._compiled_patterns[entity_type].extend([
            re.compile(p, re.IGNORECASE) for p in patterns
        ])

    def get_supported_types(self) -> List[str]:
        """
        获取支持的实体类型

        Returns:
            实体类型列表
        """
        return list(self.ENTITY_PATTERNS.keys())
