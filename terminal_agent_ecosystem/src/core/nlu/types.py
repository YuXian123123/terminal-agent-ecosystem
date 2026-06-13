"""自然语言理解 (NLU) 类型定义

提供 NLU 系统的核心类型定义。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional


@dataclass
class Intent:
    """意图

    表示从自然语言中识别出的用户意图。
    """
    name: str                              # 意图名称 (analyze, clean, report, etc.)
    confidence: float = 0.0                # 置信度 (0.0 - 1.0)
    sub_intents: List[str] = field(default_factory=list)  # 子意图列表
    raw_text: str = ""                     # 原始匹配文本

    def __str__(self) -> str:
        return f"Intent({self.name}, conf={self.confidence:.2f})"


@dataclass
class Entity:
    """实体

    表示从自然语言中提取的命名实体。
    """
    entity_type: str                       # 实体类型 (file, column, value, date, etc.)
    value: str                             # 实体值
    start: int                             # 在原文中的起始位置
    end: int                               # 在原文中的结束位置
    confidence: float = 1.0                # 置信度 (0.0 - 1.0)

    def __str__(self) -> str:
        return f"Entity({self.entity_type}={self.value}, pos={self.start}-{self.end})"


@dataclass
class NLUResult:
    """NLU 结果

    完整的自然语言理解结果。
    """
    text: str                              # 原始文本
    intent: Intent                         # 识别的主要意图
    entities: List[Entity]                 # 提取的实体列表
    parameters: Dict[str, Any]             # 解析的结构化参数
    confidence: float = 0.0                # 整体置信度
    alternatives: List[Intent] = field(default_factory=list)  # 备选意图

    def to_task_params(self) -> Dict[str, Any]:
        """
        转换为任务参数格式

        Returns:
            可以直接用于创建任务的参数字典
        """
        # 将实体列表转换为字典格式
        entities_dict = {}
        for entity in self.entities:
            # 同类型实体如果有多个，保留置信度最高的
            if entity.entity_type not in entities_dict:
                entities_dict[entity.entity_type] = entity.value
            elif isinstance(entities_dict[entity.entity_type], list):
                entities_dict[entity.entity_type].append(entity.value)
            else:
                entities_dict[entity.entity_type] = [
                    entities_dict[entity.entity_type],
                    entity.value
                ]

        return {
            "operation": self.intent.name,
            "parameters": self.parameters,
            "entities": entities_dict,
            "confidence": self.confidence,
            "sub_intents": self.intent.sub_intents,
        }

    def get_entity(self, entity_type: str) -> Optional[Entity]:
        """
        获取指定类型的实体

        Args:
            entity_type: 实体类型

        Returns:
            第一个匹配的实体，不存在时返回 None
        """
        for entity in self.entities:
            if entity.entity_type == entity_type:
                return entity
        return None

    def get_entities(self, entity_type: str) -> List[Entity]:
        """
        获取指定类型的所有实体

        Args:
            entity_type: 实体类型

        Returns:
            匹配的实体列表
        """
        return [e for e in self.entities if e.entity_type == entity_type]

    def __str__(self) -> str:
        return (
            f"NLUResult(intent={self.intent.name}, "
            f"entities={len(self.entities)}, "
            f"conf={self.confidence:.2f})"
        )
