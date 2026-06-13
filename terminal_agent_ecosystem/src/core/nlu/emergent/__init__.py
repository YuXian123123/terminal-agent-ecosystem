"""涌现语言黑洞模块

语言从字符涌现的理论实现：
- 词涌现：字符共现 → 合并为词
- 概念涌现：关联聚合 → 抽象概念
- 公式涌现：概念排序 → 语法公式
- 竞争学习：变体合并 → 更好的公式
- 推理涌现：公式序列 → 推理链
- 对话涌现：槽位+策略+响应 → 对话能力
- 上下文涌现：槽位填充+指代消解 → 上下文理解
"""

from .blackhole import EmergentLanguageBlackhole
from .reasoning import EmergentReasoningEngine
from .dialogue import EmergentDialogueManager
from .context import EmergentContextManager

__all__ = [
    "EmergentLanguageBlackhole",
    "EmergentReasoningEngine",
    "EmergentDialogueManager",
    "EmergentContextManager",
]
