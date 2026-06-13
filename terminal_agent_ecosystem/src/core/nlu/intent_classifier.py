"""意图分类器模块

从自然语言中识别用户意图。
"""

import re
from typing import Dict, List, Optional

from .types import Intent


class IntentClassifier:
    """意图分类器

    使用模式匹配和规则识别用户意图。
    支持中英文混合输入。
    """

    # 预定义意图模式
    INTENT_PATTERNS: Dict[str, List[str]] = {
        "analyze": [
            r"分析", r"统计", r"计算", r"汇总",
            r"analyze", r"statistics", r"calculate", r"summarize"
        ],
        "clean": [
            r"清洗", r"清理", r"处理.*数据", r"去除",
            r"clean", r"process", r"remove"
        ],
        "read": [
            r"读取", r"加载", r"导入", r"打开",
            r"read", r"load", r"import", r"open"
        ],
        "report": [
            r"报告", r"报表", r"生成.*报告", r"输出.*报告",
            r"report", r"generate.*report", r"export"
        ],
        "compare": [
            r"比较", r"对比", r"差异", r"区别",
            r"compare", r"contrast", r"difference"
        ],
        "query": [
            r"查询", r"搜索", r"查找", r"检索",
            r"query", r"search", r"find", r"lookup"
        ],
        "update": [
            r"更新", r"修改", r"编辑", r"改变",
            r"update", r"modify", r"edit", r"change"
        ],
        "delete": [
            r"删除", r"移除", r"清除",
            r"delete", r"remove", r"clear"
        ],
        "export": [
            r"导出", r"输出", r"保存",
            r"export", r"output", r"save"
        ],
        "process": [
            r"处理", r"执行", r"运行",
            r"process", r"execute", r"run"
        ]
    }

    def __init__(self):
        """初始化意图分类器"""
        # 编译正则表达式以提高性能
        self._compiled_patterns: Dict[str, List[re.Pattern]] = {}
        for intent, patterns in self.INTENT_PATTERNS.items():
            self._compiled_patterns[intent] = [
                re.compile(p, re.IGNORECASE) for p in patterns
            ]

    async def classify(self, text: str) -> Intent:
        """
        分类意图

        Args:
            text: 输入文本

        Returns:
            识别的意图
        """
        # 计算每个意图的分数
        scores: Dict[str, int] = {}

        for intent, patterns in self._compiled_patterns.items():
            score = 0
            for pattern in patterns:
                matches = pattern.findall(text)
                score += len(matches)
            scores[intent] = score

        # 计算总分
        total_score = sum(scores.values())

        # 选择最佳意图
        if total_score > 0:
            best_intent = max(scores, key=scores.get)
            confidence = scores[best_intent] / total_score
        else:
            best_intent = "unknown"
            confidence = 0.0

        # 检测子意图
        sub_intents = []
        for intent, score in scores.items():
            if intent != best_intent and score > 0:
                sub_intents.append(intent)

        return Intent(
            name=best_intent,
            confidence=min(confidence, 1.0),  # 确保不超过 1.0
            sub_intents=sub_intents[:3],  # 最多保留 3 个子意图
            raw_text=text
        )

    async def classify_with_alternatives(
        self,
        text: str,
        top_n: int = 3
    ) -> List[Intent]:
        """
        分类并返回多个备选意图

        Args:
            text: 输入文本
            top_n: 返回的最大意图数

        Returns:
            按置信度排序的意图列表
        """
        # 计算分数
        scores: Dict[str, int] = {}
        for intent, patterns in self._compiled_patterns.items():
            score = sum(
                len(pattern.findall(text))
                for pattern in patterns
            )
            scores[intent] = score

        total_score = sum(scores.values())

        # 排序并取前 N 个
        sorted_intents = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_n]

        return [
            Intent(
                name=intent,
                confidence=score / total_score if total_score > 0 else 0.0,
                raw_text=text
            )
            for intent, score in sorted_intents
            if score > 0
        ]

    def get_supported_intents(self) -> List[str]:
        """
        获取支持的意图列表

        Returns:
            意图名称列表
        """
        return list(self.INTENT_PATTERNS.keys())

    def add_intent_pattern(self, intent: str, patterns: List[str]) -> None:
        """
        添加新的意图模式

        Args:
            intent: 意图名称
            patterns: 模式列表（正则表达式字符串）
        """
        if intent not in self.INTENT_PATTERNS:
            self.INTENT_PATTERNS[intent] = []

        self.INTENT_PATTERNS[intent].extend(patterns)
        self._compiled_patterns[intent] = [
            re.compile(p, re.IGNORECASE) for p in self.INTENT_PATTERNS[intent]
        ]
