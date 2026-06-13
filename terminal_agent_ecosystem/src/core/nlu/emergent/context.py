"""涌现式上下文管理

核心思想：上下文理解能力从数据涌现，不硬编码。

涌现内容：
1. 槽位填充模式：什么表达填什么槽位
2. 指代消解：代词指代什么
3. 模式泛化：相似表达推断

数学基础：
1. P(slot | expression) 从成功对话估计
2. 相似度匹配：未见表达通过相似已知表达推断
3. 置信度衰减：跨轮次时置信度衰减
"""

from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import math


@dataclass
class SlotFiller:
    """槽位填充器"""
    expression: str  # 表达（如 "上个月"）
    slot_name: str   # 槽位名（如 "time_range"）
    count: int = 0   # 出现次数
    success_count: int = 0  # 成功次数

    @property
    def confidence(self) -> float:
        if self.count == 0:
            return 0.0
        return self.success_count / self.count


@dataclass
class DeixisPattern:
    """指代模式"""
    pronoun: str  # 代词（如 "它"、"这个"）
    refers_to: str  # 指代类型（如 "previous_entity"）
    count: int = 0
    success_count: int = 0


@dataclass
class DialogueTurn:
    """对话轮次"""
    turn_id: int
    user_input: str
    intent: Optional[str] = None
    confidence: float = 0.0
    slots: Dict[str, str] = field(default_factory=dict)
    entities: List[str] = field(default_factory=list)


class EmergentContextManager:
    """涌现式上下文管理器

    上下文能力从成功对话中涌现：
    - 槽位填充模式
    - 指代消解模式
    - 实体提取模式（从意图触发词分离实体）
    - 跨轮次状态保持
    """

    def __init__(self):
        # 涌现的槽位填充器：expression → slot_name → filler
        self._slot_fillers: Dict[str, Dict[str, SlotFiller]] = defaultdict(lambda: defaultdict(SlotFiller))

        # 指代模式
        self._deixis_patterns: Dict[str, DeixisPattern] = {}

        # 意图触发词（涌现）：intent → 触发字符序列列表
        # 例如："analyze" → ["分析", "统计"]
        # 通过学习：观察到"分析X"意图是analyze，学到"分析"是触发词
        self._intent_triggers: Dict[str, List[str]] = defaultdict(list)

        # 对话历史
        self._turns: List[DialogueTurn] = []
        self._current_turn_id = 0

        # 当前状态
        self._current_intent: Optional[str] = None
        self._current_slots: Dict[str, str] = {}
        self._mentioned_entities: List[str] = []  # 提及的实体

        # 意图需要的槽位（从对话学习）
        self._intent_required_slots: Dict[str, List[str]] = defaultdict(list)

    def learn_slot_filling(
        self,
        dialogue: List[Dict[str, Any]],
        success: bool = True
    ) -> None:
        """从对话学习槽位填充模式

        分析成功对话，提取：
        - 哪个表达填充了哪个槽位
        - 表达与槽位的关联强度
        - 意图触发词（用于实体提取）
        """
        if not success:
            return

        # 追踪槽位变化
        previous_slots = {}
        for i, turn in enumerate(dialogue):
            current_slots = turn.get("slots", {})
            turn_text = turn.get("text", "")
            role = turn.get("role", "")
            turn_intent = turn.get("intent", None)

            # 学习意图触发词
            if turn_intent and role == "user" and turn_text:
                self._learn_intent_trigger(turn_intent, turn_text)

            # 找出新填充的槽位
            for slot_name, slot_value in current_slots.items():
                if slot_name not in previous_slots or previous_slots.get(slot_name) != slot_value:
                    # 这个槽位是新填充的
                    # 找到是哪个用户输入填充的
                    filler_text = self._find_slot_filler_text(dialogue, i, slot_value, turn_text, role)
                    if filler_text and slot_value:
                        # 记录填充模式
                        self._record_slot_filler(filler_text, slot_name, success)

            previous_slots = current_slots

    def _learn_intent_trigger(self, intent: str, text: str) -> None:
        """学习意图触发词（涌现）

        策略：通过观察多轮对话，找出意图触发词。
        如果"分析X"、"分析Y"都触发intent=analyze，
        则"分析"是触发词。
        """
        # 尝试找出公共前缀
        if intent not in self._intent_triggers:
            # 第一次学习这个意图，记录整个文本作为候选
            self._intent_triggers[intent].append(text)
            return

        # 已有触发词，尝试找公共部分
        existing = self._intent_triggers[intent]
        for trigger in existing[:]:  # 复制列表，遍历时修改
            common = self._find_common_prefix(trigger, text)
            if common and len(common) >= 1:
                # 找到公共前缀，用更通用的触发词替换
                if common not in self._intent_triggers[intent]:
                    self._intent_triggers[intent].append(common)
                return

        # 没有公共部分，添加新候选
        if text not in existing:
            self._intent_triggers[intent].append(text)

    def _find_common_prefix(self, text1: str, text2: str) -> str:
        """找出两个文本的公共前缀"""
        min_len = min(len(text1), len(text2))
        for i in range(min_len):
            if text1[i] != text2[i]:
                return text1[:i]
        return text1[:min_len]

    def _extract_entity(self, text: str, intent: str) -> Optional[str]:
        """从文本中提取实体（涌现）

        使用学到的意图触发词，从文本中剥离触发词得到实体。
        例如：已知"分析"是analyze的触发词，"分析用户数据" → "用户数据"
        """
        if not intent or intent not in self._intent_triggers:
            return None

        triggers = sorted(self._intent_triggers[intent], key=len, reverse=True)
        for trigger in triggers:
            if text.startswith(trigger):
                entity = text[len(trigger):].strip()
                if entity:
                    return entity

        return None

    def _find_slot_filler_text(
        self,
        dialogue: List[Dict[str, Any]],
        current_idx: int,
        slot_value: str,
        turn_text: str,
        role: str
    ) -> Optional[str]:
        """找到填充槽位的文本

        策略：
        1. 如果当前是用户轮次且文本匹配槽位值，使用当前文本
        2. 如果当前是助手轮次，向前查找最近的用户输入
        3. 如果槽位值在某个用户输入中，使用那个输入
        """
        # 策略1: 当前用户轮次
        if role == "user" and turn_text:
            # 检查是否匹配
            if turn_text == slot_value or slot_value in turn_text or turn_text in slot_value:
                return turn_text
            # 用户输入可能就是填充值
            return turn_text

        # 策略2: 向前查找用户输入
        if role == "assistant":
            # 向前查找最近的用户输入
            for j in range(current_idx - 1, -1, -1):
                prev_turn = dialogue[j]
                if prev_turn.get("role") == "user":
                    prev_text = prev_turn.get("text", "")
                    if prev_text:
                        # 检查是否匹配
                        if prev_text == slot_value or slot_value in prev_text or prev_text in slot_value:
                            return prev_text
                        # 返回最近的用户输入
                        return prev_text

        # 策略3: 在整个对话中查找包含槽位值的用户输入
        for turn in dialogue:
            if turn.get("role") == "user":
                text = turn.get("text", "")
                if text and (slot_value in text or text == slot_value):
                    return text

        return None

    def _record_slot_filler(self, expression: str, slot_name: str, success: bool) -> None:
        """记录槽位填充模式"""
        # 规范化表达
        expr = expression.strip()

        # 获取或创建填充器
        if expr not in self._slot_fillers:
            self._slot_fillers[expr] = {}
        if slot_name not in self._slot_fillers[expr]:
            self._slot_fillers[expr][slot_name] = SlotFiller(
                expression=expr,
                slot_name=slot_name
            )

        filler = self._slot_fillers[expr][slot_name]
        filler.count += 1
        if success:
            filler.success_count += 1

    def learn_deixis(
        self,
        dialogue: List[Dict[str, Any]],
        success: bool = True
    ) -> None:
        """从对话学习指代消解模式"""
        if not success:
            return

        for turn in dialogue:
            resolved = turn.get("resolved", {})
            for pronoun, refers_to in resolved.items():
                if pronoun not in self._deixis_patterns:
                    self._deixis_patterns[pronoun] = DeixisPattern(
                        pronoun=pronoun,
                        refers_to="previous_entity"
                    )
                self._deixis_patterns[pronoun].count += 1
                if success:
                    self._deixis_patterns[pronoun].success_count += 1

    def get_slot_fillers(self, slot_name: str) -> Dict[str, float]:
        """获取某个槽位的所有填充表达及其置信度"""
        result = {}
        for expr, slots in self._slot_fillers.items():
            if slot_name in slots:
                result[expr] = slots[slot_name].confidence
        return result

    def predict_slot(self, expression: str, context: str = None) -> Dict[str, Any]:
        """预测表达应该填充哪个槽位

        使用涌现的模式匹配：
        1. 精确匹配：表达直接学过
        2. 相似匹配：与学过的表达相似
        """
        expr = expression.strip()

        # 1. 精确匹配
        if expr in self._slot_fillers:
            # 找到置信度最高的槽位
            best_slot = None
            best_conf = 0.0
            for slot_name, filler in self._slot_fillers[expr].items():
                if filler.confidence > best_conf:
                    best_conf = filler.confidence
                    best_slot = slot_name

            if best_slot:
                return {
                    "slot_name": best_slot,
                    "confidence": best_conf,
                    "match_type": "exact"
                }

        # 2. 相似匹配
        if context:
            # 在上下文相关的槽位中找相似表达
            similar_match = self._find_similar_filler(expr, context)
            if similar_match:
                return similar_match

        # 3. 无匹配
        return {
            "slot_name": None,
            "confidence": 0.0,
            "match_type": "none"
        }

    def _find_similar_filler(self, expression: str, context: str) -> Optional[Dict[str, Any]]:
        """找到相似的已知填充器

        使用多层次相似度（涌现的特征）：
        1. 字符级相似度（Jaccard）
        2. 前缀匹配（中文表达常有相同前缀）
        3. 长度相似度
        """
        best_match = None
        best_sim = 0.0

        for known_expr, slots in self._slot_fillers.items():
            # 多层次相似度计算
            sim = self._expression_similarity(expression, known_expr)
            if sim > best_sim and sim > 0.3:  # 降低阈值
                best_sim = sim
                # 找到该表达对应的最佳槽位
                for slot_name, filler in slots.items():
                    if filler.confidence > 0.3:
                        best_match = {
                            "slot_name": slot_name,
                            "confidence": sim * filler.confidence,
                            "match_type": "similar",
                            "matched_expr": known_expr
                        }

        return best_match

    def _expression_similarity(self, text1: str, text2: str) -> float:
        """计算表达相似度（涌现特征）

        多层次相似度融合：
        1. Jaccard 字符相似度
        2. 前缀匹配（中文常见）
        3. 后缀匹配
        4. 长度相似度
        """
        if not text1 or not text2:
            return 0.0

        # 1. Jaccard 相似度
        set1 = set(text1)
        set2 = set(text2)
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        jaccard = intersection / union if union > 0 else 0.0

        # 2. 前缀匹配（中文表达常有相同前缀如"上"、"这"）
        min_len = min(len(text1), len(text2))
        prefix_match = 0.0
        for i in range(1, min_len + 1):
            if text1[:i] == text2[:i]:
                prefix_match = i / max(len(text1), len(text2))
            else:
                break

        # 3. 后缀匹配
        suffix_match = 0.0
        for i in range(1, min_len + 1):
            if text1[-i:] == text2[-i:]:
                suffix_match = i / max(len(text1), len(text2))
            else:
                break

        # 4. 长度相似度
        len_ratio = min(len(text1), len(text2)) / max(len(text1), len(text2))

        # 加权融合（权重也是涌现的，这里用启发式初始值）
        # 前缀匹配对中文更重要
        similarity = (
            0.3 * jaccard +
            0.4 * prefix_match +
            0.1 * suffix_match +
            0.2 * len_ratio
        )

        return similarity

    def process_turn(
        self,
        user_input: str,
        intent: Optional[str] = None,
        confidence: float = 0.0
    ) -> Dict[str, Any]:
        """处理一轮对话

        Returns:
            处理结果，包括槽位更新
        """
        turn = DialogueTurn(
            turn_id=self._current_turn_id,
            user_input=user_input,
            intent=intent,
            confidence=confidence
        )

        result = {
            "turn_id": self._current_turn_id,
            "intent_updated": False,
            "slots_filled": {},
            "deixis_resolved": None,
        }

        # 1. 更新意图（如果有新的）
        if intent and confidence > 0.5:
            self._current_intent = intent
            result["intent_updated"] = True

            # 学习意图触发词（从当前输入）
            self._learn_intent_trigger(intent, user_input)

        # 2. 尝试填充槽位
        if self._current_intent:
            # 预测这个表达应该填什么槽位
            prediction = self.predict_slot(user_input, self._current_intent)

            if prediction["slot_name"] and prediction["confidence"] > 0.3:
                slot_name = prediction["slot_name"]
                self._current_slots[slot_name] = user_input
                turn.slots[slot_name] = user_input
                result["slots_filled"][slot_name] = user_input

        # 3. 检查指代
        deixis_result = self._resolve_deixis(user_input)
        if deixis_result:
            result["deixis_resolved"] = deixis_result

        # 4. 提取并记录实体（涌现的实体提取）
        self._track_entity(user_input, intent)

        # 保存轮次
        self._turns.append(turn)
        self._current_turn_id += 1

        return result

    def _track_entity(self, user_input: str, intent: Optional[str]) -> None:
        """跟踪实体（涌现）

        策略：
        1. 如果有意图，用学到的触发词提取实体
        2. 如果包含代词，不记录为实体
        3. 否则记录整个输入
        """
        if not user_input or len(user_input) <= 1:
            return

        # 检查是否包含代词
        common_pronouns = ["它", "这个", "那个", "这些", "那些"]
        has_pronoun = any(pronoun in user_input for pronoun in self._deixis_patterns.keys())
        has_pronoun = has_pronoun or any(pronoun in user_input for pronoun in common_pronouns)
        if has_pronoun:
            return

        # 使用涌现的实体提取
        active_intent = intent or self._current_intent
        entity = self._extract_entity(user_input, active_intent) if active_intent else None

        if entity:
            self._mentioned_entities.append(entity)
        else:
            # 没有触发词可剥离，记录整段文本
            self._mentioned_entities.append(user_input)

    def _resolve_deixis(self, text: str) -> Optional[Dict[str, str]]:
        """消解指代"""
        # 检查是否包含已知代词
        for pronoun in self._deixis_patterns:
            if pronoun in text:
                # 指代上一个提及的实体
                if self._mentioned_entities:
                    refers_to = self._mentioned_entities[-1]
                    return {
                        "pronoun": pronoun,
                        "refers_to": refers_to
                    }

        # 检查常见代词（即使没学过也尝试消解）
        common_pronouns = ["它", "这个", "那个", "这些", "那些"]
        for pronoun in common_pronouns:
            if pronoun in text and self._mentioned_entities:
                return {
                    "pronoun": pronoun,
                    "refers_to": self._mentioned_entities[-1]
                }

        return None

    def get_current_intent(self) -> Optional[str]:
        """获取当前意图"""
        return self._current_intent

    def get_filled_slots(self) -> Dict[str, str]:
        """获取已填充的槽位"""
        return self._current_slots.copy()

    def get_deixis_resolution(self, pronoun: str) -> Optional[str]:
        """获取指代消解结果

        支持学到的代词和常见代词。
        """
        if not self._mentioned_entities:
            return None

        # 检查学到的代词
        if pronoun in self._deixis_patterns:
            return self._mentioned_entities[-1]

        # 支持常见代词（即使没学过）
        common_pronouns = ["它", "这个", "那个", "这些", "那些"]
        if pronoun in common_pronouns:
            return self._mentioned_entities[-1]

        return None

    def get_context_summary(self) -> Dict[str, Any]:
        """获取上下文摘要"""
        return {
            "current_intent": self._current_intent,
            "filled_slots": self._current_slots,
            "mentioned_entities": self._mentioned_entities[-5:],  # 最近5个
            "turn_count": len(self._turns),
            "learned_fillers": sum(len(slots) for slots in self._slot_fillers.values()),
        }

    def reset(self) -> None:
        """重置对话状态（保留学习到的模式）"""
        self._turns = []
        self._current_turn_id = 0
        self._current_intent = None
        self._current_slots = {}
        self._mentioned_entities = []
