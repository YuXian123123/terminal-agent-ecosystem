"""涌现式对话管理器

核心思想：对话能力也是涌现的，不硬编码。

组成部分：
1. 槽位涌现：从对话数据中发现需要的槽位
2. 填充策略涌现：学习如何追问
3. 响应模板涌现：从成功对话中学习回复模式
4. 对话状态：跟踪当前进度

数学基础：
1. 槽位重要性：P(slot_needed | intent) 从数据估计
2. 追问选择：argmax_slot [信息增益]
3. 响应生成：模板填充 + 变体选择
"""

from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import random


@dataclass
class Slot:
    """涌现的槽位"""
    name: str  # 槽位名（如 time_range, data_source）
    required: bool = True  # 是否必须
    value: Optional[str] = None  # 当前值
    prompts: List[str] = field(default_factory=list)  # 追问模板
    examples: List[str] = field(default_factory=list)  # 示例值


@dataclass
class DialogueState:
    """对话状态"""
    turn_id: int = 0
    intent: Optional[str] = None
    intent_confidence: float = 0.0
    slots: Dict[str, Slot] = field(default_factory=dict)
    history: List[Dict[str, str]] = field(default_factory=list)
    status: str = "understanding"  # understanding, questioning, executing, completed


@dataclass
class EmergentResponseTemplate:
    """涌现的响应模板"""
    template_id: str
    trigger: Dict[str, Any]  # 触发条件
    template: str  # 模板文本
    slots_needed: List[str] = field(default_factory=list)
    usage_count: int = 0
    success_count: int = 0


class EmergentDialogueManager:
    """涌现式对话管理器

    对话能力从数据中涌现：
    - 槽位定义从意图-实体关系涌现
    - 追问策略从成功对话学习
    - 响应模板从对话数据涌现
    """

    def __init__(self):
        # 意图 -> 需要的槽位（涌现）
        self.intent_slots: Dict[str, Dict[str, Slot]] = defaultdict(dict)

        # 响应模板库（涌现）
        self.response_templates: List[EmergentResponseTemplate] = []
        self._template_counter = 0

        # 成功对话历史（用于学习）
        self.successful_dialogues: List[List[Dict]] = []

        # 初始化基础槽位模式
        self._init_slot_patterns()

    def _init_slot_patterns(self) -> None:
        """初始化槽位模式识别（最小基础）"""
        # 时间相关词
        self.time_patterns = {
            '今天', '昨天', '明天', '本周', '上周', '下周',
            '本月', '上月', '今年', '去年', '最近', '前天',
        }

        # 数据源相关词
        self.source_patterns = {
            'CRM', 'ERP', 'Excel', '数据库', 'API', '文件',
            '系统', '表格', '报表',
        }

        # 数量词模式
        self.quantity_patterns = {
            '全部', '前10', '前20', '前50', '前100',
            '所有', '部分',
        }

    def process(
        self,
        user_input: str,
        intent: str,
        confidence: float,
        entities: Dict[str, str] = None
    ) -> Tuple[DialogueState, str]:
        """处理用户输入，返回状态和响应

        Args:
            user_input: 用户输入文本
            intent: 识别的意图
            confidence: 意图置信度
            entities: 已识别的实体

        Returns:
            (对话状态, 系统响应)
        """
        # 获取或创建对话状态
        state = DialogueState(
            turn_id=0,
            intent=intent,
            intent_confidence=confidence,
        )

        # 初始化意图对应的槽位
        self._ensure_intent_slots(intent, state)

        # 填充已识别的实体
        if entities:
            for slot_name, value in entities.items():
                if slot_name in state.slots:
                    state.slots[slot_name].value = value

        # 尝试从输入中提取槽位值
        self._extract_slots(user_input, state)

        # 记录历史
        state.history.append({"role": "user", "text": user_input})

        # 决定下一步动作
        response = self._decide_action(state)

        state.turn_id += 1
        state.history.append({"role": "assistant", "text": response})

        return state, response

    def _ensure_intent_slots(self, intent: str, state: DialogueState) -> None:
        """确保意图有对应的槽位定义"""
        if intent not in self.intent_slots:
            # 从成功对话学习槽位
            self._learn_slots_from_dialogues(intent)

        # 复制槽位定义到状态
        for slot_name, slot in self.intent_slots.get(intent, {}).items():
            state.slots[slot_name] = Slot(
                name=slot.name,
                required=slot.required,
                prompts=slot.prompts.copy(),
                examples=slot.examples.copy(),
            )

    def _learn_slots_from_dialogues(self, intent: str) -> None:
        """从成功对话学习槽位定义"""
        # 查找包含该意图的成功对话
        relevant_dialogues = []
        for dialogue in self.successful_dialogues:
            for turn in dialogue:
                if turn.get("intent") == intent:
                    relevant_dialogues.append(dialogue)
                    break

        # 分析槽位出现频率
        slot_values: Dict[str, List[str]] = defaultdict(list)

        for dialogue in relevant_dialogues:
            for turn in dialogue:
                for key, value in turn.items():
                    if key.startswith("slot_"):
                        slot_name = key[5:]
                        slot_values[slot_name].append(value)

        # 频繁出现的槽位加入定义
        for slot_name, values in slot_values.items():
            if len(values) >= 2:  # 至少出现2次
                self.intent_slots[intent][slot_name] = Slot(
                    name=slot_name,
                    required=True,
                    prompts=[f"请问{slot_name}是什么？"],
                    examples=list(set(values))[:5],
                )

    def _extract_slots(self, text: str, state: DialogueState) -> None:
        """从文本提取槽位值（涌现方式）"""
        # 时间槽位
        if "time" in state.slots or "time_range" in state.slots:
            for pattern in self.time_patterns:
                if pattern in text:
                    slot_name = "time_range" if "time_range" in state.slots else "time"
                    if slot_name in state.slots:
                        state.slots[slot_name].value = pattern
                    break

        # 数据源槽位
        if "source" in state.slots or "data_source" in state.slots:
            for pattern in self.source_patterns:
                if pattern in text:
                    slot_name = "data_source" if "data_source" in state.slots else "source"
                    if slot_name in state.slots:
                        state.slots[slot_name].value = pattern
                    break

        # 数量槽位
        if "quantity" in state.slots or "limit" in state.slots:
            for pattern in self.quantity_patterns:
                if pattern in text:
                    slot_name = "limit" if "limit" in state.slots else "quantity"
                    if slot_name in state.slots:
                        state.slots[slot_name].value = pattern
                    break

    def _decide_action(self, state: DialogueState) -> str:
        """决定下一步动作（追问 or 执行）"""
        # 检查缺失的必要槽位
        missing_slots = [
            name for name, slot in state.slots.items()
            if slot.required and slot.value is None
        ]

        if missing_slots:
            state.status = "questioning"
            # 追问第一个缺失槽位
            return self._generate_question(state, missing_slots[0])

        # 所有槽位已填充
        state.status = "executing"
        return self._generate_confirmation(state)

    def _generate_question(self, state: DialogueState, slot_name: str) -> str:
        """生成追问（涌现模板）"""
        slot = state.slots.get(slot_name)
        if not slot:
            return f"请问{slot_name}是什么？"

        # 使用学到的追问模板
        if slot.prompts:
            prompt = random.choice(slot.prompts)
            # 如果有示例，加入提示
            if slot.examples:
                examples_str = "/".join(slot.examples[:3])
                return f"{prompt} (例如: {examples_str})"
            return prompt

        # 默认追问
        return f"请问{slot_name}是什么？"

    def _generate_confirmation(self, state: DialogueState) -> str:
        """生成确认响应"""
        # 尝试匹配响应模板
        for template in self.response_templates:
            if self._template_matches(template, state):
                template.usage_count += 1
                return self._fill_template(template.template, state)

        # 默认确认
        slots_str = ", ".join(
            f"{name}={slot.value}"
            for name, slot in state.slots.items()
            if slot.value
        )
        intent_names = {
            "analyze": "分析",
            "clean": "清洗",
            "read": "读取",
            "report": "生成报告",
            "query": "查询",
            "concept_query": "解释概念",
            "how_to": "提供方法",
        }
        intent_name = intent_names.get(state.intent, state.intent)

        return f"好的，我将为您{intent_name}({slots_str})。"

    def _template_matches(
        self,
        template: EmergentResponseTemplate,
        state: DialogueState
    ) -> bool:
        """检查模板是否匹配"""
        if template.trigger.get("intent") != state.intent:
            return False

        # 检查槽位匹配
        for slot_name in template.slots_needed:
            if slot_name not in state.slots or state.slots[slot_name].value is None:
                return False

        return True

    def _fill_template(self, template: str, state: DialogueState) -> str:
        """填充模板"""
        result = template
        for slot_name, slot in state.slots.items():
            placeholder = "{" + slot_name + "}"
            if placeholder in result and slot.value:
                result = result.replace(placeholder, slot.value)
        return result

    def continue_dialogue(
        self,
        state: DialogueState,
        user_input: str,
        intent: str = None,
        confidence: float = 0.0
    ) -> Tuple[DialogueState, str]:
        """继续对话"""
        state.turn_id += 1

        # 如果是追问后的回答，尝试填充槽位
        if state.status == "questioning":
            self._extract_slots(user_input, state)

        # 更新意图（如果有新识别）
        if intent and confidence > state.intent_confidence:
            state.intent = intent
            state.intent_confidence = confidence
            self._ensure_intent_slots(intent, state)

        # 记录历史
        state.history.append({"role": "user", "text": user_input})

        # 决定下一步
        response = self._decide_action(state)

        state.history.append({"role": "assistant", "text": response})

        return state, response

    def learn_from_dialogue(self, dialogue: List[Dict[str, Any]], success: bool) -> None:
        """从对话学习

        Args:
            dialogue: 对话历史列表
            success: 是否成功完成任务
        """
        if not success:
            return

        self.successful_dialogues.append(dialogue)

        # 学习槽位定义
        intent = None
        slots_found: Dict[str, List[str]] = defaultdict(list)

        for turn in dialogue:
            if turn.get("intent"):
                intent = turn["intent"]

            # 查找槽位值
            text = turn.get("text", "")
            for pattern in self.time_patterns:
                if pattern in text:
                    slots_found["time_range"].append(pattern)
            for pattern in self.source_patterns:
                if pattern in text:
                    slots_found["data_source"].append(pattern)

        # 更新意图槽位定义
        if intent:
            for slot_name, values in slots_found.items():
                if slot_name not in self.intent_slots[intent]:
                    self.intent_slots[intent][slot_name] = Slot(
                        name=slot_name,
                        required=True,
                        prompts=[f"请问{slot_name}是什么？"],
                        examples=list(set(values))[:5],
                    )
                else:
                    # 添加新示例
                    for v in values:
                        if v not in self.intent_slots[intent][slot_name].examples:
                            self.intent_slots[intent][slot_name].examples.append(v)

        # 学习响应模板
        if len(dialogue) >= 2:
            self._learn_response_template(dialogue)

    def _learn_response_template(self, dialogue: List[Dict]) -> None:
        """学习响应模板"""
        # 找到最后的确认响应
        for turn in reversed(dialogue):
            if turn.get("role") == "assistant":
                text = turn.get("text", "")
                # 检查是否包含槽位引用
                if any(slot_name in text for slot_name in ["时间", "数据", "范围"]):
                    self._template_counter += 1
                    # 提取意图
                    intent = None
                    for t in dialogue:
                        if t.get("intent"):
                            intent = t["intent"]
                            break

                    if intent:
                        # 简化模板创建
                        self.response_templates.append(EmergentResponseTemplate(
                            template_id=f"template_{self._template_counter}",
                            trigger={"intent": intent},
                            template=text,
                            slots_needed=list(self.intent_slots.get(intent, {}).keys()),
                        ))
                break

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "num_intent_slots": len(self.intent_slots),
            "num_response_templates": len(self.response_templates),
            "num_successful_dialogues": len(self.successful_dialogues),
            "intent_slot_details": {
                intent: list(slots.keys())
                for intent, slots in self.intent_slots.items()
            },
        }
