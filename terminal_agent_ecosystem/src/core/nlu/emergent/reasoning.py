"""涌现式推理链

核心思想：推理动作本身也是涌现的，不是硬编码。

原理：
1. 推理 = 公式应用序列
2. 公式从数据中涌现（不是写死的演绎/归纳/类比）
3. 思维模板从成功推理中涌现
4. 竞争学习：好的推理模式被强化

数学基础：
1. 推理步：state_{t+1} = formula_i(state_t)
2. 公式选择：argmax_i [score(formula_i, state_t)]
3. 涌现：公式从成功推理链中提取
"""

from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import math


@dataclass
class ReasoningState:
    """推理状态"""
    query: str = ""
    intent: Optional[str] = None
    confidence: float = 0.0
    entities: List[str] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)

    def copy(self) -> 'ReasoningState':
        return ReasoningState(
            query=self.query,
            intent=self.intent,
            confidence=self.confidence,
            entities=self.entities.copy(),
            context=self.context.copy(),
        )


@dataclass
class EmergentFormula:
    """涌现的推理公式

    公式是推理的基本单元，从数据中涌现。
    例如：
    - "X是Y" → intent=concept_query
    - "怎么X" → intent=how_to
    - "帮我X" → simplify(X)
    """
    formula_id: str
    pattern: str  # 模式（如 "怎么*"）
    transform: Dict[str, Any]  # 变换规则
    confidence: float = 0.0
    usage_count: int = 0
    success_count: int = 0

    # 模式的抽象表示
    slots: List[str] = field(default_factory=list)  # 槽位名
    constraints: Dict[str, str] = field(default_factory=dict)  # 约束


@dataclass
class ReasoningStep:
    """推理步骤"""
    step_id: int
    formula: EmergentFormula  # 使用的公式
    input_state: ReasoningState
    output_state: ReasoningState
    match_score: float  # 模式匹配分数
    explanation: str = ""


@dataclass
class ReasoningChain:
    """推理链"""
    query: str
    steps: List[ReasoningStep] = field(default_factory=list)
    final_state: Optional[ReasoningState] = None

    def total_confidence(self) -> float:
        """计算总置信度"""
        if not self.steps:
            return 0.0

        # 路径衰减
        decay = math.exp(-0.1 * len(self.steps))

        # 各步骤的加权置信度
        product = 1.0
        for step in self.steps:
            product *= step.match_score * step.formula.confidence

        return decay * product


class EmergentReasoningEngine:
    """涌现式推理引擎

    推理动作从数据中涌现，不硬编码。
    """

    def __init__(self):
        # 涌现的公式库
        self.formulas: Dict[str, EmergentFormula] = {}
        self._formula_counter = 0

        # 成功的推理链（用于学习）
        self.successful_chains: List[ReasoningChain] = []

        # 意图-公式映射（涌现）
        self.intent_formulas: Dict[str, List[str]] = defaultdict(list)

        # 初始化基础公式（最小集合）
        self._init_base_formulas()

    def _init_base_formulas(self) -> None:
        """初始化最小基础公式集

        这些是最基本的模式识别，不是推理动作。
        """
        # 模式识别公式
        base_patterns = [
            # 查询模式
            ("什么*", {"intent": "concept_query", "type": "definition"}),
            ("什么是*", {"intent": "concept_query", "type": "definition"}),
            ("*是什么", {"intent": "concept_query", "type": "definition"}),

            # 方法模式
            ("怎么*", {"intent": "how_to", "type": "method"}),
            ("如何*", {"intent": "how_to", "type": "method"}),
            ("怎样*", {"intent": "how_to", "type": "method"}),

            # 动作模式
            ("帮我*", {"intent": "action", "transform": "simplify"}),
            ("请*", {"intent": "action", "transform": "simplify"}),

            # 分析模式
            ("分析*", {"intent": "analyze", "type": "data"}),
            ("统计*", {"intent": "analyze", "type": "data"}),

            # 清洗模式
            ("清洗*", {"intent": "clean", "type": "data"}),
            ("清理*", {"intent": "clean", "type": "data"}),

            # 读取模式
            ("读取*", {"intent": "read", "type": "file"}),
            ("加载*", {"intent": "read", "type": "file"}),

            # 生成模式
            ("生成*", {"intent": "report", "type": "output"}),
            ("创建*", {"intent": "report", "type": "output"}),

            # 查询模式
            ("查询*", {"intent": "query", "type": "search"}),
            ("搜索*", {"intent": "query", "type": "search"}),
        ]

        for pattern, transform in base_patterns:
            self._add_formula(pattern, transform)

    def _add_formula(self, pattern: str, transform: Dict[str, Any]) -> str:
        """添加公式"""
        self._formula_counter += 1
        formula_id = f"formula_{self._formula_counter}"

        # 提取槽位
        slots = []
        if "*" in pattern:
            slots.append("content")

        formula = EmergentFormula(
            formula_id=formula_id,
            pattern=pattern,
            transform=transform,
            confidence=0.5,  # 初始置信度
            slots=slots,
        )

        self.formulas[formula_id] = formula

        # 建立意图映射
        if "intent" in transform:
            self.intent_formulas[transform["intent"]].append(formula_id)

        return formula_id

    def reason(self, query: str, knowledge_system=None) -> ReasoningChain:
        """执行推理

        使用涌现的公式进行推理，不硬编码推理动作。
        """
        chain = ReasoningChain(query=query)

        # 初始状态
        state = ReasoningState(query=query)

        # 已应用的公式（避免重复）
        applied_formulas = set()

        # 推理循环
        max_steps = 5
        for step_id in range(max_steps):
            # 选择最佳公式
            best_formula, match_score, transformed = self._select_formula(state)

            # 降低阈值，允许更多匹配
            if best_formula is None or match_score < 0.1:
                break

            # 避免重复应用同一公式
            if best_formula.formula_id in applied_formulas:
                break
            applied_formulas.add(best_formula.formula_id)

            # 应用公式
            new_state = self._apply_formula(state, best_formula, transformed)

            # 创建推理步骤
            step = ReasoningStep(
                step_id=step_id,
                formula=best_formula,
                input_state=state.copy(),
                output_state=new_state.copy(),
                match_score=match_score,
                explanation=self._explain_step(best_formula, state, new_state),
            )

            chain.steps.append(step)
            state = new_state

            # 检查是否达到终止条件
            if state.confidence >= 0.7:
                break

        chain.final_state = state
        return chain

    def _select_formula(
        self,
        state: ReasoningState
    ) -> Tuple[Optional[EmergentFormula], float, Dict[str, Any]]:
        """选择最佳公式

        基于模式匹配和公式置信度选择。
        """
        query = state.query
        best_formula = None
        best_score = 0.0
        best_transformed = {}

        for formula in self.formulas.values():
            # 模式匹配
            match_score, transformed = self._match_pattern(query, formula.pattern)

            if match_score > 0:
                # 综合分数 = 匹配分数 × 公式置信度
                # 简化：不使用成功率，避免冷启动问题
                total_score = match_score * formula.confidence

                if total_score > best_score:
                    best_score = total_score
                    best_formula = formula
                    best_transformed = transformed

        return best_formula, best_score, best_transformed

    def _match_pattern(
        self,
        query: str,
        pattern: str
    ) -> Tuple[float, Dict[str, Any]]:
        """模式匹配

        支持：
        - 精确匹配
        - 前缀匹配 (pattern*)
        - 后缀匹配 (*pattern)
        - 包含匹配 (*pattern*)
        """
        transformed = {}

        if pattern == query:
            return 1.0, transformed

        # 前缀匹配：pattern*
        if pattern.endswith("*"):
            prefix = pattern[:-1]
            if query.startswith(prefix):
                content = query[len(prefix):]
                transformed["content"] = content
                # 匹配分数基于剩余内容长度
                score = len(prefix) / len(query)
                return score, transformed

        # 后缀匹配：*pattern
        if pattern.startswith("*"):
            suffix = pattern[1:]
            if query.endswith(suffix):
                content = query[:-len(suffix)]
                transformed["content"] = content
                score = len(suffix) / len(query)
                return score, transformed

        # 包含匹配：*pattern*
        if pattern.startswith("*") and pattern.endswith("*"):
            middle = pattern[1:-1]
            if middle in query:
                idx = query.index(middle)
                transformed["content"] = query[:idx] + query[idx+len(middle):]
                return 0.7, transformed

        return 0.0, transformed

    def _apply_formula(
        self,
        state: ReasoningState,
        formula: EmergentFormula,
        transformed: Dict[str, Any]
    ) -> ReasoningState:
        """应用公式变换状态"""
        new_state = state.copy()

        # 应用变换规则
        for key, value in formula.transform.items():
            if key == "intent":
                new_state.intent = value
            elif key == "type":
                new_state.context["type"] = value
            elif key == "transform":
                new_state.context["transform"] = value

        # 更新置信度：基于公式匹配质量
        formula.usage_count += 1

        # 置信度 = 公式置信度 × (1 + 成功率)
        success_rate = formula.success_count / max(1, formula.usage_count)
        new_state.confidence = min(1.0, formula.confidence * (1 + 0.5 * success_rate))

        return new_state

    def _explain_step(
        self,
        formula: EmergentFormula,
        input_state: ReasoningState,
        output_state: ReasoningState
    ) -> str:
        """生成步骤解释（涌现的，不硬编码）"""
        changes = []

        if output_state.intent != input_state.intent:
            changes.append(f"意图→{output_state.intent}")

        if output_state.confidence > input_state.confidence:
            changes.append(f"置信度→{output_state.confidence:.0%}")

        if changes:
            return f"应用公式[{formula.pattern}]: {', '.join(changes)}"
        return f"应用公式[{formula.pattern}]"

    def learn_from_success(self, chain: ReasoningChain) -> None:
        """从成功的推理链学习

        提取新的公式或强化现有公式。
        """
        if not chain.steps:
            return

        # 记录成功
        self.successful_chains.append(chain)

        # 强化使用的公式
        for step in chain.steps:
            formula = step.formula
            formula.success_count += 1
            formula.confidence = min(1.0, formula.confidence + 0.1)

        # 尝试提取新公式
        if len(chain.steps) >= 2:
            self._extract_new_formula(chain)

    def _extract_new_formula(self, chain: ReasoningChain) -> None:
        """从推理链提取新公式

        如果发现重复的模式，提取为新公式。
        """
        query = chain.query
        final_intent = chain.final_state.intent if chain.final_state else None

        if not final_intent:
            return

        # 检查是否已有相似公式
        for formula in self.formulas.values():
            if formula.transform.get("intent") == final_intent:
                # 已存在，不重复添加
                return

        # 提取新模式
        # 简化：只提取前缀模式
        if len(query) >= 2:
            # 尝试不同长度的前缀
            for prefix_len in range(1, min(4, len(query))):
                prefix = query[:prefix_len]
                pattern = prefix + "*"

                # 检查是否已有这个模式
                exists = any(f.pattern == pattern for f in self.formulas.values())
                if not exists:
                    self._add_formula(pattern, {"intent": final_intent})
                    break

    def think(self, query: str) -> List[str]:
        """生成思维链（涌现的，不硬编码模板）"""
        chain = self.reason(query)

        thoughts = []
        thoughts.append(f"问题: {query}")

        for step in chain.steps:
            thoughts.append(step.explanation)

        if chain.final_state:
            final = chain.final_state
            thoughts.append(f"结论: 意图={final.intent}, 置信度={final.confidence:.0%}")

        return thoughts

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "num_formulas": len(self.formulas),
            "successful_chains": len(self.successful_chains),
            "formula_usage": {
                f.formula_id: {
                    "pattern": f.pattern,
                    "usage": f.usage_count,
                    "success": f.success_count,
                    "confidence": f.confidence,
                }
                for f in sorted(self.formulas.values(), key=lambda x: -x.usage_count)[:10]
            }
        }
