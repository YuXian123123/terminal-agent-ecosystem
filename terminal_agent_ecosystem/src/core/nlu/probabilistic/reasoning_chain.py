"""推理链模块

基于知识黑洞的推理链实现，支持多步推理和思维链。

核心思想：
1. 推理是知识点的轨迹运动
2. 每步推理由引力驱动
3. 推理链是知识点序列的最优路径

数学基础：
1. 推理步：r_{t+1} = r_t + v_t × dt + F_t × dt²
2. 路径概率：P(path) = ∏ P(step_i)
3. 推理置信度：confidence = exp(-λ × path_length) × ∏ confidence_i
"""

import math
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict
from enum import Enum


class ReasoningStep:
    """推理步骤"""

    def __init__(
        self,
        step_id: int,
        input_state: Dict[str, Any],
        output_state: Dict[str, Any],
        action: str,
        confidence: float,
        evidence: List[str] = None,
    ):
        self.step_id = step_id
        self.input_state = input_state
        self.output_state = output_state
        self.action = action  # 推理动作：归纳、演绎、类比、转换
        self.confidence = confidence
        self.evidence = evidence or []
        self.reasoning_text = ""  # 自然语言解释

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "input_state": self.input_state,
            "output_state": self.output_state,
            "action": self.action,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "reasoning_text": self.reasoning_text,
        }


class ReasoningChain:
    """推理链"""

    def __init__(self, query: str):
        self.query = query
        self.steps: List[ReasoningStep] = []
        self.final_result: Optional[Dict[str, Any]] = None
        self.total_confidence: float = 0.0
        self.path_probability: float = 0.0

    def add_step(self, step: ReasoningStep) -> None:
        """添加推理步骤"""
        self.steps.append(step)

    def compute_total_confidence(self) -> float:
        """计算总置信度"""
        if not self.steps:
            return 0.0

        # 路径衰减
        decay = math.exp(-0.1 * len(self.steps))

        # 各步骤置信度的乘积
        product = 1.0
        for step in self.steps:
            product *= step.confidence

        self.total_confidence = decay * product
        return self.total_confidence

    def compute_path_probability(self) -> float:
        """计算路径概率"""
        if not self.steps:
            return 0.0

        # 对数概率求和
        log_prob = 0.0
        for step in self.steps:
            log_prob += math.log(step.confidence + 1e-10)

        self.path_probability = math.exp(log_prob)
        return self.path_probability

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "steps": [s.to_dict() for s in self.steps],
            "final_result": self.final_result,
            "total_confidence": self.compute_total_confidence(),
            "path_probability": self.compute_path_probability(),
            "num_steps": len(self.steps),
        }

    def get_reasoning_text(self) -> str:
        """获取完整推理文本"""
        texts = [f"问题: {self.query}"]
        for step in self.steps:
            if step.reasoning_text:
                texts.append(f"步骤{step.step_id}: {step.reasoning_text}")
        if self.final_result:
            texts.append(f"结论: {self.final_result}")
        return "\n".join(texts)


class ReasoningAction(Enum):
    """推理动作类型"""
    INDUCTION = "induction"       # 归纳：从特殊到一般
    DEDUCTION = "deduction"       # 演绎：从一般到特殊
    ANALOGY = "analogy"           # 类比：相似性推理
    TRANSFORMATION = "transform"  # 转换：语义变换
    ABSTRACTION = "abstract"      # 抽象：提取共性
    INSTANTIATION = "instance"    # 实例化：具体化


class ReasoningEngine:
    """推理引擎

    基于知识黑洞的推理链生成。
    """

    def __init__(self, knowledge_system, word_vector_db=None):
        """
        Args:
            knowledge_system: 知识黑洞系统实例
            word_vector_db: 词向量数据库实例
        """
        self.knowledge_system = knowledge_system
        self.word_vector_db = word_vector_db

        # 推理规则库
        self.rules: List[Dict[str, Any]] = []

        # 推理历史（用于学习）
        self.reasoning_history: List[ReasoningChain] = []

        # 参数
        self.max_steps = 5
        self.confidence_threshold = 0.3
        self.similarity_threshold = 0.5

    def add_rule(self, rule: Dict[str, Any]) -> None:
        """添加推理规则

        规则格式：
        {
            "condition": "intent == 'analyze'",
            "action": ReasoningAction.DEDUCTION,
            "transform": lambda state: {...},
            "confidence": 0.8,
        }
        """
        self.rules.append(rule)

    def reason(self, query: str, context: Dict[str, Any] = None) -> ReasoningChain:
        """执行推理

        Args:
            query: 查询文本
            context: 初始上下文

        Returns:
            推理链
        """
        chain = ReasoningChain(query)

        # 初始状态
        current_state = {
            "query": query,
            "intent": None,
            "entities": [],
            "confidence": 0.0,
            **(context or {}),
        }

        # 初始意图识别
        result = self.knowledge_system.understand(query)
        current_state["intent"] = result.get("intent", "unknown")
        current_state["confidence"] = result.get("confidence", 0.0)

        # 添加初始步骤
        initial_step = ReasoningStep(
            step_id=0,
            input_state={"query": query},
            output_state=current_state.copy(),
            action="understand",
            confidence=result.get("confidence", 0.0),
            evidence=[f"意图识别: {current_state['intent']}"],
        )
        initial_step.reasoning_text = f"识别到意图 '{current_state['intent']}'，置信度 {result.get('confidence', 0.0):.2%}"
        chain.add_step(initial_step)

        # 推理循环
        for step_id in range(1, self.max_steps + 1):
            # 检查是否达到终止条件
            if current_state.get("confidence", 0) >= 1.0 - self.confidence_threshold:
                break

            # 选择最佳推理动作
            action, next_state, action_confidence = self._select_action(
                current_state, chain
            )

            if action is None:
                break

            # 执行推理步骤
            step = ReasoningStep(
                step_id=step_id,
                input_state=current_state.copy(),
                output_state=next_state,
                action=action.value if isinstance(action, ReasoningAction) else action,
                confidence=action_confidence,
            )

            # 生成推理文本
            step.reasoning_text = self._generate_reasoning_text(
                action, current_state, next_state
            )

            chain.add_step(step)
            current_state = next_state

        # 设置最终结果
        chain.final_result = {
            "intent": current_state.get("intent"),
            "confidence": current_state.get("confidence"),
            "conclusion": self._generate_conclusion(current_state),
        }

        # 保存历史
        self.reasoning_history.append(chain)

        return chain

    def _select_action(
        self,
        current_state: Dict[str, Any],
        chain: ReasoningChain,
    ) -> Tuple[Optional[ReasoningAction], Dict[str, Any], float]:
        """选择最佳推理动作

        基于当前状态选择能最大提升置信度的动作
        """
        best_action = None
        best_next_state = current_state.copy()
        best_confidence = 0.0

        # 尝试各种推理动作
        actions = [
            (ReasoningAction.DEDUCTION, self._deduce),
            (ReasoningAction.INDUCTION, self._induce),
            (ReasoningAction.ANALOGY, self._analogize),
            (ReasoningAction.TRANSFORMATION, self._transform),
        ]

        for action_type, action_func in actions:
            try:
                next_state, confidence = action_func(current_state, chain)
                if confidence > best_confidence:
                    best_action = action_type
                    best_next_state = next_state
                    best_confidence = confidence
            except Exception:
                continue

        return best_action, best_next_state, best_confidence

    def _deduce(
        self,
        state: Dict[str, Any],
        chain: ReasoningChain,
    ) -> Tuple[Dict[str, Any], float]:
        """演绎推理：从一般规则推导具体结论"""
        next_state = state.copy()
        confidence_boost = 0.1

        # 检查是否有匹配的规则
        for rule in self.rules:
            condition = rule.get("condition", "")
            try:
                # 简单的条件求值
                if self._evaluate_condition(condition, state):
                    transform = rule.get("transform")
                    if callable(transform):
                        next_state.update(transform(state))
                        confidence_boost = max(confidence_boost, rule.get("confidence", 0.1))
            except Exception:
                continue

        # 基于意图的演绎
        intent = state.get("intent", "")
        if intent in ["analyze", "query"]:
            # 演绎：需要数据源
            next_state["requires_data"] = True
            next_state["reasoning_type"] = "data_analysis"
            confidence_boost = 0.15
        elif intent in ["clean", "read"]:
            # 演绎：需要文件操作
            next_state["requires_file"] = True
            next_state["reasoning_type"] = "file_operation"
            confidence_boost = 0.2

        # 更新置信度
        next_state["confidence"] = min(1.0, state.get("confidence", 0.5) + confidence_boost)

        return next_state, confidence_boost

    def _induce(
        self,
        state: Dict[str, Any],
        chain: ReasoningChain,
    ) -> Tuple[Dict[str, Any], float]:
        """归纳推理：从具体实例归纳一般规律"""
        next_state = state.copy()

        # 从历史推理中归纳模式
        similar_queries = self._find_similar_history(state.get("query", ""))
        if similar_queries:
            # 找到相似案例，提升置信度
            avg_confidence = sum(h.compute_total_confidence() for h in similar_queries) / len(similar_queries)
            next_state["confidence"] = max(state.get("confidence", 0.5), avg_confidence)
            next_state["induced_from"] = len(similar_queries)
            return next_state, 0.1

        # 无历史案例，使用词向量相似性归纳
        if self.word_vector_db:
            query = state.get("query", "")
            # 查找相似意图的知识点
            for intent, indices in self.knowledge_system.engine.label_to_indices.items():
                for idx in indices:
                    stored_text = self.knowledge_system.engine.index_to_text.get(idx, "")
                    sim = self.word_vector_db.text_similarity(query, stored_text)
                    if sim > self.similarity_threshold:
                        next_state["intent"] = intent
                        next_state["confidence"] = max(state.get("confidence", 0.5), sim)
                        return next_state, sim * 0.2

        return next_state, 0.05

    def _analogize(
        self,
        state: Dict[str, Any],
        chain: ReasoningChain,
    ) -> Tuple[Dict[str, Any], float]:
        """类比推理：通过相似性推断"""
        next_state = state.copy()
        confidence_boost = 0.0

        # 获取当前意图
        intent = state.get("intent", "")

        # 类比映射表
        analogy_map = {
            "analyze": ["统计", "计算", "评估", "研究"],
            "clean": ["清洗", "清理", "整理", "处理"],
            "read": ["读取", "加载", "导入", "打开"],
            "report": ["生成", "创建", "导出", "制作"],
            "query": ["查询", "搜索", "查找", "检索"],
        }

        # 检查是否有类比关系
        query = state.get("query", "")
        for base_intent, analogies in analogy_map.items():
            for analogy in analogies:
                if analogy in query and intent != base_intent:
                    # 发现类比，可能意图识别有误
                    next_state["analogous_intent"] = base_intent
                    next_state["analogy_confidence"] = 0.7
                    confidence_boost = 0.1
                    break

        next_state["confidence"] = min(1.0, state.get("confidence", 0.5) + confidence_boost)

        return next_state, confidence_boost

    def _transform(
        self,
        state: Dict[str, Any],
        chain: ReasoningChain,
    ) -> Tuple[Dict[str, Any], float]:
        """转换推理：语义变换"""
        next_state = state.copy()

        # 简单的语义转换
        query = state.get("query", "")

        # 同义词转换
        synonyms = {
            "帮我": "",
            "请": "",
            "一下": "",
            "那个": "",
            "这个": "",
        }

        transformed_query = query
        for old, new in synonyms.items():
            transformed_query = transformed_query.replace(old, new)

        if transformed_query != query:
            next_state["transformed_query"] = transformed_query.strip()

            # 重新识别意图
            result = self.knowledge_system.understand(transformed_query.strip())
            if result.get("confidence", 0) > state.get("confidence", 0):
                next_state["intent"] = result.get("intent")
                next_state["confidence"] = result.get("confidence")
                return next_state, result.get("confidence", 0.1) - state.get("confidence", 0)

        return next_state, 0.05

    def _evaluate_condition(self, condition: str, state: Dict[str, Any]) -> bool:
        """评估条件表达式"""
        # 简单的条件解析
        if "==" in condition:
            parts = condition.split("==")
            if len(parts) == 2:
                var = parts[0].strip()
                val = parts[1].strip().strip("'\"")
                return str(state.get(var, "")) == val
        return False

    def _find_similar_history(self, query: str) -> List[ReasoningChain]:
        """查找相似的推理历史"""
        similar = []
        for history in self.reasoning_history[-20:]:  # 最近20条
            if self.word_vector_db:
                sim = self.word_vector_db.text_similarity(query, history.query)
                if sim > self.similarity_threshold:
                    similar.append(history)
        return similar

    def _generate_reasoning_text(
        self,
        action: ReasoningAction,
        from_state: Dict[str, Any],
        to_state: Dict[str, Any],
    ) -> str:
        """生成推理步骤的自然语言描述"""
        action_texts = {
            ReasoningAction.DEDUCTION: "演绎推理",
            ReasoningAction.INDUCTION: "归纳推理",
            ReasoningAction.ANALOGY: "类比推理",
            ReasoningAction.TRANSFORMATION: "语义转换",
        }

        action_name = action_texts.get(action, str(action))

        # 描述状态变化
        changes = []
        for key in set(from_state.keys()) | set(to_state.keys()):
            old_val = from_state.get(key)
            new_val = to_state.get(key)
            if old_val != new_val and key not in ["confidence"]:
                changes.append(f"{key}: {old_val} → {new_val}")

        text = f"{action_name}"
        if changes:
            text += f"，{'; '.join(changes[:3])}"

        return text

    def _generate_conclusion(self, state: Dict[str, Any]) -> str:
        """生成结论文本"""
        intent = state.get("intent", "unknown")
        confidence = state.get("confidence", 0.0)

        intent_descriptions = {
            "analyze": "进行数据分析",
            "clean": "清洗数据",
            "read": "读取文件或数据",
            "report": "生成报告",
            "query": "查询信息",
        }

        description = intent_descriptions.get(intent, f"执行'{intent}'操作")

        if confidence >= 0.8:
            return f"建议{description}（高置信度）"
        elif confidence >= 0.5:
            return f"可能需要{description}"
        else:
            return f"不确定，可能需要{description}"

    def get_stats(self) -> Dict[str, Any]:
        """获取推理引擎统计信息"""
        total_chains = len(self.reasoning_history)
        avg_steps = 0.0
        avg_confidence = 0.0

        if total_chains > 0:
            avg_steps = sum(len(c.steps) for c in self.reasoning_history) / total_chains
            avg_confidence = sum(c.compute_total_confidence() for c in self.reasoning_history) / total_chains

        return {
            "total_reasoning_chains": total_chains,
            "average_steps": avg_steps,
            "average_confidence": avg_confidence,
            "num_rules": len(self.rules),
        }

    def clear_history(self) -> None:
        """清空推理历史"""
        self.reasoning_history = []


class ChainOfThoughtReasoner:
    """思维链推理器

    实现链式思考（Chain-of-Thought）推理
    """

    def __init__(self, knowledge_system, word_vector_db=None):
        self.knowledge_system = knowledge_system
        self.word_vector_db = word_vector_db

        # 思维模板
        self.thought_templates = {
            "analyze": [
                "首先，需要确定分析的目标：{target}",
                "然后，收集相关的数据源：{data_source}",
                "接着，应用分析方法：{method}",
                "最后，得出分析结论：{conclusion}",
            ],
            "query": [
                "首先，理解查询条件：{condition}",
                "然后，确定搜索范围：{scope}",
                "接着，执行查询操作",
                "最后，返回查询结果：{result}",
            ],
            "clean": [
                "首先，识别数据问题：{problem}",
                "然后，选择清洗策略：{strategy}",
                "接着，执行清洗操作",
                "最后，验证清洗结果",
            ],
        }

    def think(self, query: str) -> List[str]:
        """生成思维链"""
        # 识别意图
        result = self.knowledge_system.understand(query)
        intent = result.get("intent", "unknown")

        # 获取思维模板
        template = self.thought_templates.get(intent, [
            f"意图识别：{intent}",
            f"置信度：{result.get('confidence', 0):.2%}",
            "执行相应操作...",
        ])

        # 填充模板
        thoughts = []
        for thought in template:
            # 简单的变量替换
            filled = thought.format(
                target=query,
                data_source="用户数据",
                method="统计分析",
                conclusion="待定",
                condition=query,
                scope="全部数据",
                result="待查询",
                problem="数据质量问题",
                strategy="自动检测并修复",
            )
            thoughts.append(filled)

        return thoughts

    def explain(self, query: str) -> str:
        """生成推理解释"""
        thoughts = self.think(query)
        return "\n".join(f"{i+1}. {t}" for i, t in enumerate(thoughts))
