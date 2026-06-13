"""NLU Agent 主类

整合概率自回归引擎实现自然语言理解。
支持两种引擎：
1. 概率引擎（默认）- 基于贝叶斯自回归
2. 正则引擎 - 基于正则表达式（兼容）
"""

import asyncio
from typing import Dict, List, Optional, Any, Union
from pathlib import Path

from .types import Intent, Entity, NLUResult

# 导入基础类
from ..agent_base import ExpertAgent
from ..types import AgentCapability, Task, TaskResult, AgentState
from ..learning_system import LearningAgent

# 导入概率引擎
from .probabilistic import (
    AutoregressiveIntentClassifier,
    ProbabilisticEntityExtractor,
    BayesianLearner,
    ProbabilityDistribution,
    entropy,
)


class NLUAgent(ExpertAgent, LearningAgent):
    """自然语言理解 Agent

    负责：
    1. 意图识别 - 使用概率自回归模型
    2. 实体提取 - 使用 Viterbi 解码
    3. 参数解析 - 解析为结构化参数
    4. 置信度评估 - 使用信息论方法
    5. 在线学习 - 贝叶斯更新

    自动集成：
    - 注册中心 (AgentRegistry)
    - HTML通信系统 (HTMLCommunicator)
    - 学习系统 (LearningAgent)
    """

    def __init__(
        self,
        agent_id: str = "nlu_001",
        name: str = "语言理解专家",
        registry=None,
        message_store: str = "messages",
        retention_days: int = 7,
        engine: str = "probabilistic",  # "probabilistic" or "regex"
        model_path: Optional[str] = None,
    ):
        # 初始化父类
        ExpertAgent.__init__(self, agent_id, name)
        LearningAgent.__init__(self, agent_id, memory_path=f"experiences/{agent_id}")

        # 配置
        self.registry = registry
        self.message_store = message_store
        self.retention_days = retention_days
        self.engine_type = engine

        # 通信器
        self.communicator = None

        # 根据引擎类型初始化组件
        if engine == "probabilistic":
            self._init_probabilistic_engine(model_path)
        else:
            self._init_regex_engine()

    def _init_probabilistic_engine(self, model_path: Optional[str] = None):
        """初始化概率引擎"""
        self.intent_classifier = AutoregressiveIntentClassifier(
            max_ngram=3,
            smoothing="interpolation",
            alpha=1.0,
        )

        self.entity_extractor = ProbabilisticEntityExtractor()

        self.bayesian_learner = BayesianLearner(
            alpha=1.0,
            learning_rate=0.1,
        )

        # 加载预训练模型
        if model_path and Path(model_path).exists():
            self._load_models(model_path)

        self._is_probabilistic = True

    def _init_regex_engine(self):
        """初始化正则引擎（兼容模式）"""
        from .intent_classifier import IntentClassifier
        from .entity_extractor import EntityExtractor
        from .param_parser import ParamParser

        self.intent_classifier = IntentClassifier()
        self.entity_extractor = EntityExtractor()
        self.param_parser = ParamParser()
        self.bayesian_learner = None
        self._is_probabilistic = False

    def _load_models(self, model_path: str):
        """加载模型"""
        path = Path(model_path)

        intent_model = path / "intent_model.json"
        if intent_model.exists():
            self.intent_classifier = AutoregressiveIntentClassifier.load(str(intent_model))

        entity_model = path / "entity_model.json"
        if entity_model.exists():
            self.entity_extractor = ProbabilisticEntityExtractor.load(str(entity_model))

        learner_model = path / "learner_model.json"
        if learner_model.exists() and self.bayesian_learner:
            self.bayesian_learner = BayesianLearner.load(str(learner_model))

    def save_models(self, model_path: str):
        """保存模型"""
        path = Path(model_path)
        path.mkdir(parents=True, exist_ok=True)

        self.intent_classifier.save(str(path / "intent_model.json"))
        self.entity_extractor.save(str(path / "entity_model.json"))

        if self.bayesian_learner:
            self.bayesian_learner.save(str(path / "learner_model.json"))

    async def initialize(self) -> None:
        """初始化智能体"""
        if self._initialized:
            return

        # 加载能力
        await self._load_capabilities()

        # 创建通信器
        from ..html_communication import HTMLCommunicator
        self.communicator = HTMLCommunicator(
            agent_id=self.agent_id,
            store_path=self.message_store,
            retention_days=self.retention_days
        )

        self._initialized = True

    async def understand(
        self,
        text: str,
        context: Dict[str, Any] = None
    ) -> NLUResult:
        """
        完整理解自然语言

        Args:
            text: 输入文本
            context: 可选的上下文信息

        Returns:
            NLUResult: 完整的理解结果
        """
        if self._is_probabilistic:
            return await self._understand_probabilistic(text, context)
        else:
            return await self._understand_regex(text, context)

    async def _understand_probabilistic(
        self,
        text: str,
        context: Dict[str, Any] = None
    ) -> NLUResult:
        """概率引擎理解"""
        # 1. 意图识别（自回归）
        prediction = self.intent_classifier.predict(text)

        intent = Intent(
            name=prediction.intent,
            confidence=prediction.confidence,
            sub_intents=[],
            raw_text=text,
        )

        # 备选意图
        alternatives = []
        for intent_name, prob in prediction.probabilities.items():
            if intent_name != prediction.intent:
                alternatives.append(Intent(
                    name=intent_name,
                    confidence=prob,
                    sub_intents=[],
                    raw_text=text,
                ))

        # 2. 实体提取（Viterbi）
        entities = self.entity_extractor.extract(text)

        # 转换为 NLU Entity 类型
        nlu_entities = [
            Entity(
                entity_type=e.entity_type,
                value=e.value,
                start=e.start,
                end=e.end,
                confidence=e.confidence,
            )
            for e in entities
        ]

        # 3. 参数解析
        parameters = self._parse_parameters(intent, nlu_entities, context)

        # 4. 置信度（信息论方法）
        # 使用归一化熵计算
        prob_dist = ProbabilityDistribution(prediction.probabilities)
        confidence = prob_dist.confidence()

        return NLUResult(
            text=text,
            intent=intent,
            entities=nlu_entities,
            parameters=parameters,
            confidence=confidence,
            alternatives=alternatives[:3],
        )

    async def _understand_regex(
        self,
        text: str,
        context: Dict[str, Any] = None
    ) -> NLUResult:
        """正则引擎理解（兼容模式）"""
        # 1. 意图识别
        intent = await self.intent_classifier.classify(text)

        # 获取备选意图
        alternatives = await self.intent_classifier.classify_with_alternatives(
            text, top_n=3
        )
        alternatives = [i for i in alternatives if i.name != intent.name]

        # 2. 实体提取
        entities = await self.entity_extractor.extract(text)

        # 3. 参数解析
        parameters = self.param_parser.parse(intent, entities, context)

        # 4. 计算置信度
        confidence = self._calculate_confidence(intent, entities)

        return NLUResult(
            text=text,
            intent=intent,
            entities=entities,
            parameters=parameters,
            confidence=confidence,
            alternatives=alternatives,
        )

    def _parse_parameters(
        self,
        intent: Intent,
        entities: List[Entity],
        context: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """解析参数"""
        params = {
            "operation": intent.name,
            "intent_confidence": intent.confidence,
        }

        # 从实体提取参数
        entity_dict = {}
        for entity in entities:
            key = entity.entity_type
            if key in entity_dict:
                # 多值转为列表
                if not isinstance(entity_dict[key], list):
                    entity_dict[key] = [entity_dict[key]]
                entity_dict[key].append(entity.value)
            else:
                entity_dict[key] = entity.value

        params["entities"] = entity_dict

        # 合并上下文
        if context:
            params["context"] = context

        return params

    def _calculate_confidence(
        self,
        intent: Intent,
        entities: List[Entity]
    ) -> float:
        """计算整体置信度"""
        base_confidence = intent.confidence
        entity_bonus = min(len(entities) * 0.05, 0.2)

        if entities:
            entity_confidence = sum(e.confidence for e in entities) / len(entities)
        else:
            entity_confidence = 0.5

        return min(base_confidence * 0.6 + entity_bonus + entity_confidence * 0.2, 1.0)

    # ==================== 训练方法 ====================

    def train_intent(
        self,
        training_data: List[tuple],
        entity_data: Optional[List[tuple]] = None,
    ) -> None:
        """
        训练意图分类器和实体提取器

        Args:
            training_data: [(text, intent), ...]
            entity_data: [(text, [(start, end, entity_type), ...]), ...]
        """
        if self._is_probabilistic:
            # 训练意图分类器
            self.intent_classifier.train(training_data)

            # 训练实体提取器
            if entity_data:
                self.entity_extractor.train(entity_data)

            # 更新贝叶斯学习器
            from .probabilistic.bayesian_learner import LearningExample
            for text, intent in training_data:
                self.bayesian_learner.update(LearningExample(
                    text=text,
                    intent=intent,
                    success=True,
                ))

    def learn_from_feedback(
        self,
        text: str,
        correct_intent: str,
        correct_entities: List[tuple] = None,
    ) -> None:
        """
        从反馈学习

        Args:
            text: 文本
            correct_intent: 正确意图
            correct_entities: 正确实体 [(start, end, type), ...]
        """
        if not self._is_probabilistic:
            return

        # 在线更新意图分类器
        self.intent_classifier.update_online(text, correct_intent)

        # 在线更新实体提取器
        if correct_entities:
            self.entity_extractor.update_online(text, correct_entities)

        # 更新贝叶斯学习器
        from .probabilistic.bayesian_learner import LearningExample
        self.bayesian_learner.update(LearningExample(
            text=text,
            intent=correct_intent,
            entities=correct_entities or [],
            success=True,
        ))

    # ==================== 任务处理 ====================

    async def process_task(self, task: Task) -> TaskResult:
        """处理任务"""
        self.state = AgentState.PROCESSING

        try:
            operation = task.operation

            if operation == "understand":
                text = task.parameters.get("text", "")
                context = task.parameters.get("context")

                result = await self.understand(text, context)

                return TaskResult(
                    task_id=task.task_id,
                    agent_id=self.agent_id,
                    success=True,
                    statistics=result.to_task_params()
                )

            elif operation == "analyze_intent":
                text = task.parameters.get("text", "")

                if self._is_probabilistic:
                    prediction = self.intent_classifier.predict(text)
                    return TaskResult(
                        task_id=task.task_id,
                        agent_id=self.agent_id,
                        success=True,
                        statistics={
                            "intent": prediction.intent,
                            "confidence": prediction.confidence,
                            "probabilities": prediction.probabilities,
                            "entropy": prediction.entropy,
                        }
                    )
                else:
                    intent = await self.intent_classifier.classify(text)
                    return TaskResult(
                        task_id=task.task_id,
                        agent_id=self.agent_id,
                        success=True,
                        statistics={
                            "intent": intent.name,
                            "confidence": intent.confidence,
                        }
                    )

            elif operation == "extract_entities":
                text = task.parameters.get("text", "")

                if self._is_probabilistic:
                    entities = self.entity_extractor.extract(text)
                    return TaskResult(
                        task_id=task.task_id,
                        agent_id=self.agent_id,
                        success=True,
                        statistics={
                            "entities": [
                                {"type": e.entity_type, "value": e.value, "confidence": e.confidence}
                                for e in entities
                            ]
                        }
                    )
                else:
                    entities = await self.entity_extractor.extract(text)
                    return TaskResult(
                        task_id=task.task_id,
                        agent_id=self.agent_id,
                        success=True,
                        statistics={
                            "entities": [
                                {"type": e.entity_type, "value": e.value}
                                for e in entities
                            ]
                        }
                    )

            elif operation == "train":
                # 训练操作
                training_data = task.parameters.get("training_data", [])
                entity_data = task.parameters.get("entity_data", [])

                self.train_intent(training_data, entity_data if entity_data else None)

                return TaskResult(
                    task_id=task.task_id,
                    agent_id=self.agent_id,
                    success=True,
                    statistics={"message": f"Trained with {len(training_data)} samples"}
                )

            elif operation == "learn":
                # 在线学习
                text = task.parameters.get("text", "")
                intent = task.parameters.get("intent")
                entities = task.parameters.get("entities", [])

                self.learn_from_feedback(text, intent, entities)

                return TaskResult(
                    task_id=task.task_id,
                    agent_id=self.agent_id,
                    success=True,
                    statistics={"message": "Learning completed"}
                )

            else:
                return TaskResult(
                    task_id=task.task_id,
                    agent_id=self.agent_id,
                    success=False,
                    error=f"Unknown operation: {operation}"
                )

        except Exception as e:
            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=False,
                error=str(e)
            )
        finally:
            self.state = AgentState.IDLE

    async def get_capabilities(self) -> List[AgentCapability]:
        """获取能力列表"""
        capabilities = [
            AgentCapability(
                name="natural_language_understanding",
                description="理解自然语言，提取意图和实体",
                supported_operations=["understand", "analyze_intent", "extract_entities"]
            ),
            AgentCapability(
                name="probabilistic_reasoning",
                description="概率推理和置信度评估",
                supported_operations=["understand", "analyze_intent"]
            ),
        ]

        if self._is_probabilistic:
            capabilities.append(AgentCapability(
                name="online_learning",
                description="在线学习和模型更新",
                supported_operations=["train", "learn"]
            ))

        return capabilities

    def get_info(self) -> Dict[str, Any]:
        """获取Agent信息"""
        info = super().get_info()
        info["engine"] = "probabilistic" if self._is_probabilistic else "regex"
        info["capabilities"].extend([
            {"name": "意图识别", "description": "概率自回归模型"},
            {"name": "实体提取", "description": "Viterbi 解码"},
            {"name": "置信度评估", "description": "信息论方法"},
        ])
        return info

    # ==================== 便捷方法 ====================

    def get_supported_intents(self) -> List[str]:
        """获取支持的意图列表"""
        if self._is_probabilistic:
            return self.intent_classifier.get_intents()
        else:
            return self.intent_classifier.get_supported_intents()

    def get_supported_entity_types(self) -> List[str]:
        """获取支持的实体类型"""
        if self._is_probabilistic:
            return self.entity_extractor.get_supported_entity_types()
        else:
            return self.entity_extractor.get_supported_types()

    def add_intent_pattern(self, intent: str, patterns: List[str]) -> None:
        """添加意图模式（仅正则引擎支持）"""
        if not self._is_probabilistic:
            self.intent_classifier.add_intent_pattern(intent, patterns)
        else:
            # 概率引擎需要训练数据
            for pattern in patterns:
                self.intent_classifier.update_online(pattern, intent)

    def add_entity_pattern(self, entity_type: str, patterns: List[str]) -> None:
        """添加实体模式（仅正则引擎支持）"""
        if not self._is_probabilistic:
            self.entity_extractor.add_entity_pattern(entity_type, patterns)

    def get_confidence_explanation(self, text: str) -> Dict[str, Any]:
        """获取置信度解释

        返回详细的置信度分析
        """
        if not self._is_probabilistic:
            return {"error": "Only probabilistic engine supports this feature"}

        prediction = self.intent_classifier.predict(text)

        # 特征重要性
        feature_importance = self.intent_classifier.get_feature_importance(
            text, prediction.intent
        )

        return {
            "predicted_intent": prediction.intent,
            "confidence": prediction.confidence,
            "entropy": prediction.entropy,
            "normalized_entropy": prediction.entropy / math.log2(len(prediction.probabilities)) if len(prediction.probabilities) > 1 else 0,
            "probabilities": prediction.probabilities,
            "top_features": dict(list(feature_importance.items())[:10]),
        }


# 导入 math 用于置信度解释
import math
