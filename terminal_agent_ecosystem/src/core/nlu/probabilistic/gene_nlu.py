"""基因化概率 NLU 系统

参考 python_gu_v1.0.5 的基因架构设计：
1. 统一接口 - 所有学习单元都是 Gene
2. 分层隔离 - CORE/LEARNED/RUNTIME
3. 经验学习 - 每次预测后从反馈学习
"""

import math
from typing import Dict, List, Tuple, Optional, Any, Callable
from collections import defaultdict
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from enum import Enum
import numpy as np


# ==================== 核心类型 ====================

class DataType(Enum):
    """数据类型"""
    TEXT = "text"
    VECTOR = "vector"
    PROBABILITY = "probability"
    LABEL = "label"
    PARAMETERS = "parameters"


class GeneSource(Enum):
    """基因来源（分层）"""
    CORE = "core"              # 核心层：只读，预定义
    LEARNED = "learned"        # 学习层：从数据学习得到
    RUNTIME = "runtime"        # 运行时：临时生成


@dataclass
class GeneContext:
    """基因执行上下文"""
    mode: str = "forward"      # forward/backward/learn
    data: Dict[str, Any] = field(default_factory=dict)
    state: Dict[str, Any] = field(default_factory=dict)
    config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GeneResult:
    """基因执行结果"""
    success: bool = True
    value: Any = None
    value_type: DataType = DataType.TEXT
    gradients: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    error: Optional[str] = None


# ==================== 基因接口 ====================

class Gene(ABC):
    """基因统一接口

    所有学习单元都实现这个接口。
    参考 python_gu_v1.0.5 的 Gene 接口设计。
    """

    @abstractmethod
    def get_gene_id(self) -> str:
        """获取基因ID"""
        pass

    @abstractmethod
    def get_name(self) -> str:
        """获取基因名称"""
        pass

    @abstractmethod
    def get_input_type(self) -> DataType:
        """输入类型"""
        pass

    @abstractmethod
    def get_output_type(self) -> DataType:
        """输出类型"""
        pass

    @abstractmethod
    def exec(self, context: GeneContext) -> GeneResult:
        """统一执行入口"""
        pass

    def validate(self, context: GeneContext) -> bool:
        """验证输入"""
        return True


# ==================== 核心基因 ====================

class TokenizerGene(Gene):
    """分词基因 - 使用 PMI 统计发现词边界

    基因编号: NLU_00001
    输入: TEXT
    输出: TEXT (分词后的列表)

    原理：
    PMI(w₁, w₂) = log(P(w₁w₂) / (P(w₁)P(w₂)))
    高 PMI 表示两个字经常一起出现，可能是同一个词
    """

    def __init__(self):
        # 字符共现统计
        self.char_counts: Dict[str, int] = defaultdict(int)
        self.bigram_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        self.total_chars = 0
        self.total_bigrams = 0

        # PMI 阈值
        self.pmi_threshold = 2.0

        # 已学习
        self._learned = False

    def get_gene_id(self) -> str:
        return "NLU_00001"

    def get_name(self) -> str:
        return "PMITokenizer"

    def get_input_type(self) -> DataType:
        return DataType.TEXT

    def get_output_type(self) -> DataType:
        return DataType.TEXT  # 返回 List[str]

    def exec(self, context: GeneContext) -> GeneResult:
        mode = context.mode

        if mode == "forward":
            return self._tokenize(context)
        elif mode == "learn":
            return self._learn(context)
        else:
            return GeneResult(success=False, error=f"Unknown mode: {mode}")

    def _tokenize(self, context: GeneContext) -> GeneResult:
        """分词"""
        text = context.data.get("text", "")
        if not text:
            return GeneResult(value=[], value_type=DataType.TEXT)

        if not self._learned:
            # 未学习，简单字符分割
            tokens = self._simple_tokenize(text)
        else:
            # 使用 PMI 分词
            tokens = self._pmi_tokenize(text)

        return GeneResult(value=tokens, value_type=DataType.TEXT)

    def _simple_tokenize(self, text: str) -> List[str]:
        """简单分词"""
        tokens = []
        current = []

        for char in text:
            if '一' <= char <= '鿿':
                if current:
                    tokens.append(''.join(current).lower())
                    current = []
                tokens.append(char)
            elif char.isalnum():
                current.append(char)
            else:
                if current:
                    tokens.append(''.join(current).lower())
                    current = []

        if current:
            tokens.append(''.join(current).lower())

        return [t for t in tokens if t]

    def _pmi_tokenize(self, text: str) -> List[str]:
        """PMI 分词"""
        tokens = []
        chars = list(text)

        i = 0
        while i < len(chars):
            if '一' <= chars[i] <= '鿿':
                # 尝试合并相邻的中文字符
                current_word = [chars[i]]
                j = i + 1

                while j < len(chars) and '一' <= chars[j] <= '鿿':
                    # 计算 PMI
                    c1, c2 = chars[j-1], chars[j]
                    pmi = self._compute_pmi(c1, c2)

                    if pmi > self.pmi_threshold:
                        current_word.append(chars[j])
                        j += 1
                    else:
                        break

                tokens.append(''.join(current_word))
                i = j
            elif chars[i].isalnum():
                # 英文/数字
                current = [chars[i]]
                j = i + 1
                while j < len(chars) and chars[j].isalnum():
                    current.append(chars[j])
                    j += 1
                tokens.append(''.join(current).lower())
                i = j
            else:
                i += 1

        return [t for t in tokens if t]

    def _compute_pmi(self, c1: str, c2: str) -> float:
        """计算 PMI"""
        bigram = (c1, c2)
        p_bigram = self.bigram_counts.get(bigram, 0) / max(self.total_bigrams, 1)
        p_c1 = self.char_counts.get(c1, 0) / max(self.total_chars, 1)
        p_c2 = self.char_counts.get(c2, 0) / max(self.total_chars, 1)

        if p_bigram > 0 and p_c1 > 0 and p_c2 > 0:
            return math.log(p_bigram / (p_c1 * p_c2))
        return 0.0

    def _learn(self, context: GeneContext) -> GeneResult:
        """学习"""
        texts = context.data.get("texts", [])

        for text in texts:
            chars = list(text)
            for char in chars:
                self.char_counts[char] += 1
                self.total_chars += 1

            for i in range(len(chars) - 1):
                bigram = (chars[i], chars[i+1])
                self.bigram_counts[bigram] += 1
                self.total_bigrams += 1

        self._learned = True

        return GeneResult(
            value={"learned_texts": len(texts)},
            metrics={"vocabulary": len(self.char_counts), "bigrams": len(self.bigram_counts)}
        )


class IntentClassifierGene(Gene):
    """意图分类基因 - 使用概率自回归

    基因编号: NLU_00002
    输入: TEXT (tokens)
    输出: LABEL (intent) + PROBABILITY

    公式:
    P(intent | tokens) ∝ P(intent) × ∏ P(token | intent, context)

    支持在线学习，每次预测后从反馈更新概率。
    """

    def __init__(self):
        # 意图先验 P(intent)
        self.intent_counts: Dict[str, int] = defaultdict(int)
        self.total_intents = 0

        # 词-意图条件概率 P(token | intent)
        self.token_intent_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.intent_token_totals: Dict[str, int] = defaultdict(int)

        # N-gram 条件概率
        self.ngram_counts: Dict[str, Dict[Tuple, int]] = defaultdict(lambda: defaultdict(int))
        self.ngram_totals: Dict[str, int] = defaultdict(int)

        # 平滑参数
        self.alpha = 1.0
        self.lambda_weights = [0.6, 0.3, 0.1]  # unigram, bigram, trigram

        # 学习率（用于在线更新）
        self.learning_rate = 0.1

        # 经验记录（用于持续学习）
        self.experience_count = 0
        self.correct_count = 0

        # 已学习
        self._learned = False

    def get_gene_id(self) -> str:
        return "NLU_00002"

    def get_name(self) -> str:
        return "AutoregressiveIntentClassifier"

    def get_input_type(self) -> DataType:
        return DataType.TEXT

    def get_output_type(self) -> DataType:
        return DataType.LABEL

    def exec(self, context: GeneContext) -> GeneResult:
        mode = context.mode

        if mode == "forward":
            return self._predict(context)
        elif mode == "learn":
            return self._learn(context)
        elif mode == "update":
            return self._update_from_feedback(context)
        else:
            return GeneResult(success=False, error=f"Unknown mode: {mode}")

    def _predict(self, context: GeneContext) -> GeneResult:
        """预测意图"""
        tokens = context.data.get("tokens", [])

        if not self._learned or not self.intent_counts:
            return GeneResult(
                value=("unknown", 0.0, {}),
                value_type=DataType.LABEL
            )

        # 计算每个意图的对数概率
        log_probs: Dict[str, float] = {}

        for intent in self.intent_counts:
            # 先验
            prior = self.intent_counts[intent] / self.total_intents
            log_prob = math.log(prior + 1e-10)

            # 自回归：每个词的条件概率
            for i, token in enumerate(tokens):
                p = self._get_token_prob(token, intent, tokens, i)
                log_prob += math.log(p + 1e-10)

            log_probs[intent] = log_prob

        # Softmax 归一化
        probabilities = self._softmax(log_probs)

        # 最佳意图
        best_intent = max(probabilities, key=probabilities.get)
        confidence = probabilities[best_intent]

        # 保存预测到状态（用于后续反馈）
        context.state["last_prediction"] = {
            "tokens": tokens,
            "intent": best_intent,
            "confidence": confidence,
            "probabilities": probabilities,
        }

        return GeneResult(
            value=(best_intent, confidence, probabilities),
            value_type=DataType.LABEL,
            metrics={"entropy": self._entropy(probabilities)}
        )

    def _get_token_prob(self, token: str, intent: str, tokens: List[str], i: int) -> float:
        """获取词的条件概率（插值平滑）"""
        # Unigram
        total = self.intent_token_totals[intent] + self.alpha * len(self._get_vocabulary())
        unigram_count = self.token_intent_counts[intent].get(token, 0)
        p1 = (unigram_count + self.alpha) / total

        # Bigram
        if i >= 1:
            bigram = (tokens[i-1], token)
            bigram_total = self.ngram_totals.get(f"{intent}_2", 0) + self.alpha
            bigram_count = self.ngram_counts.get(f"{intent}_2", {}).get(bigram, 0)
            p2 = (bigram_count + self.alpha) / bigram_total
        else:
            p2 = p1

        # Trigram
        if i >= 2:
            trigram = (tokens[i-2], tokens[i-1], token)
            trigram_total = self.ngram_totals.get(f"{intent}_3", 0) + self.alpha
            trigram_count = self.ngram_counts.get(f"{intent}_3", {}).get(trigram, 0)
            p3 = (trigram_count + self.alpha) / trigram_total
        else:
            p3 = p1

        # 插值
        return (
            self.lambda_weights[0] * p1 +
            self.lambda_weights[1] * p2 +
            self.lambda_weights[2] * p3
        )

    def _get_vocabulary(self) -> set:
        """获取词汇表"""
        vocab = set()
        for intent, tokens in self.token_intent_counts.items():
            vocab.update(tokens.keys())
        return vocab

    def _learn(self, context: GeneContext) -> GeneResult:
        """批量学习"""
        data = context.data.get("data", [])  # [(tokens, intent), ...]

        for tokens, intent in data:
            # 更新意图计数
            self.intent_counts[intent] += 1
            self.total_intents += 1

            # 更新词-意图计数
            for token in tokens:
                self.token_intent_counts[intent][token] += 1
                self.intent_token_totals[intent] += 1

            # 更新 n-gram 计数
            for i in range(len(tokens)):
                if i >= 1:
                    bigram = tuple(tokens[i-1:i+1])
                    self.ngram_counts[f"{intent}_2"][bigram] += 1
                    self.ngram_totals[f"{intent}_2"] += 1

                if i >= 2:
                    trigram = tuple(tokens[i-2:i+1])
                    self.ngram_counts[f"{intent}_3"][trigram] += 1
                    self.ngram_totals[f"{intent}_3"] += 1

        self._learned = True

        return GeneResult(
            value={"learned_samples": len(data)},
            metrics={
                "intents": len(self.intent_counts),
                "vocabulary": len(self._get_vocabulary()),
            }
        )

    def _update_from_feedback(self, context: GeneContext) -> GeneResult:
        """从反馈更新（在线学习）"""
        tokens = context.data.get("tokens", [])
        correct_intent = context.data.get("intent")
        was_correct = context.data.get("correct", True)
        weight = self.learning_rate if was_correct else -self.learning_rate * 0.5

        self.experience_count += 1
        if was_correct:
            self.correct_count += 1

        # 更新意图计数
        self.intent_counts[correct_intent] += max(0.1, weight)
        self.total_intents += max(0.1, weight)

        # 更新词-意图计数
        for token in tokens:
            delta = max(0.1, weight)
            self.token_intent_counts[correct_intent][token] += delta
            self.intent_token_totals[correct_intent] += delta

        # 计算新的准确率
        accuracy = self.correct_count / max(self.experience_count, 1)

        return GeneResult(
            value={"updated": True, "accuracy": accuracy},
            metrics={
                "experience_count": self.experience_count,
                "correct_count": self.correct_count,
                "accuracy": accuracy,
            }
        )

    def _softmax(self, log_probs: Dict[str, float]) -> Dict[str, float]:
        """Softmax 归一化"""
        max_val = max(log_probs.values()) if log_probs else 0
        exp_vals = {k: math.exp(v - max_val) for k, v in log_probs.items()}
        total = sum(exp_vals.values())

        if total > 0:
            return {k: v / total for k, v in exp_vals.items()}
        return {k: 1.0 / len(log_probs) for k in log_probs}

    def _entropy(self, probs: Dict[str, float]) -> float:
        """计算熵"""
        return -sum(p * math.log2(p + 1e-10) for p in probs.values() if p > 0)


class EntityExtractorGene(Gene):
    """实体提取基因 - 使用概率序列标注

    基因编号: NLU_00003
    输入: TEXT
    输出: List[Entity]

    使用 Viterbi 算法解码最优标签序列。
    """

    def __init__(self):
        # 实体类型
        self.entity_types = ["person", "location", "time", "number", "file", "emotion"]

        # 发射概率 P(token | tag)
        self.emission_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.emission_totals: Dict[str, int] = defaultdict(int)

        # 转移概率 P(tag_i | tag_{i-1})
        self.transition_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.transition_totals: Dict[str, int] = defaultdict(int)

        # 已学习
        self._learned = False

    def get_gene_id(self) -> str:
        return "NLU_00003"

    def get_name(self) -> str:
        return "ViterbiEntityExtractor"

    def get_input_type(self) -> DataType:
        return DataType.TEXT

    def get_output_type(self) -> DataType:
        return DataType.TEXT  # List[Entity]

    def exec(self, context: GeneContext) -> GeneResult:
        mode = context.mode

        if mode == "forward":
            return self._extract(context)
        elif mode == "learn":
            return self._learn(context)
        else:
            return GeneResult(success=False, error=f"Unknown mode: {mode}")

    def _extract(self, context: GeneContext) -> GeneResult:
        """提取实体"""
        tokens = context.data.get("tokens", [])

        if not tokens:
            return GeneResult(value=[], value_type=DataType.TEXT)

        # 构建 BIO 标签集
        tags = ["O"]
        for et in self.entity_types:
            tags.extend([f"B-{et}", f"I-{et}"])

        if not self._learned:
            # 使用启发式规则
            entities = self._heuristic_extract(tokens)
        else:
            # Viterbi 解码
            entities = self._viterbi_extract(tokens, tags)

        return GeneResult(value=entities, value_type=DataType.TEXT)

    def _heuristic_extract(self, tokens: List[str]) -> List[Dict]:
        """启发式提取"""
        entities = []

        for i, token in enumerate(tokens):
            # 数字
            if token.isdigit():
                entities.append({
                    "type": "number",
                    "value": token,
                    "start": i,
                    "end": i + 1,
                    "confidence": 0.9,
                })
            # 文件名
            elif any(token.endswith(ext) for ext in [".csv", ".json", ".xlsx", ".txt"]):
                entities.append({
                    "type": "file",
                    "value": token,
                    "start": i,
                    "end": i + 1,
                    "confidence": 0.9,
                })

        return entities

    def _viterbi_extract(self, tokens: List[str], tags: List[str]) -> List[Dict]:
        """Viterbi 解码"""
        n = len(tokens)

        # dp[i][tag] = 最佳对数概率
        dp = [defaultdict(lambda: float('-inf')) for _ in range(n)]
        backpointers = [{} for _ in range(n)]

        # 初始化
        for tag in tags:
            emit_p = self._get_emission(tokens[0], tag)
            dp[0][tag] = math.log(emit_p + 1e-10)

        # 递推
        for i in range(1, n):
            for tag in tags:
                best_score = float('-inf')
                best_prev = None

                emit_p = self._get_emission(tokens[i], tag)

                for prev_tag in tags:
                    trans_p = self._get_transition(prev_tag, tag)
                    score = dp[i-1][prev_tag] + math.log(trans_p + 1e-10) + math.log(emit_p + 1e-10)

                    if score > best_score:
                        best_score = score
                        best_prev = prev_tag

                dp[i][tag] = best_score
                backpointers[i][tag] = best_prev

        # 回溯
        best_tag = max(dp[n-1], key=dp[n-1].get)
        tag_sequence = [best_tag]
        for i in range(n - 1, 0, -1):
            tag_sequence.append(backpointers[i][tag_sequence[-1]])
        tag_sequence.reverse()

        # 转换为实体
        return self._tags_to_entities(tokens, tag_sequence)

    def _get_emission(self, token: str, tag: str) -> float:
        """获取发射概率"""
        count = self.emission_counts[tag].get(token, 0)
        total = self.emission_totals[tag]
        vocab_size = 1000  # 假设词汇表大小

        if total > 0:
            return (count + 1) / (total + vocab_size)
        return 1.0 / vocab_size

    def _get_transition(self, prev_tag: str, tag: str) -> float:
        """获取转移概率"""
        count = self.transition_counts[prev_tag].get(tag, 0)
        total = self.transition_totals[prev_tag]
        n_tags = len(self.entity_types) * 2 + 1  # BIO for each type + O

        if total > 0:
            return (count + 1) / (total + n_tags)
        return 1.0 / n_tags

    def _tags_to_entities(self, tokens: List[str], tags: List[str]) -> List[Dict]:
        """标签序列转实体"""
        entities = []
        current_entity = None
        current_start = 0

        for i, (token, tag) in enumerate(zip(tokens, tags)):
            if tag.startswith("B-"):
                if current_entity:
                    entities.append({
                        "type": current_entity,
                        "value": ' '.join(tokens[current_start:i]),
                        "start": current_start,
                        "end": i,
                        "confidence": 0.8,
                    })
                current_entity = tag[2:]
                current_start = i
            elif tag.startswith("I-"):
                if current_entity != tag[2:]:
                    if current_entity:
                        entities.append({
                            "type": current_entity,
                            "value": ' '.join(tokens[current_start:i]),
                            "start": current_start,
                            "end": i,
                            "confidence": 0.8,
                        })
                    current_entity = tag[2:]
                    current_start = i
            else:
                if current_entity:
                    entities.append({
                        "type": current_entity,
                        "value": ' '.join(tokens[current_start:i]),
                        "start": current_start,
                        "end": i,
                        "confidence": 0.8,
                    })
                    current_entity = None

        if current_entity:
            entities.append({
                "type": current_entity,
                "value": ' '.join(tokens[current_start:]),
                "start": current_start,
                "end": len(tokens),
                "confidence": 0.8,
            })

        return entities

    def _learn(self, context: GeneContext) -> GeneResult:
        """学习"""
        data = context.data.get("data", [])  # [(tokens, entities), ...]

        for tokens, entities in data:
            # 转换实体为 BIO 标签
            tags = self._entities_to_tags(len(tokens), entities)

            # 统计发射和转移
            prev_tag = "O"
            for token, tag in zip(tokens, tags):
                self.emission_counts[tag][token] += 1
                self.emission_totals[tag] += 1

                self.transition_counts[prev_tag][tag] += 1
                self.transition_totals[prev_tag] += 1

                prev_tag = tag

        self._learned = True

        return GeneResult(
            value={"learned_samples": len(data)},
            metrics={"entity_types": len(self.entity_types)}
        )

    def _entities_to_tags(self, n_tokens: int, entities: List[Dict]) -> List[str]:
        """实体转标签"""
        tags = ["O"] * n_tokens

        for entity in entities:
            start = entity.get("start", 0)
            end = entity.get("end", 0)
            entity_type = entity.get("type", "unknown")

            if start < n_tokens:
                tags[start] = f"B-{entity_type}"
            for i in range(start + 1, min(end, n_tokens)):
                tags[i] = f"I-{entity_type}"

        return tags


# ==================== 经验学习系统 ====================

class ExperienceLearner:
    """经验学习系统

    记录每次预测和反馈，持续优化模型。
    参考 python_gu_v1.0.5 的学习函数设计。
    """

    def __init__(self):
        # 经验记录
        self.experiences: List[Dict] = []

        # 统计
        self.total_predictions = 0
        self.correct_predictions = 0

        # 学习策略
        self.strategy = "frequency"  # frequency/gradient/pattern

        # 学习率
        self.learning_rate = 0.1

    def record_prediction(
        self,
        text: str,
        tokens: List[str],
        predicted_intent: str,
        confidence: float,
        entities: List[Dict],
    ):
        """记录预测"""
        self.experiences.append({
            "type": "prediction",
            "text": text,
            "tokens": tokens,
            "predicted_intent": predicted_intent,
            "confidence": confidence,
            "entities": entities,
            "timestamp": len(self.experiences),
        })
        self.total_predictions += 1

    def record_feedback(
        self,
        text: str,
        correct_intent: Optional[str] = None,
        correct_entities: Optional[List[Dict]] = None,
        is_correct: bool = True,
    ):
        """记录反馈"""
        # 找到最近的预测
        recent_predictions = [e for e in reversed(self.experiences) if e["type"] == "prediction"]

        if recent_predictions:
            prediction = recent_predictions[0]

            # 记录反馈
            self.experiences.append({
                "type": "feedback",
                "text": text,
                "predicted_intent": prediction["predicted_intent"],
                "correct_intent": correct_intent,
                "is_correct": is_correct,
                "timestamp": len(self.experiences),
            })

            if is_correct:
                self.correct_predictions += 1

    def get_accuracy(self) -> float:
        """获取准确率"""
        if self.total_predictions == 0:
            return 0.0
        return self.correct_predictions / self.total_predictions

    def get_learning_data(self) -> Tuple[List, List]:
        """获取用于训练的数据"""
        intent_data = []
        entity_data = []

        # 从反馈中提取正确样本
        for exp in self.experiences:
            if exp["type"] == "feedback" and exp.get("correct_intent"):
                # 找到对应的预测
                for pred in reversed(self.experiences[:exp["timestamp"]]):
                    if (pred["type"] == "prediction" and
                        pred["text"] == exp["text"]):
                        intent_data.append((pred["tokens"], exp["correct_intent"]))
                        if exp.get("correct_entities"):
                            entity_data.append((pred["tokens"], exp["correct_entities"]))
                        break

        return intent_data, entity_data

    def should_retrain(self) -> bool:
        """判断是否需要重新训练"""
        # 每 100 条反馈重新训练一次
        feedback_count = sum(1 for e in self.experiences if e["type"] == "feedback")
        return feedback_count > 0 and feedback_count % 100 == 0


# ==================== NLU 基因系统 ====================

class GeneNLUSystem:
    """基因化 NLU 系统

    整合所有基因，提供统一接口。
    """

    def __init__(self):
        # 基因注册表
        self.genes: Dict[str, Gene] = {}

        # 核心基因
        self.tokenizer = TokenizerGene()
        self.intent_classifier = IntentClassifierGene()
        self.entity_extractor = EntityExtractorGene()

        # 经验学习器
        self.experience_learner = ExperienceLearner()

        # 注册基因
        self._register_core_genes()

    def _register_core_genes(self):
        """注册核心基因"""
        self.genes[self.tokenizer.get_gene_id()] = self.tokenizer
        self.genes[self.intent_classifier.get_gene_id()] = self.intent_classifier
        self.genes[self.entity_extractor.get_gene_id()] = self.entity_extractor

    def tokenize(self, text: str) -> List[str]:
        """分词"""
        context = GeneContext(mode="forward", data={"text": text})
        result = self.tokenizer.exec(context)
        return result.value if result.success else []

    def predict_intent(self, tokens: List[str]) -> Tuple[str, float, Dict[str, float]]:
        """预测意图"""
        context = GeneContext(mode="forward", data={"tokens": tokens})
        result = self.intent_classifier.exec(context)
        return result.value if result.success else ("unknown", 0.0, {})

    def extract_entities(self, tokens: List[str]) -> List[Dict]:
        """提取实体"""
        context = GeneContext(mode="forward", data={"tokens": tokens})
        result = self.entity_extractor.exec(context)
        return result.value if result.success else []

    def understand(self, text: str) -> Dict:
        """完整理解"""
        # 分词
        tokens = self.tokenize(text)

        # 意图识别
        intent, confidence, probabilities = self.predict_intent(tokens)

        # 实体提取
        entities = self.extract_entities(tokens)

        # 记录预测
        self.experience_learner.record_prediction(
            text, tokens, intent, confidence, entities
        )

        return {
            "text": text,
            "tokens": tokens,
            "intent": intent,
            "confidence": confidence,
            "probabilities": probabilities,
            "entities": entities,
        }

    def learn(self, data: List[Tuple[str, str, Optional[List[Dict]]]]):
        """批量学习

        Args:
            data: [(text, intent, entities), ...]
        """
        # 学习分词
        texts = [d[0] for d in data]
        self.tokenizer.exec(GeneContext(mode="learn", data={"texts": texts}))

        # 学习意图
        intent_data = []
        for text, intent, _ in data:
            tokens = self.tokenize(text)
            intent_data.append((tokens, intent))

        self.intent_classifier.exec(GeneContext(mode="learn", data={"data": intent_data}))

        # 学习实体
        entity_data = []
        for text, _, entities in data:
            if entities:
                tokens = self.tokenize(text)
                entity_data.append((tokens, entities))

        if entity_data:
            self.entity_extractor.exec(GeneContext(mode="learn", data={"data": entity_data}))

    def feedback(self, text: str, correct_intent: str, correct_entities: List[Dict] = None):
        """反馈学习"""
        # 判断预测是否正确
        recent = [e for e in self.experience_learner.experiences if e["type"] == "prediction"]
        is_correct = False

        if recent:
            last_pred = recent[-1]
            is_correct = (last_pred["predicted_intent"] == correct_intent)

        # 记录反馈
        self.experience_learner.record_feedback(text, correct_intent, correct_entities, is_correct)

        # 在线更新意图分类器
        tokens = self.tokenize(text)
        self.intent_classifier.exec(GeneContext(
            mode="update",
            data={"tokens": tokens, "intent": correct_intent, "correct": is_correct}
        ))

        # 检查是否需要重新训练
        if self.experience_learner.should_retrain():
            intent_data, entity_data = self.experience_learner.get_learning_data()
            if intent_data:
                self.intent_classifier.exec(GeneContext(mode="learn", data={"data": intent_data}))
            if entity_data:
                self.entity_extractor.exec(GeneContext(mode="learn", data={"data": entity_data}))

    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            "total_predictions": self.experience_learner.total_predictions,
            "correct_predictions": self.experience_learner.correct_predictions,
            "accuracy": self.experience_learner.get_accuracy(),
            "experience_count": len(self.experience_learner.experiences),
            "intent_count": len(self.intent_classifier.intent_counts),
            "vocabulary_size": len(self.intent_classifier._get_vocabulary()),
        }
