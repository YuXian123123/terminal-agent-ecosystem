"""贝叶斯学习器

实现贝叶斯在线学习和 EM 算法优化。

核心概念：
- 先验分布 (Prior)
- 似然函数 (Likelihood)
- 后验分布 (Posterior)
- 狄利克雷-多项式共轭
"""

import math
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
from dataclasses import dataclass, field
import json


@dataclass
class LearningExample:
    """学习样本"""
    text: str
    intent: Optional[str] = None
    entities: List[Tuple[int, int, str]] = field(default_factory=list)
    success: bool = True
    weight: float = 1.0


class BayesianLearner:
    """贝叶斯在线学习器

    使用贝叶斯推断更新模型参数：

    P(θ|D) ∝ P(D|θ) × P(θ)

    后验 ∝ 似然 × 先验

    对于多项式分布，使用狄利克雷共轭先验。
    """

    def __init__(
        self,
        alpha: float = 1.0,  # 狄利克雷先验参数
        learning_rate: float = 0.1,
    ):
        """
        Args:
            alpha: 狄利克雷先验参数（拉普拉斯平滑强度）
            learning_rate: 学习率
        """
        self.alpha = alpha
        self.learning_rate = learning_rate

        # 意图相关
        # intent_alpha[intent] = 狄利克雷参数 α_intent
        self.intent_alpha: Dict[str, float] = defaultdict(lambda: alpha)
        self.intent_counts: Dict[str, int] = defaultdict(int)
        self.total_samples = 0

        # 词-意图相关
        # word_intent_alpha[intent][word] = α_{intent,word}
        self.word_intent_alpha: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(lambda: alpha))
        self.word_intent_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

        # 实体相关
        # entity_alpha[entity_type][word] = α_{entity,word}
        self.entity_alpha: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(lambda: alpha))
        self.entity_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

        # 平滑参数（可学习）
        self.lambda_weights = [0.6, 0.3, 0.1]  # unigram, bigram, trigram

        # 学习历史
        self.learning_history: List[LearningExample] = []

    def tokenize(self, text: str) -> List[str]:
        """分词"""
        tokens = []
        current_word = []

        for char in text:
            if '一' <= char <= '鿿':
                if current_word:
                    tokens.append(''.join(current_word).lower())
                    current_word = []
                tokens.append(char)
            elif char.isalnum():
                current_word.append(char)
            else:
                if current_word:
                    tokens.append(''.join(current_word).lower())
                    current_word = []

        if current_word:
            tokens.append(''.join(current_word).lower())

        return [t for t in tokens if t]

    def update(self, example: LearningExample) -> 'BayesianLearner':
        """贝叶斯更新

        更新后验分布参数：

        α'_intent = α_intent + count(intent)
        α'_{intent,word} = α_{intent,word} + count(word, intent)

        Args:
            example: 学习样本

        Returns:
            self
        """
        self.learning_history.append(example)
        self.total_samples += 1

        tokens = self.tokenize(example.text)
        weight = example.weight * (1.0 if example.success else -0.5)

        # 更新意图相关参数
        if example.intent:
            self.intent_counts[example.intent] += 1
            self.intent_alpha[example.intent] += weight

            # 更新词-意图参数
            for token in tokens:
                self.word_intent_counts[example.intent][token] += 1
                self.word_intent_alpha[example.intent][token] += weight

        # 更新实体相关参数
        for start, end, entity_type in example.entities:
            entity_text = example.text[start:end]
            self.entity_counts[entity_type][entity_text] += 1
            self.entity_alpha[entity_type][entity_text] += weight

        return self

    def update_batch(self, examples: List[LearningExample]) -> 'BayesianLearner':
        """批量更新"""
        for example in examples:
            self.update(example)
        return self

    def get_intent_probability(self, intent: str) -> float:
        """从后验分布获取意图概率

        P(intent|D) = α_intent / ∑ α_i

        狄利克雷后验的期望
        """
        total_alpha = sum(self.intent_alpha.values())
        return self.intent_alpha[intent] / total_alpha if total_alpha > 0 else 0.0

    def get_word_intent_probability(self, word: str, intent: str) -> float:
        """获取词-意图条件概率

        P(word|intent, D) = α_{intent,word} / ∑_w α_{intent,w}
        """
        total_alpha = sum(self.word_intent_alpha[intent].values())
        return self.word_intent_alpha[intent][word] / total_alpha if total_alpha > 0 else 0.0

    def predict_intent_distribution(self, text: str) -> Dict[str, float]:
        """预测意图概率分布

        使用贝叶斯模型平均
        """
        tokens = self.tokenize(text)

        scores = {}
        for intent in self.intent_alpha:
            # 先验概率
            log_prob = math.log(self.get_intent_probability(intent) + 1e-10)

            # 词的条件概率
            for token in tokens:
                p = self.get_word_intent_probability(token, intent)
                log_prob += math.log(p + 1e-10)

            scores[intent] = log_prob

        # Softmax 归一化
        max_score = max(scores.values()) if scores else 0
        exp_scores = {k: math.exp(v - max_score) for k, v in scores.items()}
        total = sum(exp_scores.values())

        return {k: v / total for k, v in exp_scores.items()} if total > 0 else {}

    def optimize_lambdas_em(
        self,
        held_out_data: List[LearningExample],
        ngram_counts: Dict[int, Dict[Tuple[str, ...], int]],
        iterations: int = 10
    ) -> List[float]:
        """EM 算法优化插值平滑参数

        E-step: 计算期望计数
        M-step: 更新 λ 参数

        Args:
            held_out_data: 留存数据
            ngram_counts: N-gram 计数
            iterations: 迭代次数

        Returns:
            优化后的 λ 参数
        """
        for _ in range(iterations):
            # E-step
            expectations = defaultdict(float)

            for example in held_out_data:
                tokens = self.tokenize(example.text)

                for i, token in enumerate(tokens):
                    for n, weight in enumerate(self.lambda_weights):
                        if n == 0:
                            # unigram
                            count = ngram_counts.get(1, {}).get((token,), 0)
                        elif n == 1 and i >= 1:
                            # bigram
                            bigram = (tokens[i-1], token)
                            count = ngram_counts.get(2, {}).get(bigram, 0)
                        elif n == 2 and i >= 2:
                            # trigram
                            trigram = (tokens[i-2], tokens[i-1], token)
                            count = ngram_counts.get(3, {}).get(trigram, 0)
                        else:
                            count = 0

                        expectations[n] += weight * count

            # M-step
            total = sum(expectations.values())
            if total > 0:
                for n in expectations:
                    self.lambda_weights[n] = expectations[n] / total

        return self.lambda_weights

    def compute_confidence_interval(
        self,
        intent: str,
        confidence_level: float = 0.95
    ) -> Tuple[float, float]:
        """计算置信区间

        使用贝叶斯后验分布的标准差估计不确定性
        """
        import math

        alpha = self.intent_alpha[intent]
        alpha_0 = sum(self.intent_alpha.values())

        # 后验均值
        mean = alpha / alpha_0

        # 后验方差（Beta 分布近似）
        variance = (alpha * (alpha_0 - alpha)) / (alpha_0 ** 2 * (alpha_0 + 1))
        std = math.sqrt(variance)

        # 近似置信区间
        z = 1.96 if confidence_level == 0.95 else 2.576  # 95% or 99%
        lower = max(0, mean - z * std)
        upper = min(1, mean + z * std)

        return (lower, upper)

    def get_most_informative_words(
        self,
        intent: str,
        top_k: int = 10
    ) -> List[Tuple[str, float]]:
        """获取最具区分度的词

        基于 KL 散度选择对意图最有区分度的词
        """
        word_scores = {}

        for word in self.word_intent_alpha[intent]:
            # P(word|intent)
            p_word_given_intent = self.get_word_intent_probability(word, intent)

            # P(word) = ∑ P(word|intent') P(intent')
            p_word = 0.0
            for other_intent in self.intent_alpha:
                p_word_given_other = self.get_word_intent_probability(word, other_intent)
                p_intent = self.get_intent_probability(other_intent)
                p_word += p_word_given_other * p_intent

            # KL 散度贡献
            if p_word > 0 and p_word_given_intent > 0:
                kl = p_word_given_intent * math.log2(p_word_given_intent / p_word)
                word_scores[word] = kl

        # 排序返回
        sorted_words = sorted(word_scores.items(), key=lambda x: -x[1])
        return sorted_words[:top_k]

    def forget(self, decay_rate: float = 0.9) -> None:
        """遗忘机制

        衰减旧的参数，模拟遗忘
        """
        for intent in self.intent_alpha:
            self.intent_alpha[intent] *= decay_rate
            self.intent_alpha[intent] = max(self.intent_alpha[intent], self.alpha)

        for intent in self.word_intent_alpha:
            for word in self.word_intent_alpha[intent]:
                self.word_intent_alpha[intent][word] *= decay_rate
                self.word_intent_alpha[intent][word] = max(
                    self.word_intent_alpha[intent][word],
                    self.alpha
                )

    def get_stats(self) -> Dict[str, Any]:
        """获取学习统计信息"""
        return {
            "total_samples": self.total_samples,
            "num_intents": len(self.intent_alpha),
            "num_words": sum(
                len(words) for words in self.word_intent_alpha.values()
            ),
            "lambda_weights": self.lambda_weights,
            "top_intents": sorted(
                self.intent_alpha.items(),
                key=lambda x: -x[1]
            )[:5],
        }

    def save(self, filepath: str) -> None:
        """保存学习状态"""
        data = {
            "alpha": self.alpha,
            "learning_rate": self.learning_rate,
            "intent_alpha": dict(self.intent_alpha),
            "intent_counts": dict(self.intent_counts),
            "total_samples": self.total_samples,
            "word_intent_alpha": {
                intent: dict(words)
                for intent, words in self.word_intent_alpha.items()
            },
            "entity_alpha": {
                entity_type: dict(words)
                for entity_type, words in self.entity_alpha.items()
            },
            "lambda_weights": self.lambda_weights,
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath: str) -> 'BayesianLearner':
        """加载学习状态"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        learner = cls(
            alpha=data.get("alpha", 1.0),
            learning_rate=data.get("learning_rate", 0.1),
        )

        learner.intent_alpha = defaultdict(lambda: learner.alpha, data.get("intent_alpha", {}))
        learner.intent_counts = defaultdict(int, data.get("intent_counts", {}))
        learner.total_samples = data.get("total_samples", 0)
        learner.lambda_weights = data.get("lambda_weights", [0.6, 0.3, 0.1])

        for intent, words in data.get("word_intent_alpha", {}).items():
            learner.word_intent_alpha[intent] = defaultdict(lambda: learner.alpha, words)

        for entity_type, words in data.get("entity_alpha", {}).items():
            learner.entity_alpha[entity_type] = defaultdict(lambda: learner.alpha, words)

        return learner


class AdaptiveLearningRate:
    """自适应学习率

    根据学习进度动态调整学习率
    """

    def __init__(
        self,
        initial_rate: float = 0.1,
        decay_rate: float = 0.95,
        min_rate: float = 0.001,
    ):
        self.initial_rate = initial_rate
        self.decay_rate = decay_rate
        self.min_rate = min_rate
        self.current_rate = initial_rate
        self.step_count = 0

    def step(self) -> float:
        """获取当前学习率并更新"""
        rate = self.current_rate
        self.step_count += 1
        self.current_rate = max(
            self.min_rate,
            self.current_rate * self.decay_rate
        )
        return rate

    def reset(self) -> None:
        """重置学习率"""
        self.current_rate = self.initial_rate
        self.step_count = 0


class ConfidenceCalibrator:
    """置信度校准器

    校准模型预测的置信度，使其与实际准确率一致
    """

    def __init__(self):
        # 存储预测置信度和实际正确性
        self.predictions: List[Tuple[float, bool]] = []

    def add_prediction(self, confidence: float, correct: bool) -> None:
        """添加预测结果"""
        self.predictions.append((confidence, correct))

    def calibrate(self, confidence: float) -> float:
        """校准置信度

        使用 Platt Scaling 或 Temperature Scaling
        """
        if len(self.predictions) < 10:
            return confidence

        # 简单的温度缩放
        # 找到最佳温度参数
        best_temp = 1.0
        best_error = float('inf')

        for temp in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
            error = self._compute_calibration_error(temp)
            if error < best_error:
                best_error = error
                best_temp = temp

        # 应用温度缩放
        calibrated = confidence ** (1 / best_temp)
        return min(1.0, max(0.0, calibrated))

    def _compute_calibration_error(self, temp: float) -> float:
        """计算校准误差（ECE）"""
        # 将预测分箱
        n_bins = 10
        bin_boundaries = [i / n_bins for i in range(n_bins + 1)]

        ece = 0.0
        for i in range(n_bins):
            lower, upper = bin_boundaries[i], bin_boundaries[i + 1]

            # 找到在这个区间的预测
            in_bin = [
                (conf ** (1 / temp), correct)
                for conf, correct in self.predictions
                if lower <= conf ** (1 / temp) < upper
            ]

            if in_bin:
                avg_conf = sum(c for c, _ in in_bin) / len(in_bin)
                accuracy = sum(1 for _, correct in in_bin if correct) / len(in_bin)
                ece += abs(avg_conf - accuracy) * len(in_bin) / len(self.predictions)

        return ece

    def get_reliability_diagram(self) -> Dict[str, List[float]]:
        """获取可靠性图数据"""
        n_bins = 10
        bins = {f"[{i/n_bins:.1f}, {(i+1)/n_bins:.1f})": {"confidence": [], "accuracy": []}
                for i in range(n_bins)}

        for conf, correct in self.predictions:
            bin_idx = min(int(conf * n_bins), n_bins - 1)
            bin_key = f"[{bin_idx/n_bins:.1f}, {(bin_idx+1)/n_bins:.1f})"
            bins[bin_key]["confidence"].append(conf)
            bins[bin_key]["accuracy"].append(1.0 if correct else 0.0)

        result = {"bins": [], "confidence": [], "accuracy": []}
        for bin_key, data in bins.items():
            if data["confidence"]:
                result["bins"].append(bin_key)
                result["confidence"].append(sum(data["confidence"]) / len(data["confidence"]))
                result["accuracy"].append(sum(data["accuracy"]) / len(data["accuracy"]))

        return result
