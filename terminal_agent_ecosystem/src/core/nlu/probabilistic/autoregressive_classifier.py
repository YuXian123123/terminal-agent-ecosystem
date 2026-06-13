"""自回归意图分类器

基于贝叶斯自回归模型的意图识别。

核心公式：
P(intent | text) ∝ P(intent) × ∏ P(wᵢ | intent, context)

使用 N-gram 和插值平滑处理数据稀疏。
"""

import math
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict
from dataclasses import dataclass

from .core import (
    ProbabilityDistribution,
    entropy,
    softmax,
    log_sum_exp,
    NGramCounter,
)
from .smoothing import InterpolationSmoother, LaplaceSmoother


@dataclass
class IntentPrediction:
    """意图预测结果"""

    intent: str
    confidence: float
    probabilities: Dict[str, float]
    entropy: float
    log_prob: float


class AutoregressiveIntentClassifier:
    """自回归意图分类器

    使用贝叶斯定理和自回归分解：

    P(intent | w₁...wₙ) ∝ P(intent) × ∏ᵢ P(wᵢ | intent, w₁...wᵢ₋₁)

    支持多种平滑方法和在线学习。
    """

    def __init__(
        self,
        max_ngram: int = 3,
        smoothing: str = "interpolation",
        alpha: float = 1.0,
    ):
        """
        Args:
            max_ngram: 最大 n-gram 阶数
            smoothing: 平滑方法 ("laplace", "interpolation", "kneser_ney")
            alpha: Laplace 平滑参数
        """
        self.max_ngram = max_ngram
        self.smoothing_method = smoothing
        self.alpha = alpha

        # 意图先验概率 P(intent)
        self.intent_priors: Dict[str, float] = {}
        self.intent_counts: Dict[str, int] = defaultdict(int)
        self.total_intents = 0

        # 词-意图条件概率 P(w|intent)
        # word_intent_counts[intent][word] = count
        self.word_intent_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.intent_vocab_sizes: Dict[str, int] = defaultdict(int)
        self.intent_token_totals: Dict[str, int] = defaultdict(int)

        # N-gram 条件概率
        self.ngram_counters: Dict[str, NGramCounter] = {}

        # 平滑器
        self.laplace_smoother = LaplaceSmoother(alpha)
        self.interpolation_smoother = InterpolationSmoother([0.1, 0.3, 0.6])

        # 插值权重（可学习）
        self.lambda_weights = [0.6, 0.3, 0.1]  # unigram, bigram, trigram

        # 词汇表
        self.vocabulary: Set[str] = set()

        # 是否已训练
        self._is_trained = False

    def tokenize(self, text: str) -> List[str]:
        """分词

        简单的中英文分词：
        - 中文按字符
        - 英文按空格
        """
        tokens = []

        # 处理中英文混合
        current_word = []
        for char in text:
            if '一' <= char <= '鿿':
                # 中文字符
                if current_word:
                    tokens.append(''.join(current_word).lower())
                    current_word = []
                tokens.append(char)
            elif char.isalnum():
                # 英文字母或数字
                current_word.append(char)
            else:
                # 其他字符（标点等）
                if current_word:
                    tokens.append(''.join(current_word).lower())
                    current_word = []

        if current_word:
            tokens.append(''.join(current_word).lower())

        return [t for t in tokens if t]

    def train(self, data: List[Tuple[str, str]]) -> 'AutoregressiveIntentClassifier':
        """训练分类器

        Args:
            data: [(text, intent), ...] 训练数据

        Returns:
            self
        """
        # 统计意图先验
        for text, intent in data:
            self.intent_counts[intent] += 1
            self.total_intents += 1

            tokens = self.tokenize(text)
            self.vocabulary.update(tokens)

            # 统计词-意图条件概率
            for token in tokens:
                self.word_intent_counts[intent][token] += 1
                self.intent_token_totals[intent] += 1

            # 统计 n-gram
            if intent not in self.ngram_counters:
                self.ngram_counters[intent] = NGramCounter(self.max_ngram)
            self.ngram_counters[intent].count(tokens)

        # 计算意图先验概率
        self.intent_priors = {
            intent: count / self.total_intents
            for intent, count in self.intent_counts.items()
        }

        # 计算词汇表大小
        for intent in self.intent_counts:
            self.intent_vocab_sizes[intent] = len(self.word_intent_counts[intent])

        # 训练插值平滑器
        all_ngram_counts = {}
        all_context_counts = {}
        for intent, counter in self.ngram_counters.items():
            all_ngram_counts[intent] = counter.counts
            all_context_counts[intent] = counter.context_counts

        self._is_trained = True
        return self

    def _unigram_prob(self, word: str, intent: str) -> float:
        """计算 unigram 概率 P(w|intent)"""
        count = self.word_intent_counts[intent].get(word, 0)
        total = self.intent_token_totals[intent]
        vocab_size = len(self.vocabulary)

        return self.laplace_smoother.smooth(count, total, vocab_size)

    def _bigram_prob(self, tokens: List[str], i: int, intent: str) -> float:
        """计算 bigram 概率 P(wᵢ|wᵢ₋₁, intent)"""
        if i == 0 or intent not in self.ngram_counters:
            return self._unigram_prob(tokens[i], intent)

        counter = self.ngram_counters[intent]
        bigram = (tokens[i-1], tokens[i])

        return counter.get_prob(bigram, self.alpha)

    def _trigram_prob(self, tokens: List[str], i: int, intent: str) -> float:
        """计算 trigram 概率 P(wᵢ|wᵢ₋₂, wᵢ₋₁, intent)"""
        if i < 2 or intent not in self.ngram_counters:
            return self._bigram_prob(tokens, i, intent)

        counter = self.ngram_counters[intent]
        trigram = (tokens[i-2], tokens[i-1], tokens[i])

        return counter.get_prob(trigram, self.alpha)

    def _interpolated_prob(self, tokens: List[str], i: int, intent: str) -> float:
        """插值平滑概率"""
        p1 = self._unigram_prob(tokens[i], intent)
        p2 = self._bigram_prob(tokens, i, intent)
        p3 = self._trigram_prob(tokens, i, intent)

        # 插值
        return (
            self.lambda_weights[0] * p1 +
            self.lambda_weights[1] * p2 +
            self.lambda_weights[2] * p3
        )

    def predict(self, text: str) -> IntentPrediction:
        """预测意图

        Args:
            text: 输入文本

        Returns:
            IntentPrediction: 预测结果
        """
        if not self._is_trained:
            # 未训练，返回均匀分布
            intents = list(self.intent_priors.keys()) or ["unknown"]
            uniform_prob = 1.0 / len(intents)
            return IntentPrediction(
                intent=intents[0],
                confidence=uniform_prob,
                probabilities={i: uniform_prob for i in intents},
                entropy=math.log2(len(intents)),
                log_prob=math.log(uniform_prob),
            )

        tokens = self.tokenize(text)

        # 计算每个意图的对数概率
        log_probs: Dict[str, float] = {}

        for intent in self.intent_priors:
            # 先验概率
            log_prob = math.log(self.intent_priors[intent] + 1e-10)

            # 自回归：每个词的条件概率
            for i, token in enumerate(tokens):
                if self.smoothing_method == "interpolation":
                    p = self._interpolated_prob(tokens, i, intent)
                else:
                    p = self._unigram_prob(token, intent)

                log_prob += math.log(p + 1e-10)

            log_probs[intent] = log_prob

        # 归一化为概率分布
        probabilities = softmax(log_probs)

        # 选择最佳意图
        best_intent = max(probabilities, key=probabilities.get)
        confidence = probabilities[best_intent]

        # 计算熵
        h = entropy(probabilities)

        return IntentPrediction(
            intent=best_intent,
            confidence=confidence,
            probabilities=probabilities,
            entropy=h,
            log_prob=log_probs[best_intent],
        )

    def predict_top_k(self, text: str, k: int = 3) -> List[Tuple[str, float]]:
        """预测 top-k 意图"""
        prediction = self.predict(text)
        sorted_probs = sorted(
            prediction.probabilities.items(),
            key=lambda x: -x[1]
        )
        return sorted_probs[:k]

    def update_online(self, text: str, intent: str, weight: float = 1.0) -> None:
        """在线学习更新

        贝叶斯更新后验概率

        Args:
            text: 新样本
            intent: 正确意图
            weight: 样本权重
        """
        tokens = self.tokenize(text)

        # 更新意图计数
        self.intent_counts[intent] += weight
        self.total_intents += weight

        # 更新词-意图计数
        for token in tokens:
            self.word_intent_counts[intent][token] += weight
            self.intent_token_totals[intent] += weight
            self.vocabulary.add(token)

        # 更新 n-gram 计数
        if intent not in self.ngram_counters:
            self.ngram_counters[intent] = NGramCounter(self.max_ngram)
        self.ngram_counters[intent].count(tokens)

        # 重新计算先验
        self.intent_priors[intent] = self.intent_counts[intent] / self.total_intents

    def get_feature_importance(self, text: str, intent: str) -> Dict[str, float]:
        """获取特征重要性

        分析哪些词对意图预测贡献最大
        """
        tokens = self.tokenize(text)
        importance = {}

        for token in tokens:
            # P(w|intent) vs P(w) 的比值
            p_w_given_intent = self._unigram_prob(token, intent)

            # P(w) = ∑_intent P(w|intent) × P(intent)
            p_w = sum(
                self._unigram_prob(token, i) * self.intent_priors.get(i, 0)
                for i in self.intent_priors
            )

            # 重要性 = log(P(w|intent) / P(w))
            if p_w > 0 and p_w_given_intent > 0:
                importance[token] = math.log(p_w_given_intent / p_w)
            else:
                importance[token] = 0.0

        return importance

    def get_intents(self) -> List[str]:
        """获取所有已知意图"""
        return list(self.intent_priors.keys())

    def get_vocabulary_size(self) -> int:
        """获取词汇表大小"""
        return len(self.vocabulary)

    def save(self, filepath: str) -> None:
        """保存模型"""
        import json

        data = {
            "intent_priors": self.intent_priors,
            "intent_counts": dict(self.intent_counts),
            "total_intents": self.total_intents,
            "word_intent_counts": {
                intent: dict(counts)
                for intent, counts in self.word_intent_counts.items()
            },
            "intent_token_totals": dict(self.intent_token_totals),
            "vocabulary": list(self.vocabulary),
            "lambda_weights": self.lambda_weights,
            "max_ngram": self.max_ngram,
            "alpha": self.alpha,
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath: str) -> 'AutoregressiveIntentClassifier':
        """加载模型"""
        import json

        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        classifier = cls(
            max_ngram=data.get("max_ngram", 3),
            alpha=data.get("alpha", 1.0),
        )

        classifier.intent_priors = data["intent_priors"]
        classifier.intent_counts = defaultdict(int, data["intent_counts"])
        classifier.total_intents = data["total_intents"]
        classifier.vocabulary = set(data["vocabulary"])
        classifier.lambda_weights = data.get("lambda_weights", [0.6, 0.3, 0.1])

        for intent, counts in data["word_intent_counts"].items():
            classifier.word_intent_counts[intent] = defaultdict(int, counts)

        classifier.intent_token_totals = defaultdict(int, data["intent_token_totals"])
        classifier._is_trained = True

        return classifier
