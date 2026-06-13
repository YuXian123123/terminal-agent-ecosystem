"""平滑算法模块

实现多种概率平滑方法，解决数据稀疏问题。
"""

import math
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from abc import ABC, abstractmethod


class Smoother(ABC):
    """平滑算法基类"""

    @abstractmethod
    def smooth(self, count: int, total: int, vocabulary_size: int) -> float:
        """计算平滑概率"""
        pass


class LaplaceSmoother(Smoother):
    """拉普拉斯平滑（Add-k Smoothing）

    P(w) = (C(w) + k) / (N + kV)

    其中 k=1 时为经典 Laplace smoothing
    """

    def __init__(self, k: float = 1.0):
        """
        Args:
            k: 平滑参数
        """
        self.k = k

    def smooth(self, count: int, total: int, vocabulary_size: int) -> float:
        """计算平滑概率"""
        return (count + self.k) / (total + self.k * vocabulary_size)

    def smooth_counts(self, counts: Dict[str, int]) -> Dict[str, float]:
        """对整个分布进行平滑"""
        vocab_size = len(counts)
        total = sum(counts.values())

        return {
            key: self.smooth(count, total, vocab_size)
            for key, count in counts.items()
        }


class GoodTuringSmoother(Smoother):
    """Good-Turing 平滑

    基于频率的频率估计未见事件的概率。

    P_GT(w) = (c+1)/N × N_{c+1}/N_c

    其中 N_c 是出现 c 次的词的数量
    """

    def __init__(self):
        self.frequency_of_frequencies: Dict[int, int] = defaultdict(int)
        self.total_tokens = 0

    def fit(self, counts: Dict[str, int]) -> 'GoodTuringSmoother':
        """计算频率的频率"""
        self.total_tokens = sum(counts.values())

        # 统计出现 c 次的词有多少个
        for count in counts.values():
            self.frequency_of_frequencies[count] += 1

        return self

    def smooth(self, count: int, total: int, vocabulary_size: int) -> float:
        """计算 Good-Turing 平滑概率"""
        if count == 0:
            # 未见词
            n1 = self.frequency_of_frequencies.get(1, 0)
            return n1 / total if total > 0 else 1.0 / vocabulary_size

        c_plus_1 = count + 1
        n_c = self.frequency_of_frequencies.get(count, 0)
        n_c_plus_1 = self.frequency_of_frequencies.get(c_plus_1, 0)

        if n_c > 0:
            adjusted_count = c_plus_1 * n_c_plus_1 / n_c
            return adjusted_count / total
        else:
            # 回退到 Laplace
            return (count + 1) / (total + vocabulary_size)

    def smooth_distribution(self, counts: Dict[str, int]) -> Dict[str, float]:
        """对整个分布进行平滑"""
        self.fit(counts)
        vocab_size = len(counts)
        total = sum(counts.values())

        # 计算未见词概率
        n1 = self.frequency_of_frequencies.get(1, 1)
        p0 = n1 / total if total > 0 else 1.0 / vocab_size

        # 分配总概率
        total_seen_prob = sum(
            self.smooth(count, total, vocab_size)
            for count in counts.values()
        )

        # 归一化
        probs = {}
        for key, count in counts.items():
            probs[key] = self.smooth(count, total, vocab_size)

        return probs


class KneserNeySmoother(Smoother):
    """Kneser-Ney 平滑

    最先进的 n-gram 平滑算法之一。
    使用折扣和回退机制。

    P_KN(w_i|w_{i-1}) = max(c(w_{i-1},w_i)-d, 0)/c(w_{i-1})
                       + λ(w_{i-1}) × P_cont(w_i)
    """

    def __init__(self, discount: float = 0.75):
        """
        Args:
            discount: 折扣参数 d
        """
        self.discount = discount

        # 统计信息
        self.ngram_counts: Dict[int, Dict[tuple, int]] = {}
        self.context_counts: Dict[int, Dict[tuple, int]] = {}

        # continuation 概率
        self.continuation_probs: Dict[str, float] = {}

    def fit(self,
            ngram_counts: Dict[int, Dict[tuple, int]],
            vocabulary: List[str]) -> 'KneserNeySmoother':
        """训练 Kneser-Ney 平滑器"""
        self.ngram_counts = ngram_counts

        # 计算上下文计数
        for n, counts in ngram_counts.items():
            self.context_counts[n] = defaultdict(int)
            for ngram, count in counts.items():
                context = ngram[:-1]
                self.context_counts[n][context] += count

        # 计算 continuation 概率（unigram）
        # P_cont(w) = |{w' : c(w',w) > 0}| / |{(w',w'') : c(w',w'') > 0}|
        if 2 in ngram_counts:
            bigram_types = len(ngram_counts[2])
            word_as_second = defaultdict(int)

            for bigram in ngram_counts[2]:
                word_as_second[bigram[-1]] += 1

            self.continuation_probs = {
                word: count / bigram_types
                for word, count in word_as_second.items()
            }
        else:
            # 回退到均匀分布
            self.continuation_probs = {
                word: 1.0 / len(vocabulary) for word in vocabulary
            }

        return self

    def smooth(self, count: int, total: int, vocabulary_size: int) -> float:
        """计算折扣后的概率"""
        discounted = max(count - self.discount, 0)
        return discounted / total if total > 0 else 0.0

    def get_prob(self, ngram: tuple) -> float:
        """计算 n-gram 的 Kneser-Ney 概率"""
        n = len(ngram)

        if n == 1:
            # unigram: 使用 continuation 概率
            return self.continuation_probs.get(ngram[0], 1e-10)

        if n not in self.ngram_counts:
            return 1e-10

        count = self.ngram_counts[n].get(ngram, 0)
        context = ngram[:-1]
        context_count = self.context_counts[n].get(context, 0)

        if context_count == 0:
            # 回退到低阶
            return self.get_prob(ngram[1:])

        # 折扣概率
        discounted_prob = max(count - self.discount, 0) / context_count

        # 插值权重
        alpha = self.discount / context_count
        alpha *= len([ng for ng in self.ngram_counts[n]
                     if ng[:-1] == context])

        # 递归计算低阶概率
        lower_order_prob = self.get_prob(ngram[1:])

        return discounted_prob + alpha * lower_order_prob


class InterpolationSmoother(Smoother):
    """插值平滑（Jelinek-Mercer）

    组合不同阶 n-gram 的概率：

    P(w_i|w_{i-n+1}^{i-1}) = ∑_{j=1}^{n} λ_j P(w_i|w_{i-j+1}^{i-1})

    其中 ∑ λ_j = 1
    """

    def __init__(self, lambdas: Optional[List[float]] = None):
        """
        Args:
            lambdas: 各阶 n-gram 的权重
        """
        self.lambdas = lambdas or [0.1, 0.3, 0.6]  # trigram, bigram, unigram

        self.ngram_counts: Dict[int, Dict[tuple, int]] = {}
        self.context_counts: Dict[int, Dict[tuple, int]] = {}

    def fit(self,
            ngram_counts: Dict[int, Dict[tuple, int]],
            context_counts: Dict[int, Dict[tuple, int]]) -> 'InterpolationSmoother':
        """设置 n-gram 统计"""
        self.ngram_counts = ngram_counts
        self.context_counts = context_counts
        return self

    def smooth(self, count: int, total: int, vocabulary_size: int) -> float:
        """基础平滑（Laplace 回退）"""
        return (count + 1) / (total + vocabulary_size)

    def get_interpolated_prob(self, ngram: tuple) -> float:
        """计算插值概率"""
        n = len(ngram)
        probs = []

        for i in range(n):
            # 从高阶到低阶
            order = n - i
            sub_ngram = ngram[i:i+order]

            if order in self.ngram_counts:
                count = self.ngram_counts[order].get(sub_ngram, 0)
                context = sub_ngram[:-1] if len(sub_ngram) > 1 else ()
                context_count = self.context_counts[order].get(context, 0)

                if context_count > 0:
                    probs.append(count / context_count)
                else:
                    probs.append(0.0)
            else:
                probs.append(0.0)

        # 确保 probs 数量与 lambdas 匹配
        while len(probs) < len(self.lambdas):
            # 回退到 unigram 概率
            if 1 in self.ngram_counts and ngram:
                total = sum(self.ngram_counts[1].values())
                count = self.ngram_counts[1].get((ngram[-1],), 0)
                probs.append(count / total if total > 0 else 0.0)
            else:
                probs.append(0.0)

        # 插值
        result = 0.0
        for i, lambda_weight in enumerate(self.lambdas[:len(probs)]):
            result += lambda_weight * probs[i]

        return result if result > 0 else 1e-10

    def optimize_lambdas(self,
                         held_out_data: List[List[str]],
                         ngram_counter,
                         iterations: int = 10) -> List[float]:
        """EM 算法优化 lambda 参数

        Args:
            held_out_data: 留存数据（token 序列列表）
            ngram_counter: NGramCounter 实例
            iterations: EM 迭代次数

        Returns:
            优化后的 lambda 参数
        """
        n = len(self.lambdas)

        for _ in range(iterations):
            # E-step: 计算期望计数
            expectations = [[0.0] * n for _ in range(n)]

            for tokens in held_out_data:
                for i in range(len(tokens)):
                    for order in range(1, n + 1):
                        if i >= order - 1:
                            ngram = tuple(tokens[i-order+1:i+1])

                            # 计算各阶贡献
                            for j in range(order):
                                sub_order = order - j
                                sub_ngram = ngram[j:j+sub_order]

                                count = ngram_counter.counts[sub_order].get(sub_ngram, 0)
                                context = sub_ngram[:-1] if len(sub_ngram) > 1 else ()
                                context_count = ngram_counter.context_counts.get(sub_order, {}).get(context, 0)

                                if context_count > 0:
                                    p = count / context_count
                                    expectations[order-1][sub_order-1] += self.lambdas[sub_order-1] * p

            # M-step: 更新 lambda
            for i in range(n):
                total = sum(expectations[i])
                if total > 0:
                    self.lambdas[i] = expectations[i][i] / total

            # 归一化
            lambda_sum = sum(self.lambdas)
            if lambda_sum > 0:
                self.lambdas = [l / lambda_sum for l in self.lambdas]

        return self.lambdas
