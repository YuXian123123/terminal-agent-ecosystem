"""核心概率计算模块

实现概率论基础算法，为 NLU 提供数学基础。
"""

import math
from typing import Dict, List, Optional, Tuple, Any, Union
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class ProbabilityDistribution:
    """概率分布类

    封装概率分布操作，支持平滑、归一化、采样等。
    """

    probs: Dict[str, float] = field(default_factory=dict)
    _log_probs: Optional[Dict[str, float]] = field(default=None, repr=False)

    def __post_init__(self):
        """初始化后自动归一化"""
        if self.probs:
            self.normalize()

    @property
    def log_probs(self) -> Dict[str, float]:
        """获取对数概率（延迟计算）"""
        if self._log_probs is None:
            self._log_probs = {
                k: math.log(v) if v > 0 else float('-inf')
                for k, v in self.probs.items()
            }
        return self._log_probs

    def normalize(self) -> 'ProbabilityDistribution':
        """归一化概率分布"""
        total = sum(self.probs.values())
        if total > 0:
            self.probs = {k: v / total for k, v in self.probs.items()}
        self._log_probs = None  # 清除缓存
        return self

    def get(self, key: str, default: float = 0.0) -> float:
        """获取概率"""
        return self.probs.get(key, default)

    def sample(self) -> str:
        """从分布中采样"""
        import random
        r = random.random()
        cumsum = 0.0
        for key, prob in self.probs.items():
            cumsum += prob
            if r < cumsum:
                return key
        # 返回最后一个（处理浮点误差）
        return list(self.probs.keys())[-1] if self.probs else ""

    def top_k(self, k: int = 5) -> List[Tuple[str, float]]:
        """获取概率最高的 k 个项"""
        sorted_items = sorted(self.probs.items(), key=lambda x: -x[1])
        return sorted_items[:k]

    def entropy(self) -> float:
        """计算香农熵 H(X) = -∑ p(x) log₂ p(x)"""
        return entropy(self.probs)

    def max_entropy(self) -> float:
        """计算最大熵（均匀分布）"""
        return math.log2(len(self.probs)) if len(self.probs) > 1 else 0.0

    def normalized_entropy(self) -> float:
        """归一化熵 H/H_max ∈ [0, 1]"""
        h_max = self.max_entropy()
        return self.entropy() / h_max if h_max > 0 else 0.0

    def confidence(self) -> float:
        """置信度 = 1 - H/H_max"""
        return 1.0 - self.normalized_entropy()

    def kl_divergence(self, other: 'ProbabilityDistribution') -> float:
        """KL 散度 D_KL(P || Q)"""
        return kl_divergence(self.probs, other.probs)

    def update(self, key: str, count: float) -> 'ProbabilityDistribution':
        """更新计数（用于训练）"""
        self.probs[key] = self.probs.get(key, 0) + count
        self._log_probs = None
        return self

    def __getitem__(self, key: str) -> float:
        return self.get(key)

    def __setitem__(self, key: str, value: float):
        self.probs[key] = value
        self._log_probs = None

    def __contains__(self, key: str) -> bool:
        return key in self.probs

    def __len__(self) -> int:
        return len(self.probs)

    def __repr__(self) -> str:
        top = self.top_k(3)
        return f"ProbabilityDistribution({dict(top)}...)"


def entropy(probs: Dict[str, float]) -> float:
    """计算香农熵

    H(X) = -∑ p(x) log₂ p(x)

    Args:
        probs: 概率分布字典

    Returns:
        熵值（bits）
    """
    h = 0.0
    for p in probs.values():
        if p > 0:
            h -= p * math.log2(p)
    return h


def kl_divergence(p: Dict[str, float], q: Dict[str, float]) -> float:
    """计算 KL 散度

    D_KL(P || Q) = ∑ p(x) log₂(p(x) / q(x))

    Args:
        p: 真实分布
        q: 近似分布

    Returns:
        KL 散度（bits）
    """
    kl = 0.0
    all_keys = set(p.keys()) | set(q.keys())

    for key in all_keys:
        p_val = p.get(key, 1e-10)
        q_val = q.get(key, 1e-10)

        if p_val > 0:
            kl += p_val * math.log2(p_val / q_val)

    return max(0.0, kl)  # 处理数值误差


def softmax(scores: Dict[str, float]) -> Dict[str, float]:
    """Softmax 归一化

    softmax(xᵢ) = exp(xᵢ) / ∑ⱼ exp(xⱼ)

    Args:
        scores: 原始分数字典

    Returns:
        概率分布字典
    """
    # 数值稳定版本
    max_score = max(scores.values()) if scores else 0
    exp_scores = {k: math.exp(v - max_score) for k, v in scores.items()}
    total = sum(exp_scores.values())

    if total > 0:
        return {k: v / total for k, v in exp_scores.items()}
    return {k: 1.0 / len(scores) for k in scores} if scores else {}


def log_sum_exp(log_probs: Dict[str, float]) -> float:
    """对数求和指数运算（数值稳定）

    log∑exp(xᵢ) = max(x) + log∑exp(xᵢ - max(x))

    Args:
        log_probs: 对数概率字典

    Returns:
        log(sum(exp(log_probs)))
    """
    if not log_probs:
        return float('-inf')

    values = list(log_probs.values())
    max_val = max(values)

    if max_val == float('-inf'):
        return float('-inf')

    return max_val + math.log(sum(math.exp(v - max_val) for v in values))


def normalize_distribution(counts: Dict[str, float],
                          alpha: float = 0.0) -> Dict[str, float]:
    """归一化计数为概率分布

    支持拉普拉斯平滑

    Args:
        counts: 计数字典
        alpha: 平滑参数（Laplace smoothing）

    Returns:
        概率分布字典
    """
    total = sum(counts.values()) + alpha * len(counts)

    if total > 0:
        return {k: (v + alpha) / total for k, v in counts.items()}
    return {k: 1.0 / len(counts) for k in counts} if counts else {}


def perplexity(prob_dist: ProbabilityDistribution,
               test_data: List[str]) -> float:
    """计算困惑度

    PP = 2^H = exp(-1/N ∑ log p(w))

    Args:
        prob_dist: 概率分布
        test_data: 测试数据

    Returns:
        困惑度
    """
    if not test_data:
        return float('inf')

    log_prob_sum = 0.0
    for word in test_data:
        p = prob_dist.get(word, 1e-10)
        log_prob_sum += math.log2(p)

    avg_log_prob = log_prob_sum / len(test_data)
    return math.pow(2, -avg_log_prob)


def mutual_information(joint_probs: Dict[Tuple[str, str], float],
                       marginals: Tuple[Dict[str, float], Dict[str, float]]
                       ) -> float:
    """计算互信息

    I(X; Y) = ∑∑ p(x,y) log₂(p(x,y) / (p(x)p(y)))

    Args:
        joint_probs: 联合概率分布 P(X,Y)
        marginals: 边缘概率分布 (P(X), P(Y))

    Returns:
        互信息（bits）
    """
    mi = 0.0
    p_x, p_y = marginals

    for (x, y), p_xy in joint_probs.items():
        if p_xy > 0:
            p_x_val = p_x.get(x, 1e-10)
            p_y_val = p_y.get(y, 1e-10)
            mi += p_xy * math.log2(p_xy / (p_x_val * p_y_val))

    return max(0.0, mi)


def conditional_entropy(joint_probs: Dict[Tuple[str, str], float],
                        marginal_x: Dict[str, float]) -> float:
    """计算条件熵

    H(Y|X) = -∑∑ p(x,y) log₂ p(y|x)

    Args:
        joint_probs: 联合概率分布
        marginal_x: X 的边缘分布

    Returns:
        条件熵（bits）
    """
    h = 0.0

    for (x, y), p_xy in joint_probs.items():
        p_x = marginal_x.get(x, 1e-10)
        if p_xy > 0 and p_x > 0:
            p_y_given_x = p_xy / p_x
            h -= p_xy * math.log2(p_y_given_x)

    return h


class NGramCounter:
    """N-gram 计数器

    用于统计文本中的 n-gram 频率。
    """

    def __init__(self, max_n: int = 3):
        """
        Args:
            max_n: 最大 n-gram 阶数
        """
        self.max_n = max_n
        self.counts: Dict[int, Dict[tuple, int]] = {
            n: defaultdict(int) for n in range(1, max_n + 1)
        }
        self.context_counts: Dict[int, Dict[tuple, int]] = {
            n: defaultdict(int) for n in range(1, max_n + 1)
        }
        self.total_tokens = 0

    def count(self, tokens: List[str]) -> None:
        """统计 token 序列的 n-gram"""
        self.total_tokens += len(tokens)

        for n in range(1, self.max_n + 1):
            for i in range(len(tokens) - n + 1):
                ngram = tuple(tokens[i:i+n])
                self.counts[n][ngram] += 1

                # 统计上下文计数
                if n > 1:
                    context = ngram[:-1]
                    self.context_counts[n][context] += 1

    def get_prob(self, ngram: tuple, alpha: float = 1.0) -> float:
        """获取 n-gram 的平滑概率"""
        n = len(ngram)
        if n == 1:
            # unigram
            total = self.total_tokens + alpha * len(self.counts[1])
            return (self.counts[1].get(ngram, 0) + alpha) / total
        else:
            # n-gram with context
            context = ngram[:-1]
            context_count = sum(
                v for k, v in self.counts[n].items()
                if k[:-1] == context
            )
            total = context_count + alpha * len(self.counts[n])
            return (self.counts[n].get(ngram, 0) + alpha) / total

    def get_distribution(self, context: tuple = (),
                        alpha: float = 1.0) -> ProbabilityDistribution:
        """获取给定上下文的条件概率分布"""
        n = len(context) + 1

        probs = {}
        for ngram, count in self.counts[n].items():
            if ngram[:-1] == context:
                probs[ngram[-1]] = count

        # 添加未出现的词
        for unigram in self.counts[1]:
            if unigram[0] not in probs:
                probs[unigram[0]] = alpha

        return ProbabilityDistribution(probs).normalize()

    def vocabulary_size(self) -> int:
        """获取词汇表大小"""
        return len(self.counts[1])
