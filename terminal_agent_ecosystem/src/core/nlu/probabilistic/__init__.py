"""概率自回归 NLU 模块

基于概率论和自回归预测的自然语言理解系统。
核心思想：NLU 本质是概率预测问题。

数学基础：
- 贝叶斯定理: P(intent|text) ∝ P(intent) × P(text|intent)
- 自回归: P(text) = ∏ P(wᵢ|w₁...wᵢ₋₁)
- 信息论: 熵、KL散度量化不确定性
"""

from .core import (
    ProbabilityDistribution,
    entropy,
    kl_divergence,
    softmax,
    log_sum_exp,
    normalize_distribution,
)
from .smoothing import (
    LaplaceSmoother,
    GoodTuringSmoother,
    KneserNeySmoother,
    InterpolationSmoother,
)
from .autoregressive_classifier import AutoregressiveIntentClassifier
from .probabilistic_extractor import ProbabilisticEntityExtractor
from .bayesian_learner import BayesianLearner

__all__ = [
    # 核心概率
    "ProbabilityDistribution",
    "entropy",
    "kl_divergence",
    "softmax",
    "log_sum_exp",
    "normalize_distribution",
    # 平滑算法
    "LaplaceSmoother",
    "GoodTuringSmoother",
    "KneserNeySmoother",
    "InterpolationSmoother",
    # 分类器
    "AutoregressiveIntentClassifier",
    # 实体提取
    "ProbabilisticEntityExtractor",
    # 学习器
    "BayesianLearner",
]
