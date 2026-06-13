"""概率实体提取器

使用简化的 CRF (条件随机场) 和 Viterbi 算法进行实体识别。

核心公式：
P(tags | text) ∝ exp(∑ᵢ ∑ⱼ λⱼ fⱼ(wᵢ, tagᵢ, tagᵢ₋₁))

使用 Viterbi 动态规划解码最优标签序列。
"""

import math
from typing import Dict, List, Tuple, Optional, Callable
from collections import defaultdict
from dataclasses import dataclass

from .core import ProbabilityDistribution, log_sum_exp


@dataclass
class Entity:
    """实体"""
    entity_type: str
    value: str
    start: int
    end: int
    confidence: float

    def __repr__(self) -> str:
        return f"Entity({self.entity_type}={self.value!r}, conf={self.confidence:.2f})"


@dataclass
class TagSequence:
    """标签序列预测结果"""
    tags: List[str]
    tokens: List[str]
    log_prob: float
    entities: List[Entity]


class ProbabilisticEntityExtractor:
    """概率实体提取器

    使用 HMM/CRF 风格的序列标注模型：
    - 发射概率 P(w|tag)
    - 转移概率 P(tagᵢ|tagᵢ₋₁)
    - Viterbi 解码找最优路径
    """

    # BIO 标签格式
    TAG_SCHEMA = "BIO"

    # 特殊标签
    START_TAG = "<START>"
    END_TAG = "<END>"
    O_TAG = "O"  # Outside

    def __init__(self, entity_types: Optional[List[str]] = None):
        """
        Args:
            entity_types: 实体类型列表
        """
        self.entity_types = entity_types or [
            "person", "location", "time", "number", "file", "emotion"
        ]

        # 构建 BIO 标签集
        self.tags = [self.O_TAG]
        for entity_type in self.entity_types:
            self.tags.append(f"B-{entity_type}")  # Begin
            self.tags.append(f"I-{entity_type}")  # Inside

        # 发射概率 P(w|tag)
        self.emission_counts: Dict[str, Dict[str, int]] = {
            tag: defaultdict(int) for tag in self.tags
        }
        self.emission_probs: Dict[str, Dict[str, float]] = {
            tag: {} for tag in self.tags
        }

        # 转移概率 P(tagᵢ|tagᵢ₋₁)
        self.transition_counts: Dict[str, Dict[str, int]] = {
            tag: defaultdict(int) for tag in self.tags + [self.START_TAG]
        }
        self.transition_probs: Dict[str, Dict[str, float]] = {
            tag: {} for tag in self.tags + [self.START_TAG]
        }

        # 特征函数权重 (简化 CRF)
        self.feature_weights: Dict[str, float] = defaultdict(float)

        # 词汇表
        self.vocabulary: set = set()

        # 是否已训练
        self._is_trained = False

        # 特征函数
        self._feature_functions = self._build_feature_functions()

    def _build_feature_functions(self) -> List[Callable]:
        """构建特征函数"""
        return [
            # 特征 1: 是否是数字
            lambda w, tag: 1.0 if w.isdigit() and tag in ["B-number", "I-number"] else 0.0,

            # 特征 2: 是否包含日期格式
            lambda w, tag: 1.0 if self._is_date_like(w) and tag in ["B-time", "I-time"] else 0.0,

            # 特征 3: 是否是文件扩展名
            lambda w, tag: 1.0 if self._is_file_like(w) and tag in ["B-file", "I-file"] else 0.0,

            # 特征 4: 是否是中文字符（可能是人名）
            lambda w, tag: 1.0 if self._is_chinese(w) and tag in ["B-person", "I-person"] else 0.0,

            # 特征 5: 是否是情感词
            lambda w, tag: 1.0 if self._is_emotion_word(w) and tag in ["B-emotion", "I-emotion"] else 0.0,
        ]

    def _is_date_like(self, word: str) -> bool:
        """判断是否像日期"""
        import re
        patterns = [
            r'\d{4}[-/]\d{1,2}[-/]\d{1,2}',  # 2024-01-15
            r'\d{1,2}月\d{1,2}日',  # 1月15日
            r'[今昨明后天]',  # 今天, 昨天
            r'[早晚中午傍晚]',  # 时间词
        ]
        return any(re.search(p, word) for p in patterns)

    def _is_file_like(self, word: str) -> bool:
        """判断是否像文件名"""
        import re
        return bool(re.search(r'\.(csv|json|xlsx|txt|py|js|ts|md)$', word, re.I))

    def _is_chinese(self, word: str) -> bool:
        """判断是否是中文"""
        return all('一' <= c <= '鿿' for c in word) if word else False

    def _is_emotion_word(self, word: str) -> bool:
        """判断是否是情感词"""
        emotion_chars = set('笑哭悲喜怒愁苦乐忧恐惊爱恨')
        return any(c in emotion_chars for c in word)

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

    def train(self, data: List[Tuple[str, List[Tuple[int, int, str]]]]) -> 'ProbabilisticEntityExtractor':
        """训练实体提取器

        Args:
            data: [(text, [(start, end, entity_type), ...]), ...]

        Returns:
            self
        """
        for text, annotations in data:
            tokens = self.tokenize(text)
            self.vocabulary.update(tokens)

            # 将字符级别的标注转换为 token 级别的标签
            tags = self._annotations_to_tags(text, tokens, annotations)

            # 统计发射和转移概率
            prev_tag = self.START_TAG
            for token, tag in zip(tokens, tags):
                self.emission_counts[tag][token] += 1
                self.transition_counts[prev_tag][tag] += 1
                prev_tag = tag

            # 结束转移
            self.transition_counts[prev_tag][self.END_TAG] += 1

        # 计算概率
        self._compute_probabilities()

        self._is_trained = True
        return self

    def _annotations_to_tags(
        self,
        text: str,
        tokens: List[str],
        annotations: List[Tuple[int, int, str]]
    ) -> List[str]:
        """将标注转换为 BIO 标签"""
        # 构建 token 位置映射
        token_positions = []
        pos = 0
        for token in tokens:
            # 找到 token 在 text 中的位置
            idx = text.find(token, pos)
            token_positions.append((idx, idx + len(token)))
            pos = idx + len(token)

        # 初始化为 O 标签
        tags = [self.O_TAG] * len(tokens)

        # 根据标注设置标签
        for start, end, entity_type in annotations:
            for i, (tok_start, tok_end) in enumerate(token_positions):
                # token 在实体范围内
                if tok_start >= start and tok_end <= end:
                    if tok_start == start:
                        tags[i] = f"B-{entity_type}"
                    else:
                        tags[i] = f"I-{entity_type}"

        return tags

    def _compute_probabilities(self) -> None:
        """计算概率分布"""
        # 发射概率 P(w|tag)
        for tag in self.tags:
            total = sum(self.emission_counts[tag].values())
            vocab_size = len(self.vocabulary)
            for word in self.vocabulary:
                count = self.emission_counts[tag].get(word, 0)
                self.emission_probs[tag][word] = (count + 1) / (total + vocab_size)

        # 转移概率 P(tagᵢ|tagᵢ₋₁)
        for prev_tag in self.tags + [self.START_TAG]:
            total = sum(self.transition_counts[prev_tag].values())
            n_tags = len(self.tags)
            for tag in self.tags:
                count = self.transition_counts[prev_tag].get(tag, 0)
                self.transition_probs[prev_tag][tag] = (count + 1) / (total + n_tags)

    def _compute_feature_score(self, word: str, tag: str) -> float:
        """计算特征函数得分"""
        score = 0.0
        for i, func in enumerate(self._feature_functions):
            feature_val = func(word, tag)
            weight = self.feature_weights.get(f"f{i}_{tag}", 0.0)
            score += weight * feature_val
        return score

    def extract(self, text: str) -> List[Entity]:
        """提取实体（Viterbi 解码）"""
        tokens = self.tokenize(text)

        if not tokens or not self._is_trained:
            return []

        # Viterbi 解码
        tag_sequence = self._viterbi_decode(tokens)

        # 将标签序列转换为实体
        return self._tags_to_entities(tokens, tag_sequence.tags)

    def _viterbi_decode(self, tokens: List[str]) -> TagSequence:
        """Viterbi 算法解码最优标签序列

        动态规划：
        dp[i][tag] = max P(tag₁...tagᵢ | w₁...wᵢ)
        """
        n = len(tokens)

        # dp[i][tag] = 最佳对数概率
        dp: List[Dict[str, float]] = [
            defaultdict(lambda: float('-inf'))
            for _ in range(n)
        ]

        # backpointers[i][tag] = 前一个最佳标签
        backpointers: List[Dict[str, str]] = [{} for _ in range(n)]

        # 初始化 (i=0)
        for tag in self.tags:
            # P(tag|START) + P(w₀|tag)
            trans_p = self.transition_probs[self.START_TAG].get(tag, 1e-10)
            emit_p = self.emission_probs[tag].get(tokens[0], 1e-10)
            feature_score = self._compute_feature_score(tokens[0], tag)

            dp[0][tag] = math.log(trans_p) + math.log(emit_p) + feature_score

        # 递推
        for i in range(1, n):
            for tag in self.tags:
                best_score = float('-inf')
                best_prev = None

                emit_p = self.emission_probs[tag].get(tokens[i], 1e-10)
                feature_score = self._compute_feature_score(tokens[i], tag)

                for prev_tag in self.tags:
                    trans_p = self.transition_probs[prev_tag].get(tag, 1e-10)

                    score = (
                        dp[i-1][prev_tag] +
                        math.log(trans_p) +
                        math.log(emit_p) +
                        feature_score
                    )

                    if score > best_score:
                        best_score = score
                        best_prev = prev_tag

                dp[i][tag] = best_score
                backpointers[i][tag] = best_prev

        # 回溯
        best_final_tag = max(dp[n-1], key=dp[n-1].get)
        tags = [best_final_tag]
        for i in range(n - 1, 0, -1):
            tags.append(backpointers[i][tags[-1]])
        tags.reverse()

        return TagSequence(
            tags=tags,
            tokens=tokens,
            log_prob=dp[n-1][best_final_tag],
            entities=[],  # 稍后填充
        )

    def _tags_to_entities(self, tokens: List[str], tags: List[str]) -> List[Entity]:
        """将标签序列转换为实体列表"""
        entities = []
        current_entity = None
        current_start = 0

        for i, (token, tag) in enumerate(zip(tokens, tags)):
            if tag.startswith("B-"):
                # 开始新实体
                if current_entity:
                    entities.append(Entity(
                        entity_type=current_entity,
                        value=''.join(tokens[current_start:i]),
                        start=current_start,
                        end=i,
                        confidence=0.9,
                    ))
                current_entity = tag[2:]
                current_start = i

            elif tag.startswith("I-"):
                # 继续当前实体
                entity_type = tag[2:]
                if current_entity != entity_type:
                    # 类型不匹配，结束前一个
                    if current_entity:
                        entities.append(Entity(
                            entity_type=current_entity,
                            value=''.join(tokens[current_start:i]),
                            start=current_start,
                            end=i,
                            confidence=0.9,
                        ))
                    current_entity = entity_type
                    current_start = i

            else:
                # O 标签，结束当前实体
                if current_entity:
                    entities.append(Entity(
                        entity_type=current_entity,
                        value=''.join(tokens[current_start:i]),
                        start=current_start,
                        end=i,
                        confidence=0.9,
                    ))
                    current_entity = None

        # 处理最后一个实体
        if current_entity:
            entities.append(Entity(
                entity_type=current_entity,
                value=''.join(tokens[current_start:]),
                start=current_start,
                end=len(tokens),
                confidence=0.9,
            ))

        return entities

    def update_online(
        self,
        text: str,
        annotations: List[Tuple[int, int, str]],
        weight: float = 1.0
    ) -> None:
        """在线学习更新"""
        tokens = self.tokenize(text)
        self.vocabulary.update(tokens)

        tags = self._annotations_to_tags(text, tokens, annotations)

        prev_tag = self.START_TAG
        for token, tag in zip(tokens, tags):
            self.emission_counts[tag][token] += weight
            self.transition_counts[prev_tag][tag] += weight
            prev_tag = tag

        self.transition_counts[prev_tag][self.END_TAG] += weight

        # 重新计算概率
        self._compute_probabilities()

    def get_supported_entity_types(self) -> List[str]:
        """获取支持的实体类型"""
        return self.entity_types

    def save(self, filepath: str) -> None:
        """保存模型"""
        import json

        data = {
            "entity_types": self.entity_types,
            "emission_probs": {
                tag: dict(probs)
                for tag, probs in self.emission_probs.items()
            },
            "transition_probs": {
                tag: dict(probs)
                for tag, probs in self.transition_probs.items()
            },
            "feature_weights": dict(self.feature_weights),
            "vocabulary": list(self.vocabulary),
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath: str) -> 'ProbabilisticEntityExtractor':
        """加载模型"""
        import json

        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        extractor = cls(entity_types=data["entity_types"])
        extractor.vocabulary = set(data["vocabulary"])
        extractor.feature_weights = defaultdict(float, data["feature_weights"])

        for tag, probs in data["emission_probs"].items():
            extractor.emission_probs[tag] = probs

        for tag, probs in data["transition_probs"].items():
            extractor.transition_probs[tag] = probs

        extractor._is_trained = True
        return extractor
