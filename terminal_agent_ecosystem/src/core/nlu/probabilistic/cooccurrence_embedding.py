"""共现词向量模块

基于词共现概率的词向量实现。
核心思想：相似上下文的词有相似含义。

数学基础：
1. 共现概率：P(w₂|w₁) = count(w₁,w₂) / count(w₁)
2. PMI：PMI(w₁,w₂) = log(P(w₁,w₂) / (P(w₁)P(w₂)))
3. 词向量：SVD分解共现矩阵得到低维表示
4. 相似度：cosine(v₁, v₂) = v₁·v₂ / (|v₁||v₂|)
"""

import math
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict
import numpy as np


class CooccurrenceEmbedding:
    """共现词向量

    通过统计词共现概率学习词向量。
    无需外部依赖，纯概率方法实现语义理解。
    """

    def __init__(
        self,
        window_size: int = 5,
        vector_dim: int = 100,
        min_count: int = 2,
        pmi_threshold: float = 0.0,
    ):
        """
        Args:
            window_size: 上下文窗口大小
            vector_dim: 词向量维度
            min_count: 最小词频阈值
            pmi_threshold: PMI 阈值（过滤噪声共现）
        """
        self.window_size = window_size
        self.vector_dim = vector_dim
        self.min_count = min_count
        self.pmi_threshold = pmi_threshold

        # 词表
        self.vocabulary: Set[str] = set()
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}

        # 词频统计
        self.word_counts: Dict[str, int] = defaultdict(int)
        self.total_words = 0

        # 共现统计
        self.cooccurrence: Dict[Tuple[str, str], int] = defaultdict(int)
        self.cooccurrence_total = 0

        # 词向量矩阵
        self.vectors: Optional[np.ndarray] = None  # shape: (vocab_size, vector_dim)

        # PMI 矩阵
        self.pmi_matrix: Optional[np.ndarray] = None

        # 是否已训练
        self._is_trained = False

    def tokenize(self, text: str) -> List[str]:
        """简单分词（可被 PMI Tokenizer 替代）"""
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

    def build_vocabulary(self, texts: List[str]) -> None:
        """构建词汇表"""
        # 统计词频
        for text in texts:
            tokens = self.tokenize(text)
            for token in tokens:
                self.word_counts[token] += 1
                self.total_words += 1

        # 过滤低频词
        self.vocabulary = {
            word for word, count in self.word_counts.items()
            if count >= self.min_count
        }

        # 建立索引映射
        self.word2idx = {word: idx for idx, word in enumerate(sorted(self.vocabulary))}
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}

    def count_cooccurrence(self, texts: List[str]) -> None:
        """统计共现"""
        for text in texts:
            tokens = self.tokenize(text)
            tokens = [t for t in tokens if t in self.vocabulary]

            for i, target in enumerate(tokens):
                # 上下文窗口
                start = max(0, i - self.window_size)
                end = min(len(tokens), i + self.window_size + 1)

                for j in range(start, end):
                    if i != j:
                        context = tokens[j]
                        self.cooccurrence[(target, context)] += 1
                        self.cooccurrence_total += 1

    def compute_pmi(self) -> np.ndarray:
        """计算 PMI 矩阵

        PMI(w₁, w₂) = log(P(w₁,w₂) / (P(w₁)P(w₂)))

        正 PMI：词倾向于共现
        负 PMI：词倾向于不共现
        """
        vocab_size = len(self.vocabulary)

        # 初始化 PMI 矩阵
        self.pmi_matrix = np.zeros((vocab_size, vocab_size))

        for (target, context), cooc_count in self.cooccurrence.items():
            if target in self.word2idx and context in self.word2idx:
                i = self.word2idx[target]
                j = self.word2idx[context]

                # P(w₁, w₂)
                p_cooc = cooc_count / self.cooccurrence_total

                # P(w₁) 和 P(w₂)
                p_target = self.word_counts[target] / self.total_words
                p_context = self.word_counts[context] / self.total_words

                # PMI
                if p_cooc > 0 and p_target > 0 and p_context > 0:
                    pmi = math.log(p_cooc / (p_target * p_context))

                    # 阈值过滤
                    if pmi >= self.pmi_threshold:
                        self.pmi_matrix[i, j] = pmi

        return self.pmi_matrix

    def train(self, texts: List[str]) -> 'CooccurrenceEmbedding':
        """训练词向量

        流程：
        1. 构建词汇表
        2. 统计共现
        3. 计算 PMI
        4. SVD 分解得到词向量
        """
        # Step 1: 词汇表
        self.build_vocabulary(texts)

        if len(self.vocabulary) < 2:
            return self

        # Step 2: 共现统计
        self.count_cooccurrence(texts)

        # Step 3: PMI
        self.compute_pmi()

        # Step 4: SVD 分解
        vocab_size = len(self.vocabulary)
        dim = min(self.vector_dim, vocab_size - 1)

        if self.pmi_matrix is not None and vocab_size > 0:
            try:
                # 奇异值分解
                U, S, Vt = np.linalg.svd(self.pmi_matrix, full_matrices=False)

                # 取前 dim 维
                self.vectors = U[:, :dim] * np.sqrt(S[:dim])

            except np.linalg.LinAlgError:
                # SVD 失败，使用随机初始化
                self.vectors = np.random.randn(vocab_size, dim) * 0.1

        self._is_trained = True
        return self

    def get_vector(self, word: str) -> Optional[np.ndarray]:
        """获取词向量"""
        if not self._is_trained or word not in self.word2idx:
            return None

        idx = self.word2idx[word]
        return self.vectors[idx] if self.vectors is not None else None

    def cosine_similarity(self, word1: str, word2: str) -> float:
        """计算余弦相似度"""
        v1 = self.get_vector(word1)
        v2 = self.get_vector(word2)

        if v1 is None or v2 is None:
            return 0.0

        dot = np.dot(v1, v2)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 > 0 and norm2 > 0:
            return float(dot / (norm1 * norm2))
        return 0.0

    def most_similar(self, word: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """获取最相似的词"""
        v = self.get_vector(word)
        if v is None or self.vectors is None:
            return []

        # 计算与所有词的相似度
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1)  # 避免除零
        normalized = self.vectors / norms

        v_norm = v / np.linalg.norm(v) if np.linalg.norm(v) > 0 else v
        similarities = np.dot(normalized, v_norm)

        # 获取 top-k
        top_indices = np.argsort(similarities)[::-1][:top_k + 1]

        results = []
        for idx in top_indices:
            if idx in self.idx2word:
                similar_word = self.idx2word[idx]
                if similar_word != word:
                    results.append((similar_word, float(similarities[idx])))

        return results[:top_k]

    def get_text_vector(self, text: str) -> np.ndarray:
        """获取文本向量（词向量平均）"""
        tokens = self.tokenize(text)
        vectors = []

        for token in tokens:
            v = self.get_vector(token)
            if v is not None:
                vectors.append(v)

        if vectors:
            return np.mean(vectors, axis=0)
        else:
            # 返回零向量
            dim = self.vector_dim if self.vectors is not None else 100
            return np.zeros(dim)

    def similarity_texts(self, text1: str, text2: str) -> float:
        """计算两段文本的相似度"""
        v1 = self.get_text_vector(text1)
        v2 = self.get_text_vector(text2)

        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 > 0 and norm2 > 0:
            return float(np.dot(v1, v2) / (norm1 * norm2))
        return 0.0

    def update_online(self, text: str) -> None:
        """在线更新（增量学习）

        简化版本：只更新共现计数，不重新分解
        定期调用 train() 进行完整更新
        """
        tokens = self.tokenize(text)
        tokens = [t for t in tokens if t in self.vocabulary]

        for i, target in enumerate(tokens):
            self.word_counts[target] += 1
            self.total_words += 1

            start = max(0, i - self.window_size)
            end = min(len(tokens), i + self.window_size + 1)

            for j in range(start, end):
                if i != j:
                    context = tokens[j]
                    self.cooccurrence[(target, context)] += 1
                    self.cooccurrence_total += 1

    def save(self, filepath: str) -> None:
        """保存模型"""
        import json

        data = {
            "window_size": self.window_size,
            "vector_dim": self.vector_dim,
            "min_count": self.min_count,
            "vocabulary": list(self.vocabulary),
            "word_counts": dict(self.word_counts),
            "total_words": self.total_words,
            "vectors": self.vectors.tolist() if self.vectors is not None else None,
            "word2idx": self.word2idx,
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath: str) -> 'CooccurrenceEmbedding':
        """加载模型"""
        import json

        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        embedding = cls(
            window_size=data.get("window_size", 5),
            vector_dim=data.get("vector_dim", 100),
            min_count=data.get("min_count", 2),
        )

        embedding.vocabulary = set(data["vocabulary"])
        embedding.word_counts = defaultdict(int, data["word_counts"])
        embedding.total_words = data["total_words"]
        embedding.word2idx = data["word2idx"]
        embedding.idx2word = {idx: word for word, idx in embedding.word2idx.items()}

        if data["vectors"] is not None:
            embedding.vectors = np.array(data["vectors"])

        embedding._is_trained = True
        return embedding


class SemanticIntentClassifier:
    """语义意图分类器

    结合词向量语义理解和概率分类
    """

    def __init__(self, embedding: CooccurrenceEmbedding):
        self.embedding = embedding

        # 意图原型向量
        self.intent_prototypes: Dict[str, np.ndarray] = {}

        # 意图词权重（TF-IDF 风格）
        self.intent_word_weights: Dict[str, Dict[str, float]] = defaultdict(dict)

        # 意图先验
        self.intent_priors: Dict[str, float] = {}

    def train(
        self,
        data: List[Tuple[str, str]],
    ) -> 'SemanticIntentClassifier':
        """训练

        Args:
            data: [(text, intent), ...]
        """
        # 统计意图频率
        intent_counts: Dict[str, int] = defaultdict(int)
        intent_texts: Dict[str, List[str]] = defaultdict(list)

        for text, intent in data:
            intent_counts[intent] += 1
            intent_texts[intent].append(text)

        total = sum(intent_counts.values())
        self.intent_priors = {i: c / total for i, c in intent_counts.items()}

        # 计算意图原型向量（所有文本向量的加权平均）
        for intent, texts in intent_texts.items():
            vectors = [self.embedding.get_text_vector(t) for t in texts]
            vectors = [v for v in vectors if np.linalg.norm(v) > 0]

            if vectors:
                self.intent_prototypes[intent] = np.mean(vectors, axis=0)

        # 计算意图词权重（TF-IDF）
        for intent, texts in intent_texts.items():
            # 统计词频
            word_doc_count: Dict[str, int] = defaultdict(int)
            for text in texts:
                tokens = set(self.embedding.tokenize(text))
                for token in tokens:
                    word_doc_count[token] += 1

            # TF-IDF 权重
            n_docs = len(texts)
            for word, count in word_doc_count.items():
                tf = count / n_docs
                idf = math.log(total / (count + 1))  # 简化 IDF
                self.intent_word_weights[intent][word] = tf * idf

        return self

    def predict(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        """预测意图

        Returns:
            (intent, confidence, probabilities)
        """
        if not self.intent_prototypes:
            return "unknown", 0.0, {}

        text_vector = self.embedding.get_text_vector(text)

        # 计算与每个意图的相似度
        scores = {}

        for intent, prototype in self.intent_prototypes.items():
            # 语义相似度
            if np.linalg.norm(text_vector) > 0 and np.linalg.norm(prototype) > 0:
                semantic_sim = float(
                    np.dot(text_vector, prototype) /
                    (np.linalg.norm(text_vector) * np.linalg.norm(prototype))
                )
            else:
                semantic_sim = 0.0

            # 词权重匹配
            tokens = self.embedding.tokenize(text)
            weight_score = 0.0
            for token in tokens:
                weight_score += self.intent_word_weights[intent].get(token, 0)
            weight_score = weight_score / (len(tokens) + 1) if tokens else 0

            # 综合得分
            scores[intent] = (
                0.6 * semantic_sim +
                0.3 * weight_score +
                0.1 * self.intent_priors.get(intent, 0)
            )

        # 归一化
        total = sum(scores.values())
        if total > 0:
            probabilities = {i: s / total for i, s in scores.items()}
        else:
            probabilities = {i: 1 / len(scores) for i in scores}

        # 最佳意图
        best_intent = max(probabilities, key=probabilities.get)
        confidence = probabilities[best_intent]

        return best_intent, confidence, probabilities
