"""词向量数据库模块

基于共现概率的词向量实现，为知识黑洞引擎提供语义嵌入。

核心思想：相似上下文的词有相似含义。

数学基础：
1. 共现概率：P(w₂|w₁) = count(w₁,w₂) / count(w₁)
2. PMI：PMI(w₁,w₂) = log(P(w₁,w₂) / (P(w₁)P(w₂)))
3. 词向量：SVD分解共现矩阵得到低维表示
4. 相似度：cosine(v₁, v₂) = v₁·v₂ / (|v₁||v₂|)
"""

import math
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict
from scipy.spatial import KDTree


class WordVectorDatabase:
    """词向量数据库

    通过统计词共现概率学习词向量。
    支持在线更新和语义检索。
    """

    def __init__(
        self,
        vector_dim: int = 100,
        window_size: int = 5,
        min_count: int = 1,
        pmi_threshold: float = 0.0,
    ):
        """
        Args:
            vector_dim: 词向量维度
            window_size: 上下文窗口大小
            min_count: 最小词频阈值
            pmi_threshold: PMI 阈值（过滤噪声共现）
        """
        self.vector_dim = vector_dim
        self.window_size = window_size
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
        self.vectors: Optional[np.ndarray] = None

        # KDTree 用于快速近邻搜索
        self.kdtree: Optional[KDTree] = None

        # 是否已训练
        self._is_trained = False

    def tokenize(self, text: str) -> List[str]:
        """中文分词（基于字的简单分词）"""
        tokens = []
        current_word = []

        for char in text:
            if '一' <= char <= '鿿':  # 中文字符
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
        if vocab_size == 0:
            return np.zeros((0, 0))

        # 初始化 PMI 矩阵
        pmi_matrix = np.zeros((vocab_size, vocab_size))

        for (target, context), cooc_count in self.cooccurrence.items():
            if target in self.word2idx and context in self.word2idx:
                i = self.word2idx[target]
                j = self.word2idx[context]

                # P(w₁, w₂)
                p_cooc = cooc_count / (self.cooccurrence_total + 1e-10)

                # P(w₁) 和 P(w₂)
                p_target = self.word_counts[target] / (self.total_words + 1e-10)
                p_context = self.word_counts[context] / (self.total_words + 1e-10)

                # PMI
                if p_cooc > 0 and p_target > 0 and p_context > 0:
                    pmi = math.log(p_cooc / (p_target * p_context))

                    # 阈值过滤
                    if pmi >= self.pmi_threshold:
                        pmi_matrix[i, j] = pmi

        return pmi_matrix

    def train(self, texts: List[str]) -> 'WordVectorDatabase':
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
        pmi_matrix = self.compute_pmi()

        # Step 4: SVD 分解
        vocab_size = len(self.vocabulary)
        dim = min(self.vector_dim, vocab_size - 1)

        if pmi_matrix is not None and vocab_size > 0 and pmi_matrix.size > 0:
            try:
                # 奇异值分解
                U, S, Vt = np.linalg.svd(pmi_matrix, full_matrices=False)

                # 取前 dim 维
                self.vectors = U[:, :dim] * np.sqrt(S[:dim])

                # 构建 KDTree
                self.kdtree = KDTree(self.vectors)

            except np.linalg.LinAlgError:
                # SVD 失败，使用随机初始化
                self.vectors = np.random.randn(vocab_size, dim) * 0.1
                self.kdtree = KDTree(self.vectors)

        self._is_trained = True
        return self

    def get_vector(self, word: str) -> Optional[np.ndarray]:
        """获取词向量"""
        if not self._is_trained or word not in self.word2idx:
            return None

        idx = self.word2idx[word]
        return self.vectors[idx] if self.vectors is not None else None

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

    def text_similarity(self, text1: str, text2: str) -> float:
        """计算两段文本的相似度"""
        v1 = self.get_text_vector(text1)
        v2 = self.get_text_vector(text2)

        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 > 0 and norm2 > 0:
            return float(np.dot(v1, v2) / (norm1 * norm2))
        return 0.0

    def most_similar(self, word: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """获取最相似的词"""
        v = self.get_vector(word)
        if v is None or self.vectors is None or self.kdtree is None:
            return []

        # 使用 KDTree 快速搜索
        v = v.reshape(1, -1)
        distances, indices = self.kdtree.query(v, k=top_k + 1)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx in self.idx2word:
                similar_word = self.idx2word[idx]
                if similar_word != word:
                    # 距离转相似度
                    similarity = 1.0 / (1.0 + dist)
                    results.append((similar_word, similarity))

        return results[:top_k]

    def find_similar_texts(
        self,
        query: str,
        texts: List[str],
        top_k: int = 5
    ) -> List[Tuple[int, float]]:
        """在文本列表中找最相似的"""
        query_vec = self.get_text_vector(query)
        if np.linalg.norm(query_vec) == 0:
            return []

        scores = []
        for i, text in enumerate(texts):
            text_vec = self.get_text_vector(text)
            if np.linalg.norm(text_vec) > 0:
                sim = float(np.dot(query_vec, text_vec) /
                           (np.linalg.norm(query_vec) * np.linalg.norm(text_vec)))
                scores.append((i, sim))

        scores.sort(key=lambda x: -x[1])
        return scores[:top_k]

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

    def get_embedding_dim(self) -> int:
        """获取向量维度"""
        if self.vectors is not None:
            return self.vectors.shape[1]
        return self.vector_dim

    def get_vocabulary_size(self) -> int:
        """获取词汇表大小"""
        return len(self.vocabulary)

    def save(self, filepath: str) -> None:
        """保存模型"""
        import json

        data = {
            "vector_dim": self.vector_dim,
            "window_size": self.window_size,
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
    def load(cls, filepath: str) -> 'WordVectorDatabase':
        """加载模型"""
        import json

        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        embedding = cls(
            vector_dim=data.get("vector_dim", 100),
            window_size=data.get("window_size", 5),
            min_count=data.get("min_count", 1),
        )

        embedding.vocabulary = set(data["vocabulary"])
        embedding.word_counts = defaultdict(int, data["word_counts"])
        embedding.total_words = data["total_words"]
        embedding.word2idx = data["word2idx"]
        embedding.idx2word = {idx: word for word, idx in embedding.word2idx.items()}

        if data["vectors"] is not None:
            embedding.vectors = np.array(data["vectors"])
            embedding.kdtree = KDTree(embedding.vectors)

        embedding._is_trained = True
        return embedding
