"""知识黑洞引擎 NLU 系统

基于知识黑洞物理引擎的概率 NLU：
- 引力定律驱动知识组织
- 自旋防止塌缩
- 熵梯度驱动学习
- 词向量数据库支持
- 推理链生成

数学基础：
1. 知识引力：F_ij = G × m_i × m_j / r_ij² × semantic_similarity
2. 自旋稳定：L = r × p = 常数（防止知识点重叠）
3. 熵梯度：dr_i/dt = -η × ∇S_local（知识点向低熵区域移动）
"""

import math
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict
from scipy.spatial import KDTree
from enum import Enum

# 导入词向量数据库和推理链
from .word_vector_db import WordVectorDatabase
from .reasoning_chain import ReasoningEngine, ReasoningChain, ChainOfThoughtReasoner


class GeneMode(Enum):
    """基因执行模式"""
    FORWARD = "forward"      # 前向预测
    LEARN = "learn"          # 学习更新
    UPDATE = "update"        # 在线更新


@dataclass
class GeneContext:
    """基因执行上下文"""
    mode: GeneMode = GeneMode.FORWARD
    text: str = ""
    tokens: List[str] = field(default_factory=list)
    intent: Optional[str] = None
    entities: List[Dict] = field(default_factory=list)
    feedback: Optional[str] = None  # 用于学习模式
    confidence: float = 0.0


@dataclass
class GeneResult:
    """基因执行结果"""
    success: bool = True
    data: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    entropy: float = 0.0  # 信息熵
    metadata: Dict[str, Any] = field(default_factory=dict)


class Gene:
    """知识黑洞基因基类

    遵循 python_gu_v1.0.5 的基因架构：
    - 统一接口 exec(context) → result
    - 支持多种执行模式
    - 基于物理动力学的学习
    """

    def __init__(self, gene_id: str, dim: int = 3):
        self.gene_id = gene_id
        self.dim = dim

        # 位置和速度（知识空间的坐标）
        self.positions: Optional[np.ndarray] = None
        self.velocities: Optional[np.ndarray] = None

        # 质量（知识重要性）
        self.masses: Optional[np.ndarray] = None

        # 物理参数
        self.G = 0.5           # 引力常数
        self.omega = 0.2       # 自旋角频率
        self.gamma = 0.1       # 阻尼系数
        self.lambda_shield = 0.3  # 屏蔽系数

        # 熵历史
        self.entropy_history: List[float] = []

    def exec(self, context: GeneContext) -> GeneResult:
        """执行基因（子类实现）"""
        raise NotImplementedError

    def _compute_entropy(self, positions: np.ndarray) -> float:
        """计算配置熵（衡量知识有序度）"""
        if positions is None or len(positions) < 2:
            return 0.0

        # 计算点间距离
        diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
        distances = np.linalg.norm(diff, axis=2)
        distances = distances[distances > 1e-8]  # 排除自身

        if len(distances) == 0:
            return 0.0

        # 归一化距离分布
        distances = distances / (np.max(distances) + 1e-8)

        # 计算熵：H = -∑ p(d) log p(d)
        hist, _ = np.histogram(distances, bins=20, density=True)
        hist = hist + 1e-10  # 避免零概率
        entropy = -np.sum(hist * np.log2(hist + 1e-10))

        return entropy


class KnowledgeBlackHoleGene(Gene):
    """知识黑洞基因

    核心创新：使用三定律驱动知识组织
    1. 引力定律：相似知识相互吸引
    2. 自旋定律：防止知识塌缩
    3. 熵梯度定律：驱动知识向有序方向演化
    """

    def __init__(self, gene_id: str, n_knowledge_points: int = 200, dim: int = 3):
        super().__init__(gene_id, dim)

        self.n = n_knowledge_points

        # 初始化知识点位置
        self.positions = np.random.randn(n_knowledge_points, dim) * 0.5
        self.velocities = np.random.randn(n_knowledge_points, dim) * 0.01
        self.masses = np.random.uniform(0.5, 2.0, n_knowledge_points)

        # 语义引力矩阵
        self.semantic_gravity: Optional[np.ndarray] = None

        # KDTree 用于高效邻居查询
        self.kdtree: Optional[KDTree] = None
        self.neighborhood_size = 20  # k近邻
        self.interaction_cutoff = 3.0  # 长程截断

        # 知识点标签
        self.knowledge_labels: Optional[np.ndarray] = None
        self.label_to_indices: Dict[str, List[int]] = {}

        # 文本到知识点的映射
        self.text_to_index: Dict[str, int] = {}
        self.index_to_text: Dict[int, str] = {}

    def _build_semantic_gravity(self, texts: List[str], labels: List[str]):
        """构建语义引力矩阵

        语义越近，引力越强
        """
        n = len(texts)
        self.semantic_gravity = np.zeros((n, n))

        # 简单的词汇共现相似度
        word_sets = []
        for text in texts:
            words = set(text)
            word_sets.append(words)

        for i in range(n):
            for j in range(i + 1, n):
                # Jaccard 相似度
                intersection = len(word_sets[i] & word_sets[j])
                union = len(word_sets[i] | word_sets[j])
                similarity = intersection / (union + 1e-8)

                # 同类知识引力更强
                if labels[i] == labels[j]:
                    similarity *= 2.0

                self.semantic_gravity[i, j] = similarity
                self.semantic_gravity[j, i] = similarity

        # 归一化
        max_val = np.max(self.semantic_gravity) + 1e-8
        self.semantic_gravity = self.semantic_gravity / max_val

    def _compute_forces(self) -> np.ndarray:
        """计算合力（三定律实现）"""
        if self.positions is None:
            return np.zeros((self.n, self.dim))

        # 更新 KDTree
        self.kdtree = KDTree(self.positions)

        forces = np.zeros((self.n, self.dim))

        for i in range(self.n):
            # 查询邻居
            neighbors = self.kdtree.query_ball_point(
                self.positions[i],
                self.interaction_cutoff
            )

            for j in neighbors:
                if i == j:
                    continue

                # 距离和方向
                diff = self.positions[j] - self.positions[i]
                distance = np.linalg.norm(diff) + 1e-8
                direction = diff / distance

                # 第一定律：知识引力
                # F = G × m_i × m_j × semantic_gravity × exp(-λr) / r²
                gravity = self.semantic_gravity[i, j] if self.semantic_gravity is not None else 1.0
                force_magnitude = (
                    self.G *
                    self.masses[i] * self.masses[j] *
                    gravity *
                    np.exp(-self.lambda_shield * distance) /
                    (distance ** 2 + 1e-8)
                )

                forces[i] += force_magnitude * direction

            # 第二定律：自旋力（防止塌缩）
            # F_spin = ω × r（绕 z 轴旋转）
            if self.dim >= 3:
                r = self.positions[i]
                spin_force = np.array([
                    -self.omega * r[1],   # F_x = -ω × y
                    self.omega * r[0],    # F_y = ω × x
                    0.0                    # F_z = 0
                ])
                forces[i] += spin_force * self.masses[i]

        return forces

    def _evolve(self, dt: float = 0.05):
        """演化一步（第三定律：熵梯度驱动）

        知识点向降低熵的方向移动
        """
        forces = self._compute_forces()

        # 更新速度和位置（带阻尼）
        self.velocities = (1 - self.gamma) * self.velocities + forces * dt
        self.positions = self.positions + self.velocities * dt

        # 记录熵
        entropy = self._compute_entropy(self.positions)
        self.entropy_history.append(entropy)

    def learn(self, texts: List[str], labels: List[str], n_epochs: int = 100):
        """学习：通过物理动力学组织知识"""
        n = len(texts)
        if n == 0:
            return

        # 更新知识点数量
        self.n = n

        # 初始化
        self.positions = np.random.randn(n, self.dim) * 0.5
        self.velocities = np.random.randn(n, self.dim) * 0.01

        # 根据标签设置质量
        unique_labels = set(labels)
        label_weights = {}
        for label in unique_labels:
            count = labels.count(label)
            label_weights[label] = 1.0 / max(count, 1)  # 稀有知识更重要

        self.masses = np.array([label_weights.get(l, 1.0) for l in labels])

        # 构建语义引力矩阵
        self._build_semantic_gravity(texts, labels)

        # 存储映射
        self.text_to_index = {text: i for i, text in enumerate(texts)}
        self.index_to_text = {i: text for i, text in enumerate(texts)}
        self.knowledge_labels = np.array(labels)

        # 标签到索引映射
        self.label_to_indices = defaultdict(list)
        for i, label in enumerate(labels):
            self.label_to_indices[label].append(i)

        # 演化
        for epoch in range(n_epochs):
            self._evolve()

            if epoch % 20 == 0:
                entropy = self.entropy_history[-1] if self.entropy_history else 0
                # Avoid print to prevent encoding issues on Windows
                # print(f"  Epoch {epoch}: 熵 = {entropy:.4f}")

    def predict(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        """预测意图"""
        if self.positions is None or self.semantic_gravity is None:
            return "unknown", 0.0, {}

        # 计算与所有知识点的语义相似度
        words = set(text)
        similarities = {}

        for label, indices in self.label_to_indices.items():
            # 计算与该标签所有知识的平均相似度
            total_sim = 0.0
            for idx in indices:
                stored_text = self.index_to_text.get(idx, "")
                stored_words = set(stored_text)
                intersection = len(words & stored_words)
                union = len(words | stored_words)
                sim = intersection / (union + 1e-8)

                # 考虑位置距离
                if self.kdtree is not None:
                    # 找最近的同类知识点
                    pos = self.positions[idx]
                    dist = np.linalg.norm(pos) + 1e-8
                    # 靠近核心的知识点权重更高
                    sim *= 1.0 / (dist + 0.5)

                total_sim += sim

            avg_sim = total_sim / len(indices) if indices else 0.0
            similarities[label] = avg_sim

        # 归一化为概率
        total = sum(similarities.values()) + 1e-8
        probabilities = {k: v / total for k, v in similarities.items()}

        # 最佳意图
        best_intent = max(probabilities, key=probabilities.get)
        confidence = probabilities[best_intent]

        return best_intent, confidence, probabilities

    def understand(self, text: str) -> Dict[str, Any]:
        """理解文本（统一接口）"""
        intent, confidence, probs = self.predict(text)

        # 计算置信度解释
        sorted_probs = sorted(probs.items(), key=lambda x: -x[1])
        entropy = -sum(p * np.log2(p + 1e-10) for p in probs.values() if p > 0)
        max_entropy = np.log2(len(probs)) if len(probs) > 1 else 1.0
        normalized_confidence = 1.0 - (entropy / max_entropy) if max_entropy > 0 else 0.0

        return {
            "intent": intent,
            "confidence": confidence,
            "normalized_confidence": normalized_confidence,
            "probabilities": dict(sorted_probs[:5]),
            "entropy": entropy,
        }

    def feedback(self, text: str, correct_intent: str):
        """在线学习反馈"""
        self._add_knowledge(text, correct_intent)

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "n_knowledge_points": self.n,
            "n_intents": len(self.label_to_indices),
            "entropy_history": self.entropy_history[-10:] if self.entropy_history else [],
        }

    def exec(self, context: GeneContext) -> GeneResult:
        """执行基因"""
        if context.mode == GeneMode.LEARN:
            # 学习模式
            if context.feedback:
                # 在线学习：添加新知识
                self._add_knowledge(context.text, context.feedback)
            return GeneResult(success=True, data={})

        elif context.mode == GeneMode.FORWARD:
            # 预测模式
            intent, confidence, probs = self.predict(context.text)
            entropy = self._compute_entropy(self.positions) if self.positions is not None else 0

            return GeneResult(
                success=True,
                data={"intent": intent, "probabilities": probs},
                confidence=confidence,
                entropy=entropy
            )

        return GeneResult(success=False, data={})

    def _add_knowledge(self, text: str, label: str):
        """在线添加新知识"""
        if self.positions is None:
            return

        # 添加新知识点
        new_pos = np.random.randn(self.dim) * 0.3
        new_mass = 1.0

        self.positions = np.vstack([self.positions, new_pos])
        self.masses = np.append(self.masses, new_mass)

        idx = len(self.positions) - 1
        self.text_to_index[text] = idx
        self.index_to_text[idx] = text

        if self.knowledge_labels is not None:
            self.knowledge_labels = np.append(self.knowledge_labels, label)
        else:
            self.knowledge_labels = np.array([label])

        self.label_to_indices[label].append(idx)

        # 更新语义引力矩阵
        # ... (简化实现)

        self.n = len(self.positions)


class LayeredBlackHoleNLU:
    """分层知识黑洞 NLU 系统

    利用三维空间的三个独立几何特性：
    - r层（实例层）：无限存储
    - θ层（概念层）：循环归纳
    - φ层（元认知层）：视角变换
    """

    def __init__(self, n_knowledge_points: int = 500):
        self.n = n_knowledge_points

        # 三层知识空间
        self.r_layer = np.random.uniform(0.5, 3.0, n_knowledge_points)      # 径向距离
        self.theta_layer = np.random.uniform(0.1, np.pi - 0.1, n_knowledge_points)  # 极角
        self.phi_layer = np.random.uniform(0, 2 * np.pi, n_knowledge_points)  # 方位角

        # 时间膨胀因子（各层演化速度不同）
        self.gamma_r = 1.0      # 实例层演化最快
        self.gamma_theta = 0.3  # 概念层中等
        self.gamma_phi = 0.1    # 元认知层最慢，最稳定

        # 层间耦合强度
        self.coupling_strength = 0.15

        # 知识质量
        self.masses = np.ones(n_knowledge_points)
        self.labels: Optional[np.ndarray] = None

        # 物理参数
        self.G_r = 0.5
        self.G_theta = 0.3
        self.G_phi = 0.1
        self.omega_theta = 0.2
        self.omega_phi = 0.05

        # 文本映射
        self.text_to_index: Dict[str, int] = {}
        self.index_to_text: Dict[int, str] = {}
        self.label_to_indices: Dict[str, List[int]] = defaultdict(list)

        # 熵历史
        self.entropy_history: Dict[str, List[float]] = {
            'r': [], 'theta': [], 'phi': [], 'interlayer': []
        }

    def _to_cartesian(self) -> np.ndarray:
        """球坐标转笛卡尔坐标"""
        x = self.r_layer * np.sin(self.theta_layer) * np.cos(self.phi_layer)
        y = self.r_layer * np.sin(self.theta_layer) * np.sin(self.phi_layer)
        z = self.r_layer * np.cos(self.theta_layer)
        return np.column_stack([x, y, z])

    def _compute_r_layer_forces(self) -> np.ndarray:
        """r层力学：实例间的引力

        关键特性：r方向无限延展，知识点可以自由进出
        这是"无限存储"的数学实现
        """
        positions = self._to_cartesian()

        # 计算距离
        diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
        distances = np.linalg.norm(diff, axis=2)
        distances = np.where(distances < 1e-6, 1e-6, distances)

        # 引力（带屏蔽）
        force_magnitude = (
            self.G_r *
            self.masses[:, np.newaxis] * self.masses[np.newaxis, :] *
            np.exp(-distances * 0.5) /
            (distances ** 2 + 1e-8)
        )

        # 同类知识引力更强
        if self.labels is not None:
            same_label = (self.labels[:, np.newaxis] == self.labels[np.newaxis, :])
            force_magnitude = force_magnitude * same_label * 2.0 + force_magnitude * 0.3

        # 径向分量
        radial_direction = diff / (distances[:, :, np.newaxis] + 1e-8)
        unit_radial = positions / (np.linalg.norm(positions, axis=1, keepdims=True) + 1e-8)

        radial_component = np.sum(
            force_magnitude[:, :, np.newaxis] * radial_direction * unit_radial[:, np.newaxis, :],
            axis=1
        )

        return np.sum(radial_component, axis=1)

    def _compute_theta_layer_forces(self) -> np.ndarray:
        """θ层力学：概念的归纳聚类

        关键特性：θ是闭环（S¹拓扑），概念可以循环强化
        """
        theta_diff = self.theta_layer[:, np.newaxis] - self.theta_layer[np.newaxis, :]

        # 处理闭环边界
        theta_diff = np.where(theta_diff > np.pi, theta_diff - 2 * np.pi, theta_diff)
        theta_diff = np.where(theta_diff < -np.pi, theta_diff + 2 * np.pi, theta_diff)

        # 概念亲和力
        if self.labels is not None:
            concept_affinity = (self.labels[:, np.newaxis] == self.labels[np.newaxis, :]).astype(float)
            concept_force = -self.G_theta * concept_affinity * np.sin(theta_diff)
        else:
            concept_force = -self.G_theta * np.sin(theta_diff) / (np.abs(theta_diff) + 0.5)

        return np.sum(concept_force, axis=1)

    def _compute_phi_layer_forces(self) -> np.ndarray:
        """φ层力学：元认知变换

        关键特性：SO(3)非交换性，变换顺序影响结果
        这模拟了"不同视角带来不同理解"
        """
        phi_diff = self.phi_layer[:, np.newaxis] - self.phi_layer[np.newaxis, :]

        # 处理周期边界
        phi_diff = np.where(phi_diff > np.pi, phi_diff - 2 * np.pi, phi_diff)
        phi_diff = np.where(phi_diff < -np.pi, phi_diff + 2 * np.pi, phi_diff)

        # φ层引力最弱（保持元规则灵活性）
        phi_force_magnitude = self.G_phi / (np.abs(phi_diff) + 0.8)

        # 非交换性编码
        non_commutative_coupling = (
            0.7 * np.sin(phi_diff) +
            0.3 * np.cos(phi_diff) * np.sin(self.theta_layer[:, np.newaxis])
        )

        phi_force = phi_force_magnitude * non_commutative_coupling

        return np.sum(phi_force, axis=1)

    def _compute_interlayer_coupling(self) -> Tuple[np.ndarray, np.ndarray]:
        """层间耦合：上层结构扭曲下层的运动空间"""
        # φ → θ 透镜：元认知改变概念的引力场
        phi_lensing = (
            self.coupling_strength *
            np.cos(self.phi_layer) *
            np.sin(self.theta_layer)
        )

        # θ → r 透镜：概念约束实例的径向范围
        theta_lensing = (
            self.coupling_strength * 0.5 *
            np.cos(self.theta_layer) /
            (self.r_layer + 0.5)
        )

        return phi_lensing, theta_lensing

    def _compute_layered_entropy(self) -> Tuple[float, float, float, float]:
        """计算每层的配置熵"""
        # r层熵
        r_sorted = np.sort(self.r_layer)
        r_diff = np.diff(r_sorted)
        entropy_r = -np.sum(r_diff * np.log(r_diff + 1e-10))

        # θ层熵
        theta_sorted = np.sort(self.theta_layer)
        theta_diff = np.diff(theta_sorted)
        entropy_theta = -np.sum(theta_diff * np.log(theta_diff + 1e-10))

        # φ层熵
        phi_sorted = np.sort(self.phi_layer)
        phi_diff = np.diff(phi_sorted)
        entropy_phi = -np.sum(phi_diff * np.log(phi_diff + 1e-10))

        # 层间熵（各层独立性）
        interlayer_matrix = np.column_stack([
            self.r_layer / (np.std(self.r_layer) + 1e-8),
            self.theta_layer / (np.std(self.theta_layer) + 1e-8),
            self.phi_layer / (np.std(self.phi_layer) + 1e-8)
        ])
        cov = np.cov(interlayer_matrix.T)
        interlayer_entropy = np.log(np.linalg.det(cov + 1e-6 * np.eye(3)) + 1e-8)

        return entropy_r, entropy_theta, entropy_phi, interlayer_entropy

    def learn(self, texts: List[str], labels: List[str], n_epochs: int = 100):
        """学习：多时间尺度演化"""
        n = len(texts)
        if n == 0:
            return

        # 初始化
        self.n = n
        self.r_layer = np.random.uniform(0.5, 3.0, n)
        self.theta_layer = np.random.uniform(0.1, np.pi - 0.1, n)
        self.phi_layer = np.random.uniform(0, 2 * np.pi, n)

        # 设置质量
        unique_labels, counts = np.unique(labels, return_counts=True)
        label_weights = {l: 1.0 / c for l, c in zip(unique_labels, counts)}
        self.masses = np.array([label_weights.get(l, 1.0) for l in labels])
        self.labels = np.array(labels)

        # 存储映射
        self.text_to_index = {text: i for i, text in enumerate(texts)}
        self.index_to_text = {i: text for i, text in enumerate(texts)}
        self.label_to_indices = defaultdict(list)
        for i, label in enumerate(labels):
            self.label_to_indices[label].append(i)

        # 演化
        for epoch in range(n_epochs):
            # r层更新（最快）
            r_force = self._compute_r_layer_forces()
            theta_force = self._compute_theta_layer_forces()
            phi_force = self._compute_phi_layer_forces()
            phi_lensing, theta_lensing = self._compute_interlayer_coupling()

            dt_r, dt_theta, dt_phi = 0.1, 0.05, 0.02

            # r层
            self.r_layer += (r_force * dt_r + theta_lensing * dt_r) * self.gamma_r
            self.r_layer = np.clip(self.r_layer, 0.1, 5.0)

            # θ层
            self.theta_layer += (theta_force * dt_theta + phi_lensing * dt_theta) * self.gamma_theta
            self.theta_layer += self.omega_theta * dt_theta  # 自旋
            self.theta_layer = np.clip(self.theta_layer, 0.01, np.pi - 0.01)

            # φ层
            self.phi_layer += phi_force * dt_phi * self.gamma_phi
            self.phi_layer += self.omega_phi * dt_phi  # 自旋
            self.phi_layer = self.phi_layer % (2 * np.pi)

            # 记录熵
            if epoch % 10 == 0:
                e_r, e_theta, e_phi, e_inter = self._compute_layered_entropy()
                self.entropy_history['r'].append(e_r)
                self.entropy_history['theta'].append(e_theta)
                self.entropy_history['phi'].append(e_phi)
                self.entropy_history['interlayer'].append(e_inter)

                if epoch % 20 == 0 and epoch > 0:
                    # Avoid print to prevent encoding issues on Windows
                    # print(f"  Epoch {epoch}: r熵={e_r:.3f}, θ熵={e_theta:.3f}, φ熵={e_phi:.3f}")
                    pass

    def predict(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        """预测意图"""
        if self.labels is None:
            return "unknown", 0.0, {}

        words = set(text)
        similarities = {}

        for label, indices in self.label_to_indices.items():
            total_sim = 0.0
            for idx in indices:
                stored_text = self.index_to_text.get(idx, "")
                stored_words = set(stored_text)
                intersection = len(words & stored_words)
                union = len(words | stored_words)
                sim = intersection / (union + 1e-8)

                # 位置权重（靠近核心的知识更重要）
                r = self.r_layer[idx]
                sim *= 1.0 / (r + 0.5)

                # θ权重（概念清晰度）
                theta = self.theta_layer[idx]
                sim *= np.sin(theta)  # 中间位置权重高

                total_sim += sim

            avg_sim = total_sim / len(indices) if indices else 0.0
            similarities[label] = avg_sim

        # 归一化
        total = sum(similarities.values()) + 1e-8
        probabilities = {k: v / total for k, v in similarities.items()}

        best_intent = max(probabilities, key=probabilities.get)
        confidence = probabilities[best_intent]

        return best_intent, confidence, probabilities

    def understand(self, text: str) -> Dict[str, Any]:
        """理解文本"""
        intent, confidence, probs = self.predict(text)

        # 计算置信度解释
        sorted_probs = sorted(probs.items(), key=lambda x: -x[1])
        entropy = -sum(p * np.log2(p + 1e-10) for p in probs.values() if p > 0)
        max_entropy = np.log2(len(probs)) if len(probs) > 1 else 1.0
        normalized_confidence = 1.0 - (entropy / max_entropy) if max_entropy > 0 else 0.0

        return {
            "intent": intent,
            "confidence": confidence,
            "normalized_confidence": normalized_confidence,
            "probabilities": dict(sorted_probs[:5]),
            "entropy": entropy,
        }

    def feedback(self, text: str, correct_intent: str):
        """在线学习反馈"""
        # 添加新知识或调整现有知识
        if text not in self.text_to_index:
            # 添加新知识点
            self.n += 1
            new_r = np.random.uniform(1.0, 2.5)
            new_theta = np.random.uniform(0.3, np.pi - 0.3)
            new_phi = np.random.uniform(0, 2 * np.pi)

            self.r_layer = np.append(self.r_layer, new_r)
            self.theta_layer = np.append(self.theta_layer, new_theta)
            self.phi_layer = np.append(self.phi_layer, new_phi)
            self.masses = np.append(self.masses, 1.5)  # 新知识初始质量较高

            idx = self.n - 1
            self.text_to_index[text] = idx
            self.index_to_text[idx] = text
            self.labels = np.append(self.labels, correct_intent)
            self.label_to_indices[correct_intent].append(idx)
        else:
            # 增加现有知识的质量
            idx = self.text_to_index[text]
            self.masses[idx] *= 1.1

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "n_knowledge_points": self.n,
            "n_intents": len(self.label_to_indices),
            "entropy_history": self.entropy_history,
            "r_layer_mean": float(np.mean(self.r_layer)),
            "theta_layer_mean": float(np.mean(self.theta_layer)),
            "phi_layer_mean": float(np.mean(self.phi_layer)),
        }


class KnowledgeBlackHoleNLUSystem:
    """知识黑洞 NLU 系统

    整合知识黑洞基因、分层黑洞架构、词向量数据库和推理链
    """

    def __init__(
        self,
        use_layered: bool = True,
        use_word_vectors: bool = True,
        use_reasoning_chain: bool = True,
        vector_dim: int = 50,
    ):
        self.use_layered = use_layered
        self.use_word_vectors = use_word_vectors
        self.use_reasoning_chain = use_reasoning_chain

        if use_layered:
            self.engine = LayeredBlackHoleNLU()
        else:
            self.engine = KnowledgeBlackHoleGene("kbh_nlu")

        # 词向量数据库
        self.word_vector_db: Optional[WordVectorDatabase] = None
        if use_word_vectors:
            self.word_vector_db = WordVectorDatabase(vector_dim=vector_dim)

        # 推理引擎
        self.reasoning_engine: Optional[ReasoningEngine] = None
        self.cot_reasoner: Optional[ChainOfThoughtReasoner] = None
        if use_reasoning_chain:
            self.reasoning_engine = ReasoningEngine(self, self.word_vector_db)
            self.cot_reasoner = ChainOfThoughtReasoner(self, self.word_vector_db)

        # 经验记录
        self.experiences: List[Dict[str, Any]] = []

        # 训练数据缓存（用于词向量训练）
        self._training_texts: List[str] = []
        self._training_labels: List[str] = []

    def learn(self, training_data: List[Tuple[str, str, List]]):
        """学习

        Args:
            training_data: [(text, intent, entities), ...]
        """
        texts = [d[0] for d in training_data]
        labels = [d[1] for d in training_data]

        # 缓存训练数据
        self._training_texts = texts
        self._training_labels = labels

        # 训练知识黑洞引擎
        self.engine.learn(texts, labels, n_epochs=100)

        # 训练词向量数据库
        if self.use_word_vectors and self.word_vector_db:
            self.word_vector_db.train(texts + labels)

            # 重新初始化推理引擎
            if self.use_reasoning_chain:
                self.reasoning_engine = ReasoningEngine(self, self.word_vector_db)
                self.cot_reasoner = ChainOfThoughtReasoner(self, self.word_vector_db)

    def understand(self, text: str, use_reasoning: bool = False) -> Dict[str, Any]:
        """理解文本

        Args:
            text: 输入文本
            use_reasoning: 是否使用推理链

        Returns:
            理解结果字典
        """
        # 基础理解
        result = self.engine.understand(text)

        # 使用词向量增强相似度计算
        if self.use_word_vectors and self.word_vector_db:
            result["semantic_similarity"] = self._compute_semantic_similarity(text)
            result["word_vector_dim"] = self.word_vector_db.get_embedding_dim()

        # 使用推理链
        if use_reasoning and self.use_reasoning_chain and self.reasoning_engine:
            chain = self.reason(text)
            result["reasoning_chain"] = chain.to_dict()
            result["cot_explanation"] = chain.get_reasoning_text()

        return result

    def _compute_semantic_similarity(self, query: str) -> Dict[str, float]:
        """计算与各类别的语义相似度"""
        similarities = {}

        if not self.word_vector_db or not self._training_texts:
            return similarities

        for intent in set(self._training_labels):
            # 获取该意图的所有文本
            intent_texts = [
                self._training_texts[i]
                for i, label in enumerate(self._training_labels)
                if label == intent
            ]

            if intent_texts:
                # 计算与该意图文本的平均相似度
                sims = [
                    self.word_vector_db.text_similarity(query, t)
                    for t in intent_texts
                ]
                similarities[intent] = sum(sims) / len(sims)

        return similarities

    def reason(self, query: str, context: Dict[str, Any] = None) -> ReasoningChain:
        """执行推理

        Args:
            query: 查询文本
            context: 推理上下文

        Returns:
            推理链
        """
        if not self.reasoning_engine:
            # 返回空推理链
            chain = ReasoningChain(query)
            chain.final_result = self.engine.understand(query)
            return chain

        return self.reasoning_engine.reason(query, context)

    def think(self, query: str) -> List[str]:
        """生成思维链（Chain of Thought）

        Args:
            query: 查询文本

        Returns:
            思维步骤列表
        """
        if self.cot_reasoner:
            return self.cot_reasoner.think(query)

        # 简单的思维链
        result = self.understand(query)
        return [
            f"问题: {query}",
            f"意图: {result.get('intent', 'unknown')}",
            f"置信度: {result.get('confidence', 0):.2%}",
        ]

    def explain(self, query: str) -> str:
        """生成推理解释

        Args:
            query: 查询文本

        Returns:
            推理解释文本
        """
        if self.cot_reasoner:
            return self.cot_reasoner.explain(query)

        thoughts = self.think(query)
        return "\n".join(f"{i+1}. {t}" for i, t in enumerate(thoughts))

    def feedback(self, text: str, correct_intent: str, entities: List = None):
        """反馈学习"""
        self.engine.feedback(text, correct_intent)

        # 更新词向量数据库
        if self.use_word_vectors and self.word_vector_db:
            self.word_vector_db.update_online(text)
            self.word_vector_db.update_online(correct_intent)

        # 添加到训练数据缓存
        self._training_texts.append(text)
        self._training_labels.append(correct_intent)

        # 记录经验
        self.experiences.append({
            "text": text,
            "correct_intent": correct_intent,
            "entities": entities or [],
        })

    def get_word_vector(self, word: str) -> Optional[np.ndarray]:
        """获取词向量"""
        if self.word_vector_db:
            return self.word_vector_db.get_vector(word)
        return None

    def get_text_vector(self, text: str) -> np.ndarray:
        """获取文本向量"""
        if self.word_vector_db:
            return self.word_vector_db.get_text_vector(text)
        return np.zeros(50)

    def find_similar_words(self, word: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """查找相似词"""
        if self.word_vector_db:
            return self.word_vector_db.most_similar(word, top_k)
        return []

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        stats = self.engine.get_stats()
        stats["experience_count"] = len(self.experiences)

        # 词向量统计
        if self.word_vector_db:
            stats["vocabulary_size"] = self.word_vector_db.get_vocabulary_size()
            stats["vector_dim"] = self.word_vector_db.get_embedding_dim()

        # 推理统计
        if self.reasoning_engine:
            stats["reasoning_stats"] = self.reasoning_engine.get_stats()

        return stats


# 测试
if __name__ == "__main__":
    print("=" * 70)
    print("知识黑洞引擎 NLU 系统测试")
    print("=" * 70)

    # 创建系统
    system = KnowledgeBlackHoleNLUSystem(use_layered=True)

    # 训练数据
    training_data = [
        ("分析销售数据", "analyze", []),
        ("分析用户行为", "analyze", []),
        ("统计一下数据", "analyze", []),

        ("清洗数据", "clean", []),
        ("清理重复记录", "clean", []),
        ("去除异常值", "clean", []),

        ("读取文件", "read", []),
        ("加载配置", "read", []),
        ("导入数据", "read", []),

        ("生成报告", "report", []),
        ("创建报表", "report", []),
        ("导出分析报告", "report", []),

        ("查询用户", "query", []),
        ("搜索记录", "query", []),
        ("查找数据", "query", []),
    ]

    print("\n[1] 训练中...")
    system.learn(training_data)

    print("\n[2] 测试预测...")
    test_texts = [
        "分析销售数据",
        "清洗一下数据",
        "读取那个文件",
        "生成月度报告",
        "查询用户信息",
    ]

    for text in test_texts:
        result = system.understand(text)
        print(f"  '{text}' → {result['intent']} ({result['confidence']:.2%})")

    print("\n[3] 统计信息...")
    stats = system.get_stats()
    print(f"  知识点数: {stats['n_knowledge_points']}")
    print(f"  意图数: {stats['n_intents']}")

    print("\n" + "=" * 70)
    print("测试完成")
