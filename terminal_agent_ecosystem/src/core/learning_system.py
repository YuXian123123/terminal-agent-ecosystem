"""智能体经验学习和反思系统

每个智能体都具备：
1. 经验学习：从处理过的任务中学习
2. 模式记忆：记住成功的处理模式
3. 反思机制：分析失败原因并改进
4. 持续进化：不断优化处理策略
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field, asdict
from pathlib import Path
import hashlib


@dataclass
class Experience:
    """经验记录"""
    experience_id: str
    timestamp: str
    task_type: str
    input_pattern: Dict[str, Any]
    action_taken: str
    result: str  # "success", "failure", "partial"
    confidence: float
    lessons_learned: List[str] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    feedback: Optional[str] = None
    improvement_suggestions: List[str] = field(default_factory=list)


@dataclass
class Reflection:
    """反思记录"""
    reflection_id: str
    timestamp: str
    experience_ids: List[str]
    analysis: str
    patterns_identified: List[str]
    root_cause: Optional[str] = None
    solution_proposed: Optional[str] = None
    validation_status: str = "pending"  # pending, validated, rejected


class ExperienceMemory:
    """经验记忆系统"""

    def __init__(self, memory_path: str = "experiences"):
        self.memory_path = Path(memory_path)
        self.memory_path.mkdir(parents=True, exist_ok=True)

        self.experiences: Dict[str, Experience] = {}
        self.reflections: Dict[str, Reflection] = {}

        # 加载已有经验
        self._load_memories()

    def _load_memories(self):
        """加载已有经验"""
        experiences_file = self.memory_path / "experiences.json"
        reflections_file = self.memory_path / "reflections.json"

        if experiences_file.exists():
            with open(experiences_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.experiences = {
                    k: Experience(**v) for k, v in data.items()
                }

        if reflections_file.exists():
            with open(reflections_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.reflections = {
                    k: Reflection(**v) for k, v in data.items()
                }

    def _save_memories(self):
        """保存经验到文件"""
        experiences_file = self.memory_path / "experiences.json"
        reflections_file = self.memory_path / "reflections.json"

        with open(experiences_file, 'w', encoding='utf-8') as f:
            json.dump(
                {k: asdict(v) for k, v in self.experiences.items()},
                f,
                ensure_ascii=False,
                indent=2
            )

        with open(reflections_file, 'w', encoding='utf-8') as f:
            json.dump(
                {k: asdict(v) for k, v in self.reflections.items()},
                f,
                ensure_ascii=False,
                indent=2
            )

    def record_experience(self, experience: Experience):
        """记录新经验"""
        self.experiences[experience.experience_id] = experience
        self._save_memories()

    def record_reflection(self, reflection: Reflection):
        """记录反思"""
        self.reflections[reflection.reflection_id] = reflection
        self._save_memories()

    def find_similar_experiences(
        self,
        task_type: str,
        input_pattern: Dict[str, Any],
        limit: int = 5
    ) -> List[Experience]:
        """查找相似的经验"""
        similar = []

        for exp in self.experiences.values():
            if exp.task_type != task_type:
                continue

            # 计算相似度
            similarity = self._calculate_similarity(
                input_pattern,
                exp.input_pattern
            )

            if similarity > 0.5:  # 相似度阈值
                similar.append((similarity, exp))

        # 按相似度排序
        similar.sort(key=lambda x: x[0], reverse=True)

        return [exp for _, exp in similar[:limit]]

    def _calculate_similarity(
        self,
        pattern1: Dict[str, Any],
        pattern2: Dict[str, Any]
    ) -> float:
        """计算两个模式的相似度"""
        # 简化版：基于键的重叠
        keys1 = set(pattern1.keys())
        keys2 = set(pattern2.keys())

        if not keys1 and not keys2:
            return 1.0

        if not keys1 or not keys2:
            return 0.0

        intersection = len(keys1 & keys2)
        union = len(keys1 | keys2)

        return intersection / union if union > 0 else 0.0

    def get_successful_patterns(self, task_type: str) -> List[Dict[str, Any]]:
        """获取成功的模式"""
        patterns = []

        for exp in self.experiences.values():
            if exp.task_type == task_type and exp.result == "success":
                patterns.append({
                    "pattern": exp.input_pattern,
                    "action": exp.action_taken,
                    "confidence": exp.confidence
                })

        return patterns

    def get_failure_patterns(self, task_type: str) -> List[Dict[str, Any]]:
        """获取失败的模式"""
        patterns = []

        for exp in self.experiences.values():
            if exp.task_type == task_type and exp.result == "failure":
                patterns.append({
                    "pattern": exp.input_pattern,
                    "action": exp.action_taken,
                    "lessons": exp.lessons_learned
                })

        return patterns


class ReflectionEngine:
    """反思引擎"""

    def __init__(self, memory: ExperienceMemory):
        self.memory = memory

    def reflect_on_experience(self, experience: Experience) -> Reflection:
        """对单个经验进行反思"""
        # 分析成功或失败的原因
        analysis = self._analyze_experience(experience)

        # 识别模式
        patterns = self._identify_patterns(experience)

        # 找出根本原因（如果失败）
        root_cause = None
        if experience.result == "failure":
            root_cause = self._find_root_cause(experience)

        # 提出改进方案
        solution = self._propose_solution(experience, root_cause)

        reflection = Reflection(
            reflection_id=self._generate_id(),
            timestamp=datetime.now().isoformat(),
            experience_ids=[experience.experience_id],
            analysis=analysis,
            patterns_identified=patterns,
            root_cause=root_cause,
            solution_proposed=solution
        )

        return reflection

    def reflect_on_batch(
        self,
        experiences: List[Experience]
    ) -> Reflection:
        """对一批经验进行批量反思"""
        # 统计成功率和失败模式
        success_count = sum(1 for e in experiences if e.result == "success")
        failure_count = sum(1 for e in experiences if e.result == "failure")

        # 分析共同模式
        analysis = self._analyze_batch_patterns(experiences)

        # 识别共同问题
        patterns = self._identify_common_patterns(experiences)

        # 提出系统性改进
        solution = self._propose_systemic_solution(experiences)

        reflection = Reflection(
            reflection_id=self._generate_id(),
            timestamp=datetime.now().isoformat(),
            experience_ids=[e.experience_id for e in experiences],
            analysis=analysis,
            patterns_identified=patterns,
            solution_proposed=solution
        )

        return reflection

    def _analyze_experience(self, experience: Experience) -> str:
        """分析经验"""
        if experience.result == "success":
            return f"成功处理 {experience.task_type} 任务，置信度 {experience.confidence:.2f}"
        else:
            return f"处理 {experience.task_type} 任务失败，原因：{experience.lessons_learned}"

    def _identify_patterns(self, experience: Experience) -> List[str]:
        """识别模式"""
        patterns = []

        # 识别输入模式
        if "data_type" in experience.input_pattern:
            patterns.append(f"数据类型: {experience.input_pattern['data_type']}")

        if "missing_ratio" in experience.input_pattern:
            ratio = experience.input_pattern["missing_ratio"]
            if ratio > 0.3:
                patterns.append(f"高缺失率: {ratio:.2%}")

        return patterns

    def _find_root_cause(self, experience: Experience) -> str:
        """找出根本原因"""
        # 基于经验教训推断根本原因
        if experience.lessons_learned:
            return experience.lessons_learned[0]

        return "未识别的根本原因"

    def _propose_solution(
        self,
        experience: Experience,
        root_cause: Optional[str]
    ) -> str:
        """提出解决方案"""
        if experience.result == "success":
            return "继续保持当前策略"

        solutions = []

        if root_cause:
            if "数据类型未知" in root_cause:
                solutions.append("增强模式学习能力，学习新数据类型的特征")
            elif "缺失值" in root_cause:
                solutions.append("改进缺失值填充策略，考虑使用预测模型")
            elif "异常值" in root_cause:
                solutions.append("优化异常值检测算法，调整阈值")

        if not solutions:
            solutions.append("需要人工介入分析和改进")

        return "; ".join(solutions)

    def _analyze_batch_patterns(self, experiences: List[Experience]) -> str:
        """分析批量模式"""
        total = len(experiences)
        success = sum(1 for e in experiences if e.result == "success")

        return f"批量分析: {total}个任务，成功{success}个，成功率{success/total:.2%}"

    def _identify_common_patterns(self, experiences: List[Experience]) -> List[str]:
        """识别共同模式"""
        patterns = []

        # 分析数据类型分布
        data_types = []
        for exp in experiences:
            if "data_type" in exp.input_pattern:
                data_types.append(exp.input_pattern["data_type"])

        if data_types:
            type_counts = {}
            for dt in data_types:
                type_counts[dt] = type_counts.get(dt, 0) + 1

            patterns.append(f"数据类型分布: {type_counts}")

        return patterns

    def _propose_systemic_solution(self, experiences: List[Experience]) -> str:
        """提出系统性解决方案"""
        success_rate = sum(1 for e in experiences if e.result == "success") / len(experiences)

        if success_rate < 0.7:
            return "成功率较低，建议重新审视核心算法和处理策略"
        elif success_rate < 0.9:
            return "成功率良好，建议优化边缘情况处理"
        else:
            return "成功率优秀，继续积累经验并保持"

    def _generate_id(self) -> str:
        """生成唯一ID"""
        import uuid
        return f"refl_{uuid.uuid4().hex[:8]}"


class LearningAgent:
    """具备学习能力的智能体基类"""

    def __init__(self, agent_id: str, memory_path: str = None):
        self.agent_id = agent_id

        # 经验记忆系统
        if memory_path is None:
            memory_path = f"experiences/{agent_id}"

        self.memory = ExperienceMemory(memory_path)
        self.reflection_engine = ReflectionEngine(self.memory)

        # 学习参数
        self.learning_rate = 0.1
        self.experience_threshold = 10  # 累积多少经验后开始反思
        self.confidence_threshold = 0.7

    def record_experience(
        self,
        task_type: str,
        input_pattern: Dict[str, Any],
        action_taken: str,
        result: str,
        confidence: float,
        lessons: List[str] = None,
        context: Dict[str, Any] = None
    ):
        """记录经验"""
        experience = Experience(
            experience_id=self._generate_experience_id(),
            timestamp=datetime.now().isoformat(),
            task_type=task_type,
            input_pattern=input_pattern,
            action_taken=action_taken,
            result=result,
            confidence=confidence,
            lessons_learned=lessons or [],
            context=context or {}
        )

        self.memory.record_experience(experience)

        # 检查是否需要反思
        self._check_and_reflect()

        return experience

    def learn_from_past(self, task_type: str, current_input: Dict[str, Any]) -> Dict[str, Any]:
        """从过去经验中学习"""
        # 查找相似经验
        similar_experiences = self.memory.find_similar_experiences(
            task_type,
            current_input
        )

        if not similar_experiences:
            return {"strategy": "default", "confidence": 0.0}

        # 分析成功经验
        successful = [e for e in similar_experiences if e.result == "success"]

        if successful:
            # 使用最成功的策略
            best = max(successful, key=lambda e: e.confidence)
            return {
                "strategy": best.action_taken,
                "confidence": best.confidence,
                "based_on": best.experience_id
            }

        # 如果没有成功经验，分析失败原因
        failures = [e for e in similar_experiences if e.result == "failure"]

        if failures:
            # 收集失败教训
            all_lessons = []
            for f in failures:
                all_lessons.extend(f.lessons_learned)

            return {
                "strategy": "avoid_past_failures",
                "lessons": all_lessons,
                "confidence": 0.5
            }

        return {"strategy": "default", "confidence": 0.0}

    def _check_and_reflect(self):
        """检查是否需要反思"""
        total_experiences = len(self.memory.experiences)

        # 每累积一定数量的经验，进行批量反思
        if total_experiences > 0 and total_experiences % self.experience_threshold == 0:
            recent_experiences = list(self.memory.experiences.values())[-self.experience_threshold:]

            reflection = self.reflection_engine.reflect_on_batch(recent_experiences)
            self.memory.record_reflection(reflection)

            print(f"[{self.agent_id}] 完成第{total_experiences//self.experience_threshold}次批量反思")

    def get_learning_stats(self) -> Dict[str, Any]:
        """获取学习统计信息"""
        experiences = list(self.memory.experiences.values())

        if not experiences:
            return {"total": 0, "success_rate": 0.0}

        total = len(experiences)
        successes = sum(1 for e in experiences if e.result == "success")

        return {
            "total": total,
            "successes": successes,
            "failures": total - successes,
            "success_rate": successes / total,
            "reflections": len(self.memory.reflections)
        }

    def _generate_experience_id(self) -> str:
        """生成经验ID"""
        import uuid
        return f"exp_{uuid.uuid4().hex[:8]}"