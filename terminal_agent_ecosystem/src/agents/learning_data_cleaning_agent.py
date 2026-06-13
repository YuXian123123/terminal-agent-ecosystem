"""具备学习和反思能力的数据清洗智能体

集成经验学习和反思系统，能够：
1. 从每次清洗任务中学习
2. 记忆成功的清洗模式
3. 反思失败原因并改进
4. 持续优化清洗策略
"""

import asyncio
from typing import Dict, List, Optional, Any
from pathlib import Path

import pandas as pd
import numpy as np

from src.core.learning_system import LearningAgent, Experience
from src.core.types import Task, TaskResult, AgentCapability, FileFormat
from src.agents.intelligent_data_cleaning_agent import (
    IntelligentDataCleaningAgent,
    PatternLearner,
    DataQualityReport
)


class LearningDataCleaningAgent(IntelligentDataCleaningAgent, LearningAgent):
    """具备学习能力的数据清洗智能体"""

    def __init__(self, agent_id: Optional[str] = None):
        # 初始化两个父类
        IntelligentDataCleaningAgent.__init__(self, agent_id)
        LearningAgent.__init__(
            self,
            agent_id=self.agent_id,
            memory_path=f"experiences/{self.agent_id}"
        )

    async def process_task(self, task: Task) -> TaskResult:
        """处理任务并学习"""
        # 1. 从过去经验中学习
        input_pattern = self._extract_pattern_from_task(task)
        past_learning = self.learn_from_past(task.operation, input_pattern)

        # 2. 根据学习调整策略
        if past_learning["confidence"] > self.confidence_threshold:
            print(f"[{self.agent_id}] 使用历史成功策略: {past_learning['strategy']}")

        # 3. 执行任务
        try:
            result = await super().process_task(task)

            # 4. 记录经验
            self._record_task_experience(task, result, input_pattern)

            # 5. 如果失败，进行反思
            if not result.success:
                self._reflect_on_failure(task, result)

            return result

        except Exception as e:
            # 记录失败经验
            experience = self.record_experience(
                task_type=task.operation,
                input_pattern=input_pattern,
                action_taken="处理失败",
                result="failure",
                confidence=0.0,
                lessons=[f"异常: {str(e)}"],
                context={"error": str(e)}
            )

            # 反思失败
            reflection = self.reflection_engine.reflect_on_experience(experience)
            self.memory.record_reflection(reflection)

            raise

    async def learn_and_clean(
        self,
        data: pd.DataFrame,
        learn_mode: str = "auto"
    ) -> pd.DataFrame:
        """学习和清洗数据"""
        # 提取数据特征作为输入模式
        input_pattern = self._extract_data_pattern(data)

        # 查找相似的成功经验
        similar_experiences = self.memory.find_similar_experiences(
            "clean_data",
            input_pattern
        )

        # 如果有成功经验，参考最佳实践
        if similar_experiences:
            best_experience = max(
                [e for e in similar_experiences if e.result == "success"],
                key=lambda e: e.confidence,
                default=None
            )

            if best_experience:
                print(f"[{self.agent_id}] 参考成功经验: {best_experience.experience_id}")

                # 应用学到的策略
                if "learn_mode" in best_experience.context:
                    learn_mode = best_experience.context["learn_mode"]

        # 执行清洗
        result = await super().learn_and_clean(data, learn_mode)

        # 记录这次经验
        quality_report = await self.assess_quality_intelligent(data)

        self.record_experience(
            task_type="clean_data",
            input_pattern=input_pattern,
            action_taken=f"learn_and_clean(mode={learn_mode})",
            result="success" if quality_report.quality_score > 70 else "partial",
            confidence=quality_report.quality_score / 100.0,
            lessons=self._extract_lessons(quality_report),
            context={
                "learn_mode": learn_mode,
                "quality_score": quality_report.quality_score,
                "issues": quality_report.issues[:3]  # 只记录前3个问题
            }
        )

        return result

    async def detect_anomalies_intelligent(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None
    ) -> Dict[str, List[int]]:
        """智能异常检测"""
        # 提取特征
        input_pattern = self._extract_data_pattern(data)
        input_pattern["columns"] = columns

        # 从经验学习
        past_learning = self.learn_from_past("detect_anomalies", input_pattern)

        # 执行检测
        anomalies = await super().detect_anomalies_intelligent(data, columns)

        # 记录经验
        total_anomalies = sum(len(v) for v in anomalies.values())
        success = total_anomalies > 0  # 如果检测到异常就算成功

        self.record_experience(
            task_type="detect_anomalies",
            input_pattern=input_pattern,
            action_taken="intelligent_detection",
            result="success" if success else "partial",
            confidence=0.8 if success else 0.5,
            lessons=[f"检测到{total_anomalies}个异常值"] if success else ["未检测到异常"],
            context={"anomaly_count": total_anomalies}
        )

        return anomalies

    def _extract_pattern_from_task(self, task: Task) -> Dict[str, Any]:
        """从任务中提取模式"""
        pattern = {
            "operation": task.operation,
            "has_data": task.data is not None,
            "has_input_file": task.input_file is not None,
        }

        if task.data is not None:
            # 提取数据特征
            pattern.update(self._extract_data_pattern(task.data))

        return pattern

    def _extract_data_pattern(self, data: pd.DataFrame) -> Dict[str, Any]:
        """提取数据模式"""
        if data is None or data.empty:
            return {"empty": True}

        return {
            "rows": len(data),
            "columns": len(data.columns),
            "missing_ratio": data.isnull().sum().sum() / data.size,
            "numeric_columns": len(data.select_dtypes(include=[np.number]).columns),
            "text_columns": len(data.select_dtypes(include=['object']).columns),
            "column_names": list(data.columns[:5]),  # 只记录前5个列名
            "data_types": {
                col: str(dtype)
                for col, dtype in data.dtypes.items()
            }
        }

    def _record_task_experience(
        self,
        task: Task,
        result: TaskResult,
        input_pattern: Dict[str, Any]
    ):
        """记录任务经验"""
        experience = self.record_experience(
            task_type=task.operation,
            input_pattern=input_pattern,
            action_taken=f"processed_{task.operation}",
            result="success" if result.success else "failure",
            confidence=1.0 if result.success else 0.0,
            lessons=[] if result.success else [result.error] if result.error else [],
            context={
                "processing_time": result.processing_time,
                "parameters": task.parameters
            }
        )

        return experience

    def _reflect_on_failure(self, task: Task, result: TaskResult):
        """对失败进行反思"""
        # 获取最近的相关失败经验
        recent_failures = [
            exp for exp in self.memory.experiences.values()
            if exp.task_type == task.operation and exp.result == "failure"
        ]

        if len(recent_failures) >= 3:
            # 如果同一类型任务失败超过3次，进行深度反思
            reflection = self.reflection_engine.reflect_on_batch(recent_failures)
            self.memory.record_reflection(reflection)

            print(f"[{self.agent_id}] 深度反思: {reflection.analysis}")
            print(f"[{self.agent_id}] 建议方案: {reflection.solution_proposed}")

    def _extract_lessons(self, quality_report: DataQualityReport) -> List[str]:
        """从质量报告中提取教训"""
        lessons = []

        if quality_report.quality_score < 70:
            lessons.append(f"质量分数较低: {quality_report.quality_score:.2f}")

        if quality_report.issues:
            lessons.extend(quality_report.issues[:3])  # 只记录前3个问题

        return lessons

    async def get_learning_report(self) -> Dict[str, Any]:
        """获取学习报告"""
        stats = self.get_learning_stats()

        # 获取最成功的模式
        successful_patterns = self.memory.get_successful_patterns("clean_data")

        # 获取最常见的失败模式
        failure_patterns = self.memory.get_failure_patterns("clean_data")

        # 获取最近的反思
        recent_reflections = list(self.memory.reflections.values())[-5:]

        return {
            "agent_id": self.agent_id,
            "statistics": stats,
            "successful_patterns_count": len(successful_patterns),
            "failure_patterns_count": len(failure_patterns),
            "recent_reflections": [
                {
                    "id": r.reflection_id,
                    "analysis": r.analysis,
                    "solution": r.solution_proposed
                }
                for r in recent_reflections
            ],
            "recommendations": self._generate_recommendations(
                stats,
                successful_patterns,
                failure_patterns
            )
        }

    def _generate_recommendations(
        self,
        stats: Dict[str, Any],
        successful_patterns: List[Dict],
        failure_patterns: List[Dict]
    ) -> List[str]:
        """生成改进建议"""
        recommendations = []

        if stats["success_rate"] < 0.8:
            recommendations.append("成功率较低，建议增加更多训练数据和失败案例分析")

        if len(failure_patterns) > len(successful_patterns):
            recommendations.append("失败案例多于成功案例，需要深入分析失败原因")

        if stats["total"] < 50:
            recommendations.append("经验积累不足，建议处理更多样化的数据")

        if not recommendations:
            recommendations.append("学习状态良好，继续保持并定期反思")

        return recommendations


if __name__ == "__main__":
    # 测试学习智能体
    async def test_learning_agent():
        agent = LearningDataCleaningAgent("test_agent_001")
        await agent.initialize()

        # 测试数据
        data = pd.DataFrame({
            'age': [25, 30, None, 35, 40],
            'name': ['Alice', 'Bob', 'Charlie', 'David', 'Eve']
        })

        # 执行清洗
        cleaned = await agent.learn_and_clean(data)

        # 获取学习报告
        report = await agent.get_learning_report()
        print("学习报告:", report)

    asyncio.run(test_learning_agent())