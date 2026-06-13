"""具备学习和反思能力的数据分析智能体

集成经验学习和反思系统，能够：
1. 从每次分析任务中学习数据特征
2. 记忆成功的分析方法
3. 反思失败原因并改进
4. 持续优化分析策略
"""

import asyncio
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

import pandas as pd
import numpy as np

from src.core.learning_system import LearningAgent, Experience
from src.core.types import Task, TaskResult, AgentCapability, FileFormat, AnalysisType
from src.agents.data_analysis_agent import (
    DataAnalysisAgent,
    StatisticalSummary,
    CorrelationResult,
    DistributionResult
)


class LearningDataAnalysisAgent(DataAnalysisAgent, LearningAgent):
    """具备学习能力的数据分析智能体"""

    def __init__(self, agent_id: Optional[str] = None):
        # 初始化两个父类
        DataAnalysisAgent.__init__(self, agent_id)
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

            # 应用历史成功的参数
            if "best_params" in past_learning:
                task.parameters.update(past_learning["best_params"])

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

    async def analyze_data_with_learning(
        self,
        data: pd.DataFrame,
        analysis_type: AnalysisType = AnalysisType.DESCRIPTIVE,
        **kwargs
    ) -> Dict[str, Any]:
        """带学习的数据分析"""
        # 提取数据特征
        input_pattern = self._extract_data_pattern(data)
        input_pattern["analysis_type"] = analysis_type.value

        # 查找相似的成功经验
        similar_experiences = self.memory.find_similar_experiences(
            "analyze_data",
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

                # 应用学到的参数
                if "best_params" in best_experience.context:
                    kwargs.update(best_experience.context["best_params"])

        # 执行分析
        result = await super().analyze_data(data, analysis_type, **kwargs)

        # 记录这次经验
        self.record_experience(
            task_type="analyze_data",
            input_pattern=input_pattern,
            action_taken=f"analyze_{analysis_type.value}",
            result="success",
            confidence=0.85,
            lessons=[f"成功完成{analysis_type.value}分析"],
            context={
                "data_shape": data.shape,
                "analysis_type": analysis_type.value,
                "best_params": kwargs
            }
        )

        return result

    async def correlation_analysis_with_learning(
        self,
        data: pd.DataFrame,
        method: str = "pearson",
        threshold: float = 0.7
    ) -> CorrelationResult:
        """带学习的相关性分析"""
        # 提取数据特征
        input_pattern = self._extract_data_pattern(data)
        input_pattern["method"] = method
        input_pattern["threshold"] = threshold

        # 从经验学习
        past_learning = self.learn_from_past("correlation_analysis", input_pattern)

        # 调整参数
        if past_learning["confidence"] > self.confidence_threshold:
            if "best_threshold" in past_learning:
                threshold = past_learning["best_threshold"]

        # 执行分析
        result = await super().correlation_analysis(data, method, threshold)

        # 记录经验
        total_correlations = len(result.strong_correlations)
        success = total_correlations > 0

        self.record_experience(
            task_type="correlation_analysis",
            input_pattern=input_pattern,
            action_taken=f"correlation_{method}",
            result="success" if success else "partial",
            confidence=0.8 if success else 0.5,
            lessons=[f"发现{total_correlations}对强相关性"] if success else ["未发现强相关性"],
            context={
                "method": method,
                "threshold": threshold,
                "correlation_count": total_correlations
            }
        )

        return result

    async def distribution_analysis_with_learning(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None,
        bins: int = 10
    ) -> Dict[str, DistributionResult]:
        """带学习的分布分析"""
        # 提取数据特征
        input_pattern = self._extract_data_pattern(data)
        input_pattern["columns"] = columns
        input_pattern["bins"] = bins

        # 从经验学习
        past_learning = self.learn_from_past("distribution_analysis", input_pattern)

        # 调整参数
        if past_learning["confidence"] > self.confidence_threshold:
            if "best_bins" in past_learning:
                bins = past_learning["best_bins"]

        # 执行分析
        results = await super().distribution_analysis(data, columns, bins)

        # 记录经验
        total_insights = sum(len(r.insights) for r in results.values())

        self.record_experience(
            task_type="distribution_analysis",
            input_pattern=input_pattern,
            action_taken="distribution_analysis",
            result="success",
            confidence=0.8,
            lessons=[f"分析了{len(results)}列，生成{total_insights}条洞察"],
            context={
                "bins": bins,
                "columns_analyzed": len(results),
                "total_insights": total_insights
            }
        )

        return results

    def _extract_pattern_from_task(self, task: Task) -> Dict[str, Any]:
        """从任务中提取模式"""
        pattern = {
            "operation": task.operation,
            "has_data": task.data is not None,
        }

        if task.data is not None:
            # 提取数据特征
            pattern.update(self._extract_data_pattern(task.data))

        return pattern

    def _extract_data_pattern(self, data: pd.DataFrame) -> Dict[str, Any]:
        """提取数据模式"""
        if data is None or data.empty:
            return {"empty": True}

        # 数值列统计
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        text_cols = data.select_dtypes(include=['object']).columns

        pattern = {
            "rows": len(data),
            "columns": len(data.columns),
            "numeric_columns": len(numeric_cols),
            "text_columns": len(text_cols),
            "missing_ratio": data.isnull().sum().sum() / data.size,
            "column_names": list(data.columns[:5]),  # 只记录前5个列名
        }

        # 如果有数值列，添加统计特征
        if len(numeric_cols) > 0:
            numeric_data = data[numeric_cols]
            pattern["numeric_stats"] = {
                "mean_range": (
                    float(numeric_data.mean().min()),
                    float(numeric_data.mean().max())
                ),
                "std_range": (
                    float(numeric_data.std().min()),
                    float(numeric_data.std().max())
                )
            }

        return pattern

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
                "parameters": task.parameters,
                "best_params": task.parameters  # 记录成功的参数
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

    async def get_learning_report(self) -> Dict[str, Any]:
        """获取学习报告"""
        stats = self.get_learning_stats()

        # 获取不同分析类型的成功模式
        analysis_patterns = {}
        for analysis_type in ["analyze_data", "correlation_analysis",
                            "distribution_analysis", "aggregation_analysis"]:
            patterns = self.memory.get_successful_patterns(analysis_type)
            analysis_patterns[analysis_type] = len(patterns)

        # 获取最近的反思
        recent_reflections = list(self.memory.reflections.values())[-5:]

        return {
            "agent_id": self.agent_id,
            "statistics": stats,
            "analysis_patterns": analysis_patterns,
            "recent_reflections": [
                {
                    "id": r.reflection_id,
                    "analysis": r.analysis,
                    "solution": r.solution_proposed
                }
                for r in recent_reflections
            ],
            "recommendations": self._generate_analysis_recommendations(stats)
        }

    def _generate_analysis_recommendations(
        self,
        stats: Dict[str, Any]
    ) -> List[str]:
        """生成分析改进建议"""
        recommendations = []

        if stats["success_rate"] < 0.8:
            recommendations.append("成功率较低，建议增加更多分析模式和边界情况处理")

        if stats["total"] < 30:
            recommendations.append("分析经验积累不足，建议处理更多样化的数据集")

        # 检查是否有特定分析类型的失败模式
        for analysis_type in ["analyze_data", "correlation_analysis",
                            "distribution_analysis"]:
            failures = len(self.memory.get_failure_patterns(analysis_type))
            if failures > 5:
                recommendations.append(
                    f"{analysis_type} 失败次数较多({failures}次)，需要优化"
                )

        if not recommendations:
            recommendations.append("学习状态良好，继续保持并定期反思")

        return recommendations


if __name__ == "__main__":
    # 测试学习智能体
    async def test_learning_analysis_agent():
        agent = LearningDataAnalysisAgent("test_analysis_agent_001")
        await agent.initialize()

        # 测试数据
        data = pd.DataFrame({
            'age': [25, 30, 35, 40, 45],
            'salary': [50000, 60000, 70000, 80000, 90000],
            'department': ['IT', 'HR', 'IT', 'Finance', 'HR']
        })

        # 执行分析
        result = await agent.analyze_data_with_learning(data)

        # 获取学习报告
        report = await agent.get_learning_report()
        print("学习报告:", report)

    asyncio.run(test_learning_analysis_agent())
