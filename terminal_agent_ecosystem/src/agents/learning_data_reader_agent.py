"""具备学习和反思能力的数据读取智能体

集成经验学习和反思系统，能够：
1. 从每次读取任务中学习文件特征
2. 记忆成功的读取参数
3. 反思失败原因并改进
4. 持续优化读取策略
"""

import asyncio
from typing import Dict, List, Optional, Any
from pathlib import Path
import os

import pandas as pd

from src.core.learning_system import LearningAgent, Experience
from src.core.types import Task, TaskResult, AgentCapability, FileFormat
from src.agents.data_agent.core.reader import DataReader
from src.agents.data_agent.formats import (
    CSVHandler,
    JSONHandler,
    ExcelHandler,
    TextHandler
)


class LearningDataReaderAgent(DataReader, LearningAgent):
    """具备学习能力的数据读取智能体"""

    def __init__(self, agent_id: Optional[str] = None):
        # 初始化两个父类
        DataReader.__init__(self)
        LearningAgent.__init__(
            self,
            agent_id=agent_id or "learning_data_reader",
            memory_path=f"experiences/{agent_id or 'learning_data_reader'}"
        )

    async def read_with_learning(
        self,
        file_path: str,
        format_type: Optional[FileFormat] = FileFormat.AUTO,
        **kwargs
    ) -> pd.DataFrame:
        """带学习的读取方法

        Args:
            file_path: 文件路径
            format_type: 文件格式
            **kwargs: 额外参数

        Returns:
            读取的DataFrame
        """
        # 1. 提取文件特征
        file_pattern = self._extract_file_pattern(file_path)

        # 2. 从过去经验中学习
        past_learning = self.learn_from_past("read_file", file_pattern)

        # 3. 根据历史经验调整参数
        if past_learning["confidence"] > self.confidence_threshold:
            print(f"[{self.agent_id}] 使用历史成功策略: {past_learning['strategy']}")

            # 应用历史成功的参数
            if "best_params" in past_learning:
                kwargs.update(past_learning["best_params"])

        # 4. 执行读取
        try:
            result = await self.read(file_path, format_type, **kwargs)

            # 5. 记录成功经验
            self._record_read_experience(
                file_path=file_path,
                file_pattern=file_pattern,
                params=kwargs,
                result="success",
                confidence=0.9,
                data_shape=result.shape
            )

            return result

        except Exception as e:
            # 6. 记录失败经验
            self._record_read_experience(
                file_path=file_path,
                file_pattern=file_pattern,
                params=kwargs,
                result="failure",
                confidence=0.0,
                error=str(e)
            )

            # 7. 反思失败
            self._reflect_on_read_failure(file_path, str(e))

            raise

    def _extract_file_pattern(self, file_path: str) -> Dict[str, Any]:
        """提取文件特征模式"""
        path_obj = Path(file_path)

        pattern = {
            "extension": path_obj.suffix.lower(),
            "file_name_length": len(path_obj.name),
            "path_depth": len(path_obj.parts),
        }

        # 获取文件大小（如果存在）
        if os.path.exists(file_path):
            pattern["file_size"] = os.path.getsize(file_path)

        # 检测编码特征（如果文件存在）
        if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
            try:
                with open(file_path, 'rb') as f:
                    # 读取前100字节检测编码
                    raw_bytes = f.read(100)
                    pattern["has_bom"] = raw_bytes.startswith(b'\xef\xbb\xbf')  # UTF-8 BOM
                    pattern["first_bytes"] = raw_bytes[:20].hex()
            except Exception:
                pass

        return pattern

    def _record_read_experience(
        self,
        file_path: str,
        file_pattern: Dict[str, Any],
        params: Dict[str, Any],
        result: str,
        confidence: float,
        data_shape: Optional[tuple] = None,
        error: Optional[str] = None
    ):
        """记录读取经验"""
        lessons = []

        if result == "success" and data_shape:
            lessons.append(f"成功读取 {data_shape[0]} 行, {data_shape[1]} 列")
        elif result == "failure" and error:
            lessons.append(f"读取失败: {error}")

        experience = self.record_experience(
            task_type="read_file",
            input_pattern=file_pattern,
            action_taken=f"read_{file_pattern.get('extension', 'unknown')}",
            result=result,
            confidence=confidence,
            lessons=lessons,
            context={
                "file_path": file_path,
                "params": params,
                "data_shape": data_shape,
                "error": error
            }
        )

        return experience

    def _reflect_on_read_failure(self, file_path: str, error: str):
        """对读取失败进行反思"""
        # 获取最近的文件读取失败经验
        recent_failures = [
            exp for exp in self.memory.experiences.values()
            if exp.task_type == "read_file" and exp.result == "failure"
        ]

        if len(recent_failures) >= 3:
            # 如果读取失败超过3次，进行深度反思
            reflection = self.reflection_engine.reflect_on_batch(recent_failures)
            self.memory.record_reflection(reflection)

            print(f"[{self.agent_id}] 深度反思: {reflection.analysis}")
            print(f"[{self.agent_id}] 建议方案: {reflection.solution_proposed}")

    async def suggest_read_params(self, file_path: str) -> Dict[str, Any]:
        """基于学习经验建议读取参数

        Args:
            file_path: 文件路径

        Returns:
            建议的参数字典
        """
        # 提取文件特征
        file_pattern = self._extract_file_pattern(file_path)

        # 查找相似的成功经验
        similar_experiences = self.memory.find_similar_experiences(
            "read_file",
            file_pattern
        )

        if not similar_experiences:
            return {"suggestion": "default", "confidence": 0.0}

        # 筛选成功经验
        successful = [e for e in similar_experiences if e.result == "success"]

        if successful:
            # 使用最成功的经验
            best = max(successful, key=lambda e: e.confidence)

            return {
                "suggestion": "based_on_experience",
                "confidence": best.confidence,
                "params": best.context.get("params", {}),
                "based_on": best.experience_id,
                "file_pattern": file_pattern
            }

        # 如果没有成功经验，分析失败原因
        failures = [e for e in similar_experiences if e.result == "failure"]

        if failures:
            all_lessons = []
            for f in failures:
                all_lessons.extend(f.lessons_learned)

            return {
                "suggestion": "avoid_past_failures",
                "lessons": all_lessons,
                "confidence": 0.5,
                "file_pattern": file_pattern
            }

        return {"suggestion": "default", "confidence": 0.0}

    async def get_learning_report(self) -> Dict[str, Any]:
        """获取学习报告"""
        stats = self.get_learning_stats()

        # 获取不同文件格式的成功模式
        format_patterns = {}
        for fmt in [".csv", ".json", ".xlsx", ".txt"]:
            patterns = self.memory.get_successful_patterns("read_file")
            format_patterns[fmt] = len([p for p in patterns
                                       if p["pattern"].get("extension") == fmt])

        # 获取最近的反思
        recent_reflections = list(self.memory.reflections.values())[-5:]

        return {
            "agent_id": self.agent_id,
            "statistics": stats,
            "format_patterns": format_patterns,
            "read_stats": self.stats,
            "recent_reflections": [
                {
                    "id": r.reflection_id,
                    "analysis": r.analysis,
                    "solution": r.solution_proposed
                }
                for r in recent_reflections
            ],
            "recommendations": self._generate_read_recommendations(stats)
        }

    def _generate_read_recommendations(self, stats: Dict[str, Any]) -> List[str]:
        """生成读取改进建议"""
        recommendations = []

        if stats["success_rate"] < 0.8:
            recommendations.append("成功率较低，建议检查文件格式处理器")

        if self.stats["failed_reads"] > 0:
            recommendations.append(
                f"有 {self.stats['failed_reads']} 次读取失败，"
                "建议分析失败模式并优化"
            )

        if stats["total"] < 20:
            recommendations.append("经验积累不足，建议处理更多类型的文件")

        if not recommendations:
            recommendations.append("读取状态良好，继续保持")

        return recommendations


if __name__ == "__main__":
    # 测试学习智能体
    async def test_learning_reader():
        agent = LearningDataReaderAgent("test_reader_001")

        # 测试文件读取（假设有测试文件）
        print("学习数据读取智能体已创建")
        print(f"统计信息: {agent.get_stats()}")
        print(f"学习统计: {agent.get_learning_stats()}")

    asyncio.run(test_learning_reader())
