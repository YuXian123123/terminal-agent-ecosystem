"""协调引擎

负责协调多个Agent协作完成任务。
核心功能：
1. 任务分解
2. Agent发现和匹配
3. 执行监控
4. 结果整合
5. 失败恢复
"""

import asyncio
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any, Set
from dataclasses import dataclass, field

from .types import (
    CoordinationStrategy,
    CoordinationResult,
    SubTaskAssignment,
    Step,
    Plan,
)


class TaskDecomposer:
    """任务分解器"""

    # 任务类型到子任务的映射规则
    DECOMPOSITION_RULES = {
        "process_data": ["read", "clean", "analyze", "report"],
        "analyze_data": ["read", "analyze", "report"],
        "clean_data": ["read", "clean", "save"],
        "generate_report": ["analyze", "format", "save"],
    }

    def decompose(self, task: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        分解任务为子任务

        Args:
            task: 原始任务

        Returns:
            子任务列表
        """
        task_type = task.get("type", "unknown")

        # 检查是否有预定义的分解规则
        if task_type in self.DECOMPOSITION_RULES:
            return self._decompose_by_rule(task, self.DECOMPOSITION_RULES[task_type])

        # 检查任务是否明确指定了操作
        if "operations" in task:
            return self._decompose_by_operations(task, task["operations"])

        # 单一操作任务
        if "operation" in task:
            return [task]

        # 无法分解，返回原任务
        return [task]

    def _decompose_by_rule(
        self,
        task: Dict[str, Any],
        operations: List[str]
    ) -> List[Dict[str, Any]]:
        """根据规则分解"""
        subtasks = []
        file = task.get("file", "unknown")

        for i, op in enumerate(operations):
            subtask = {
                "subtask_id": f"{task.get('type', 'task')}_{op}_{i}",
                "operation": op,
                "file": file,
                "original_task": task
            }
            # 复制相关参数
            for key in ["parameters", "requirements", "context"]:
                if key in task:
                    subtask[key] = task[key]
            subtasks.append(subtask)

        return subtasks

    def _decompose_by_operations(
        self,
        task: Dict[str, Any],
        operations: List[str]
    ) -> List[Dict[str, Any]]:
        """根据指定操作分解"""
        return [
            {
                "subtask_id": f"subtask_{op}_{i}",
                "operation": op,
                **{k: v for k, v in task.items() if k != "operations"}
            }
            for i, op in enumerate(operations)
        ]


class ExecutionMonitor:
    """执行监控器"""

    def __init__(self, timeout: float = 30.0):
        self.timeout = timeout
        self.running_tasks: Dict[str, asyncio.Task] = {}

    async def execute_subtask(
        self,
        assignment: SubTaskAssignment,
        communicator
    ) -> Dict[str, Any]:
        """
        执行单个子任务

        Args:
            assignment: 子任务分配
            communicator: 通信器

        Returns:
            执行结果
        """
        try:
            # 发送任务请求
            response = await asyncio.wait_for(
                communicator.send(
                    receiver=assignment.agent_id,
                    message_type="task_request",
                    payload={
                        "operation": assignment.operation,
                        "parameters": assignment.parameters
                    }
                ),
                timeout=self.timeout
            )

            return {
                "success": True,
                "result": response,
                "agent_id": assignment.agent_id,
                "subtask_id": assignment.subtask_id
            }

        except asyncio.TimeoutError:
            return {
                "success": False,
                "error": f"Timeout after {self.timeout}s",
                "agent_id": assignment.agent_id,
                "subtask_id": assignment.subtask_id
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "agent_id": assignment.agent_id,
                "subtask_id": assignment.subtask_id
            }

    async def execute_parallel(
        self,
        assignments: List[SubTaskAssignment],
        communicator
    ) -> Dict[str, Dict[str, Any]]:
        """并行执行多个子任务"""
        tasks = [
            self.execute_subtask(a, communicator)
            for a in assignments
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        return {
            a.subtask_id: r if isinstance(r, dict) else {"success": False, "error": str(r)}
            for a, r in zip(assignments, results)
        }

    async def execute_sequential(
        self,
        assignments: List[SubTaskAssignment],
        communicator,
        dependencies: Dict[str, List[str]] = None
    ) -> Dict[str, Dict[str, Any]]:
        """顺序执行子任务"""
        results = {}
        dependencies = dependencies or {}

        # 构建执行顺序
        executed = set()

        while len(executed) < len(assignments):
            for assignment in assignments:
                if assignment.subtask_id in executed:
                    continue

                # 检查依赖是否满足
                deps = dependencies.get(assignment.subtask_id, [])
                if not all(d in executed for d in deps):
                    continue

                # 执行子任务
                result = await self.execute_subtask(assignment, communicator)
                results[assignment.subtask_id] = result
                executed.add(assignment.subtask_id)

                # 如果失败且没有备选，可能需要停止
                if not result.get("success", False):
                    # 可以选择继续或停止
                    pass

        return results


class ResultMerger:
    """结果整合器"""

    def merge(self, results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        合并多个子任务结果

        Args:
            results: 子任务ID到结果的映射

        Returns:
            合并后的结果
        """
        if not results:
            return {"success": False, "error": "No results to merge"}

        # 检查是否有失败
        failures = [
            (subtask_id, r)
            for subtask_id, r in results.items()
            if not r.get("success", False)
        ]

        if failures:
            return {
                "success": False,
                "error": f"{len(failures)} subtasks failed",
                "failed_subtasks": [f[0] for f in failures],
                "subtask_results": results
            }

        # 合并成功结果
        merged_data = {}
        statistics = {}
        agents_used = set()

        for subtask_id, result in results.items():
            if "result" in result:
                r = result["result"]
                if isinstance(r, dict):
                    merged_data.update(r)
                    if "statistics" in r:
                        statistics[subtask_id] = r["statistics"]
            if "agent_id" in result:
                agents_used.add(result["agent_id"])

        return {
            "success": True,
            "data": merged_data,
            "statistics": statistics,
            "agents_used": list(agents_used),
            "subtask_results": results
        }


class Coordinator:
    """协调引擎 - 核心创新组件"""

    def __init__(
        self,
        registry,  # AgentRegistry
        communicator,  # HTMLCommunicator
        timeout: float = 30.0
    ):
        self.registry = registry
        self.communicator = communicator
        self.decomposer = TaskDecomposer()
        self.monitor = ExecutionMonitor(timeout)
        self.merger = ResultMerger()

        # 协调历史
        self.coordination_history: List[CoordinationResult] = []

    async def coordinate_task(
        self,
        task: Dict[str, Any]
    ) -> CoordinationResult:
        """
        协调任务执行 - 主入口

        流程:
        1. 分解任务
        2. 发现Agent
        3. 分配子任务
        4. 执行并监控
        5. 整合结果
        """
        coordination_id = f"coord_{uuid.uuid4().hex[:8]}"
        start_time = datetime.now()

        try:
            # 1. 分解任务
            subtasks = self.decomposer.decompose(task)

            # 2. 为每个子任务找Agent
            assignments = await self._assign_subtasks(subtasks)

            if not assignments:
                return CoordinationResult(
                    coordination_id=coordination_id,
                    original_task=str(task),
                    success=False,
                    error="No agents available for task"
                )

            # 3. 确定执行策略
            strategy = self._determine_strategy(assignments)

            # 4. 执行
            if strategy == CoordinationStrategy.PARALLEL:
                results = await self.monitor.execute_parallel(
                    assignments, self.communicator
                )
            else:
                results = await self.monitor.execute_sequential(
                    assignments, self.communicator
                )

            # 5. 整合结果
            merged = self.merger.merge(results)

            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            result = CoordinationResult(
                coordination_id=coordination_id,
                original_task=str(task),
                subtask_results=results,
                final_result=merged,
                success=merged.get("success", False),
                total_duration=duration,
                agents_used=merged.get("agents_used", [])
            )

            # 记录历史
            self.coordination_history.append(result)

            return result

        except Exception as e:
            return CoordinationResult(
                coordination_id=coordination_id,
                original_task=str(task),
                success=False,
                error=str(e)
            )

    async def _assign_subtasks(
        self,
        subtasks: List[Dict[str, Any]]
    ) -> List[SubTaskAssignment]:
        """为子任务分配Agent"""
        assignments = []

        for subtask in subtasks:
            operation = subtask.get("operation")
            if not operation:
                continue

            # 找最佳Agent
            agent = self.find_best_agent(operation)
            if not agent:
                continue

            assignment = SubTaskAssignment(
                subtask_id=subtask.get("subtask_id", f"sub_{uuid.uuid4().hex[:6]}"),
                agent_id=agent.agent_id,
                operation=operation,
                parameters=subtask.get("parameters", subtask),
                dependencies=[],
                status="assigned"
            )
            assignments.append(assignment)

        return assignments

    def find_best_agent(self, operation: str):
        """
        找最佳Agent执行操作

        Args:
            operation: 操作名称

        Returns:
            Agent信息或None
        """
        agents = self.registry.find_agents_by_operation(operation)

        if not agents:
            return None

        # 优先选择健康的Agent
        healthy = [a for a in agents if a.is_healthy()]
        if healthy:
            # 简单策略：选择第一个健康的
            return healthy[0]

        # 如果没有健康的，返回第一个
        return agents[0] if agents else None

    def _determine_strategy(
        self,
        assignments: List[SubTaskAssignment]
    ) -> CoordinationStrategy:
        """确定执行策略"""
        if len(assignments) <= 1:
            return CoordinationStrategy.SEQUENTIAL

        # 检查是否有依赖
        has_dependencies = any(a.dependencies for a in assignments)
        if has_dependencies:
            return CoordinationStrategy.SEQUENTIAL

        # 无依赖，可并行
        return CoordinationStrategy.PARALLEL

    async def execute_plan(self, plan: Plan) -> CoordinationResult:
        """
        执行预定义计划

        Args:
            plan: 执行计划

        Returns:
            协调结果
        """
        coordination_id = f"coord_{uuid.uuid4().hex[:8]}"
        start_time = datetime.now()

        # 将步骤转换为子任务分配
        assignments = []
        for step in plan.steps:
            agent = self.find_best_agent(step.operation)
            if agent:
                assignment = SubTaskAssignment(
                    subtask_id=step.step_id,
                    agent_id=agent.agent_id,
                    operation=step.operation,
                    parameters=step.parameters,
                    dependencies=plan.dependencies.get(step.step_id, []),
                    status="assigned"
                )
                assignments.append(assignment)

        if not assignments:
            return CoordinationResult(
                coordination_id=coordination_id,
                original_task=plan.goal,
                success=False,
                error="No agents available"
            )

        # 根据策略执行
        if plan.strategy == CoordinationStrategy.PARALLEL:
            results = await self.monitor.execute_parallel(
                assignments, self.communicator
            )
        else:
            results = await self.monitor.execute_sequential(
                assignments, self.communicator, plan.dependencies
            )

        # 整合结果
        merged = self.merger.merge(results)

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        return CoordinationResult(
            coordination_id=coordination_id,
            original_task=plan.goal,
            subtask_results=results,
            final_result=merged,
            success=merged.get("success", False),
            total_duration=duration,
            agents_used=merged.get("agents_used", [])
        )

    async def handle_agent_failure(
        self,
        failed_agent_id: str,
        subtask: SubTaskAssignment
    ) -> Optional[str]:
        """
        处理Agent失败

        Args:
            failed_agent_id: 失败的Agent ID
            subtask: 子任务

        Returns:
            新的Agent ID或None
        """
        # 尝试找替代Agent
        agents = self.registry.find_agents_by_operation(subtask.operation)
        alternatives = [
            a for a in agents
            if a.agent_id != failed_agent_id and a.is_healthy()
        ]

        if alternatives:
            return alternatives[0].agent_id

        return None

    async def broadcast_instruction(
        self,
        message_type: str,
        payload: Dict[str, Any]
    ) -> int:
        """
        向所有相关Agent广播指令

        Returns:
            接收到消息的Agent数量
        """
        # 获取所有健康Agent
        all_agents = self.registry.list_healthy_agents()

        # 广播消息
        if all_agents:
            await self.communicator.send(
                receiver="*",  # 广播
                message_type=message_type,
                payload=payload
            )

        return len(all_agents)

    def get_coordination_stats(self) -> Dict[str, Any]:
        """获取协调统计"""
        total = len(self.coordination_history)
        successful = sum(1 for r in self.coordination_history if r.success)
        failed = total - successful

        avg_duration = 0.0
        if self.coordination_history:
            avg_duration = sum(r.total_duration for r in self.coordination_history) / total

        return {
            "total_coordinations": total,
            "successful": successful,
            "failed": failed,
            "success_rate": successful / total if total > 0 else 0,
            "average_duration": avg_duration
        }
