"""思考Agent主类实现

系统的核心"大脑"Agent，具备：
1. 深度推理
2. 决策支持
3. 计划制定
4. Agent协调
5. 自我反思
"""

import asyncio
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any

from .types import (
    ThoughtType,
    ThinkingMode,
    Thought,
    ReasoningChain,
    Option,
    Criterion,
    Decision,
    Step,
    Plan,
    ThinkingSession,
    CoordinationStrategy,
    CoordinationResult,
)
from .coordinator import Coordinator

# 导入基础类
from ..agent_base import ExpertAgent
from ..types import AgentCapability, Task, TaskResult, AgentState
from ..learning_system import LearningAgent


class WorkingMemory:
    """工作记忆系统 - 短期记忆和上下文管理"""

    def __init__(self, capacity: int = 7):
        self.capacity = capacity
        self.items: List[Any] = []
        self.context: Dict[str, Any] = {}

    def add(self, item: Any):
        """添加记忆项（自动淘汰最旧）"""
        self.items.append(item)
        if len(self.items) > self.capacity:
            self.items.pop(0)

    def get_relevant(self, query: str) -> List[Any]:
        """获取相关记忆（简单实现）"""
        return self.items

    def update_context(self, key: str, value: Any):
        """更新上下文"""
        self.context[key] = value

    def get_context(self, key: str, default=None) -> Any:
        """获取上下文"""
        return self.context.get(key, default)

    def clear(self):
        """清空工作记忆"""
        self.items = []
        self.context = {}


class ThinkingAgent(ExpertAgent, LearningAgent):
    """思考Agent - 系统的核心大脑

    具备深度推理、决策支持、计划制定和Agent协调能力。

    自动集成：
    - 注册中心 (AgentRegistry)
    - HTML通信系统 (HTMLCommunicator)
    - 学习系统 (LearningAgent)
    """

    def __init__(
        self,
        agent_id: str = "thinker_001",
        name: str = "思考专家",
        registry=None,
        message_store: str = "messages",
        retention_days: int = 7
    ):
        # 初始化父类
        ExpertAgent.__init__(self, agent_id, name)
        LearningAgent.__init__(self, agent_id, memory_path=f"experiences/{agent_id}")

        # 核心组件
        self.registry = registry
        self.communicator: Optional[Any] = None  # HTMLCommunicator
        self.coordinator: Optional[Coordinator] = None

        # 配置
        self.message_store = message_store
        self.retention_days = retention_days

        # 工作记忆
        self.working_memory = WorkingMemory()

        # 思考配置
        self.thinking_mode = ThinkingMode.ANALYTICAL
        self.max_reasoning_depth = 5
        self.confidence_threshold = 0.7

        # 当前会话
        self.current_session: Optional[ThinkingSession] = None

    async def initialize(self) -> None:
        """
        初始化智能体

        包括：
        1. 加载能力
        2. 创建通信器
        3. 创建协调器
        4. 注册到注册中心（如果有）
        """
        if self._initialized:
            return

        # 加载能力
        await self._load_capabilities()

        # 创建通信器
        from ..html_communication import HTMLCommunicator
        self.communicator = HTMLCommunicator(
            agent_id=self.agent_id,
            store_path=self.message_store,
            retention_days=self.retention_days
        )

        # 创建协调器（如果有注册中心）
        if self.registry:
            self.coordinator = Coordinator(self.registry, self.communicator)

        self._initialized = True

    def set_registry(self, registry) -> None:
        """
        设置注册中心并初始化协调器

        Args:
            registry: AgentRegistry实例
        """
        self.registry = registry

        # 如果已初始化，创建协调器
        if self._initialized and self.communicator:
            self.coordinator = Coordinator(registry, self.communicator)

    async def think(self, problem: str, context: Dict = None) -> ThinkingSession:
        """
        核心思考方法

        流程:
        1. 创建思考会话
        2. 问题分析和理解
        3. 选择思考模式
        4. 执行推理链
        5. 做出决策
        6. 制定计划
        7. 反思和验证
        8. 输出结论
        """
        # 1. 创建会话
        session = ThinkingSession(
            session_id=f"session_{uuid.uuid4().hex[:8]}",
            problem=problem,
            context=context or {},
            thinking_mode=self.thinking_mode
        )
        self.current_session = session

        # 2. 问题分析
        analysis = await self._analyze_problem(problem, context)

        # 3. 选择思考模式
        mode = self._select_thinking_mode(analysis)
        session.thinking_mode = mode

        # 4. 推理
        reasoning_chain = await self._reason(problem, analysis)
        if reasoning_chain:
            session.add_reasoning_chain(reasoning_chain)

        # 5. 决策（如果需要）
        if analysis.get("requires_decision"):
            decision = await self._make_decision(analysis)
            if decision:
                session.add_decision(decision)

        # 6. 计划（如果需要）
        if analysis.get("requires_planning"):
            plan = await self._create_plan(problem, analysis)
            if plan:
                session.add_plan(plan)

        # 7. 反思
        reflection = self._reflect_on_thinking(session)
        if reflection:
            session.reflections.append(reflection)

        # 8. 形成结论
        conclusion = self._form_conclusion(session)
        session.finalize(conclusion)

        return session

    async def _analyze_problem(self, problem: str, context: Dict = None) -> Dict:
        """分析问题"""
        analysis = {
            "problem": problem,
            "type": "unknown",
            "complexity": "medium",
            "requires_decision": False,
            "requires_planning": False,
            "requires_coordination": False,
            "key_entities": [],
        }

        # 简单的关键词分析
        problem_lower = problem.lower()

        # 检测问题类型
        if any(word in problem_lower for word in ["分析", "analyze", "统计", "统计"]):
            analysis["type"] = "analysis"
            analysis["requires_planning"] = True

        if any(word in problem_lower for word in ["选择", "决定", "choose", "decide"]):
            analysis["type"] = "decision"
            analysis["requires_decision"] = True

        if any(word in problem_lower for word in ["执行", "处理", "协调", "coordinate"]):
            analysis["type"] = "coordination"
            analysis["requires_coordination"] = True
            analysis["requires_planning"] = True

        # 评估复杂度
        if len(problem) > 100:
            analysis["complexity"] = "high"
        elif len(problem) < 20:
            analysis["complexity"] = "low"

        return analysis

    def _select_thinking_mode(self, analysis: Dict) -> ThinkingMode:
        """选择思考模式"""
        problem_type = analysis.get("type", "unknown")
        complexity = analysis.get("complexity", "medium")

        # 根据问题类型选择模式
        mode_mapping = {
            "analysis": ThinkingMode.ANALYTICAL,
            "decision": ThinkingMode.CRITICAL,
            "coordination": ThinkingMode.SYSTEMS,
            "creative": ThinkingMode.CREATIVE,
        }

        return mode_mapping.get(problem_type, ThinkingMode.ANALYTICAL)

    async def _reason(self, problem: str, analysis: Dict) -> Optional[ReasoningChain]:
        """执行推理"""
        chain_id = f"chain_{uuid.uuid4().hex[:8]}"

        # 生成思考步骤
        thoughts = []

        # 初始思考
        thought1 = Thought(
            thought_id=f"thought_{uuid.uuid4().hex[:6]}",
            content=f"问题分析: {analysis.get('type', 'unknown')} 类型",
            thought_type=ThoughtType.INFERENCE,
            confidence=0.8,
            evidence=[],
            dependencies=[]
        )
        thoughts.append(thought1)

        # 深入思考
        if analysis.get("requires_planning"):
            thought2 = Thought(
                thought_id=f"thought_{uuid.uuid4().hex[:6]}",
                content="需要制定执行计划，分解为多个步骤",
                thought_type=ThoughtType.INFERENCE,
                confidence=0.85,
                evidence=[],
                dependencies=[thought1.thought_id]
            )
            thoughts.append(thought2)

        # 形成结论
        conclusion = Thought(
            thought_id=f"conclusion_{uuid.uuid4().hex[:6]}",
            content=f"推理结论: {problem}",
            thought_type=ThoughtType.CONCLUSION,
            confidence=0.75,
            evidence=[],
            dependencies=[t.thought_id for t in thoughts]
        )

        return ReasoningChain(
            chain_id=chain_id,
            problem=problem,
            thoughts=thoughts,
            conclusion=conclusion,
            total_confidence=0.78,
            reasoning_time=0.5
        )

    async def _make_decision(self, analysis: Dict) -> Optional[Decision]:
        """做出决策"""
        # 简化实现：创建一个默认决策
        options = [
            Option(
                option_id="opt_1",
                name="方案A",
                description="推荐方案",
                attributes={"score": 0.8}
            )
        ]

        return Decision(
            decision_id=f"dec_{uuid.uuid4().hex[:8]}",
            options=options,
            selected=options[0],
            criteria=[Criterion(name="效率", weight=0.5, optimize_direction="maximize")],
            confidence=0.75,
            reasoning=None,
            risks=[]
        )

    async def _create_plan(self, problem: str, analysis: Dict) -> Optional[Plan]:
        """创建执行计划"""
        steps = []

        # 根据问题类型创建步骤
        if analysis.get("requires_coordination"):
            steps = [
                Step(
                    step_id="step_1",
                    description="分析任务需求",
                    agent_type="thinker",
                    operation="analyze",
                    parameters={"problem": problem},
                    estimated_duration=1.0
                ),
                Step(
                    step_id="step_2",
                    description="分解并分配子任务",
                    agent_type="thinker",
                    operation="coordinate",
                    parameters={},
                    estimated_duration=2.0
                ),
                Step(
                    step_id="step_3",
                    description="执行并监控",
                    agent_type="thinker",
                    operation="monitor",
                    parameters={},
                    estimated_duration=5.0
                ),
            ]

        return Plan(
            plan_id=f"plan_{uuid.uuid4().hex[:8]}",
            goal=problem,
            steps=steps,
            dependencies={"step_2": ["step_1"], "step_3": ["step_2"]},
            estimated_duration=sum(s.estimated_duration for s in steps),
            strategy=CoordinationStrategy.SEQUENTIAL
        )

    def _reflect_on_thinking(self, session: ThinkingSession) -> Optional[Dict]:
        """反思思考过程"""
        return {
            "reflection_id": f"refl_{uuid.uuid4().hex[:8]}",
            "analysis": f"思考了 {len(session.reasoning_chains)} 条推理链",
            "patterns": ["逻辑推理", "问题分解"],
            "improvement_suggestions": ["可以增加更多证据支撑"]
        }

    def _form_conclusion(self, session: ThinkingSession) -> str:
        """形成结论"""
        parts = [f"问题: {session.problem}"]

        if session.reasoning_chains:
            parts.append(f"推理: {len(session.reasoning_chains)} 条推理链")

        if session.decisions:
            parts.append(f"决策: {len(session.decisions)} 个决策")

        if session.plans:
            parts.append(f"计划: {len(session.plans)} 个执行计划")

        return " | ".join(parts)

    async def coordinate_task(self, task: Dict[str, Any]) -> CoordinationResult:
        """
        协调其他Agent执行任务

        这是思考Agent的核心能力之一。
        """
        if not self.coordinator:
            return CoordinationResult(
                coordination_id="error",
                original_task=str(task),
                success=False,
                error="Coordinator not initialized. Call set_registry() first."
            )

        return await self.coordinator.coordinate_task(task)

    async def process_task(self, task: Task) -> TaskResult:
        """处理任务 - 入口方法"""
        # 更新状态
        self.state = AgentState.PROCESSING

        try:
            # 根据任务类型选择处理方式
            operation = task.operation

            if operation == "think":
                # 思考任务
                session = await self.think(
                    problem=task.parameters.get("problem", ""),
                    context=task.parameters.get("context")
                )

                return TaskResult(
                    task_id=task.task_id,
                    agent_id=self.agent_id,
                    success=True,
                    statistics={"session_id": session.session_id},
                    output_file=None
                )

            elif operation == "coordinate":
                # 协调任务
                result = await self.coordinate_task(task.parameters)

                return TaskResult(
                    task_id=task.task_id,
                    agent_id=self.agent_id,
                    success=result.success,
                    statistics={"coordination_id": result.coordination_id},
                    error=result.error
                )

            elif operation == "analyze":
                # 分析任务
                analysis = await self._analyze_problem(
                    task.parameters.get("problem", ""),
                    task.parameters.get("context")
                )

                return TaskResult(
                    task_id=task.task_id,
                    agent_id=self.agent_id,
                    success=True,
                    statistics=analysis
                )

            else:
                return TaskResult(
                    task_id=task.task_id,
                    agent_id=self.agent_id,
                    success=False,
                    error=f"Unknown operation: {operation}"
                )

        except Exception as e:
            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=False,
                error=str(e)
            )
        finally:
            self.state = AgentState.IDLE

    async def get_capabilities(self) -> List[AgentCapability]:
        """获取能力列表"""
        return [
            AgentCapability(
                name="deep_thinking",
                description="深度思考和推理能力",
                supported_operations=["think", "analyze", "reason"]
            ),
            AgentCapability(
                name="coordination",
                description="多Agent协调能力",
                supported_operations=["coordinate", "plan", "assign"]
            ),
            AgentCapability(
                name="decision_making",
                description="决策支持能力",
                supported_operations=["decide", "evaluate"]
            )
        ]

    def get_info(self) -> Dict[str, Any]:
        """获取Agent信息"""
        info = super().get_info()
        info["thinking_mode"] = self.thinking_mode.value
        info["capabilities"].extend([
            {"name": "深度推理", "description": "多层次分析问题"},
            {"name": "决策支持", "description": "基于证据做决策"},
            {"name": "计划制定", "description": "分解复杂任务"},
            {"name": "Agent协调", "description": "协调多Agent协作"}
        ])
        return info

    # ==================== 通信方法 ====================

    async def send_message(
        self,
        receiver: str,
        message_type: str,
        payload: Dict[str, Any],
        priority: str = "normal"
    ):
        """
        发送消息给其他Agent

        Args:
            receiver: 接收者Agent ID，"*"表示广播
            message_type: 消息类型
            payload: 消息内容
            priority: 优先级 (low, normal, high, urgent)

        Returns:
            发送的消息对象
        """
        if not self.communicator:
            raise RuntimeError("Communicator not initialized. Call initialize() first.")

        return await self.communicator.send(
            receiver=receiver,
            message_type=message_type,
            payload=payload,
            priority=priority
        )

    async def broadcast(
        self,
        message_type: str,
        payload: Dict[str, Any],
        priority: str = "normal"
    ):
        """
        广播消息给所有Agent

        Args:
            message_type: 消息类型
            payload: 消息内容
            priority: 优先级

        Returns:
            发送的消息对象
        """
        return await self.send_message(
            receiver="*",
            message_type=message_type,
            payload=payload,
            priority=priority
        )

    async def receive_messages(self) -> List[Any]:
        """
        接收消息

        Returns:
            收到的消息列表
        """
        if not self.communicator:
            raise RuntimeError("Communicator not initialized. Call initialize() first.")

        return await self.communicator.receive()

    async def send_heartbeat(self) -> bool:
        """
        发送心跳到注册中心

        Returns:
            是否成功
        """
        if not self.registry:
            return False

        return await self.registry.heartbeat(self.agent_id)

    # ==================== 发现方法 ====================

    def find_agent_for_operation(self, operation: str) -> Optional[Any]:
        """
        找能执行特定操作的Agent

        Args:
            operation: 操作名称

        Returns:
            Agent信息或None
        """
        if not self.registry:
            return None

        agents = self.registry.find_agents_by_operation(operation)
        if agents:
            # 优先选择健康的Agent，排除自己
            for agent in agents:
                if agent.agent_id != self.agent_id and agent.is_healthy():
                    return agent
            # 如果没有其他健康Agent，返回第一个
            return agents[0] if agents else None
        return None

    def find_agents_for_capability(self, capability: str) -> List[Any]:
        """
        找具有特定能力的所有Agent

        Args:
            capability: 能力名称

        Returns:
            Agent信息列表
        """
        if not self.registry:
            return []

        return self.registry.find_agents_by_capability(capability)

    def list_available_agents(self) -> List[Any]:
        """
        列出所有可用的Agent

        Returns:
            所有健康Agent列表
        """
        if not self.registry:
            return []

        return self.registry.list_healthy_agents()
