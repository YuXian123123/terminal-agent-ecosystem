"""思考模块核心类型测试

测试思考Agent所需的所有核心数据结构。
"""

import pytest
from datetime import datetime

from src.core.thinking.types import (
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
    Evidence,
    Risk,
    CoordinationStrategy,
    SubTaskAssignment,
    CoordinationResult,
)


class TestThought:
    """测试思考单元"""

    def test_create_thought(self):
        """测试创建思考单元"""
        thought = Thought(
            thought_id="thought_001",
            content="这是一个推理结论",
            thought_type=ThoughtType.INFERENCE,
            confidence=0.85,
            evidence=[],
            dependencies=[]
        )

        assert thought.thought_id == "thought_001"
        assert thought.content == "这是一个推理结论"
        assert thought.thought_type == ThoughtType.INFERENCE
        assert thought.confidence == 0.85

    def test_thought_types(self):
        """测试思考类型枚举"""
        assert ThoughtType.INFERENCE.value == "inference"
        assert ThoughtType.HYPOTHESIS.value == "hypothesis"
        assert ThoughtType.QUESTION.value == "question"
        assert ThoughtType.CONCLUSION.value == "conclusion"

    def test_thought_with_evidence(self):
        """测试带证据的思考"""
        evidence = Evidence(
            source="数据分析结果",
            content="缺失率为15%",
            relevance=0.9
        )

        thought = Thought(
            thought_id="thought_002",
            content="数据存在缺失问题",
            thought_type=ThoughtType.INFERENCE,
            confidence=0.9,
            evidence=[evidence],
            dependencies=[]
        )

        assert len(thought.evidence) == 1
        assert thought.evidence[0].source == "数据分析结果"


class TestReasoningChain:
    """测试推理链"""

    def test_create_reasoning_chain(self):
        """测试创建推理链"""
        thoughts = [
            Thought(
                thought_id=f"thought_{i}",
                content=f"思考步骤 {i}",
                thought_type=ThoughtType.INFERENCE,
                confidence=0.8,
                evidence=[],
                dependencies=[]
            )
            for i in range(3)
        ]

        conclusion = Thought(
            thought_id="conclusion",
            content="最终结论",
            thought_type=ThoughtType.CONCLUSION,
            confidence=0.85,
            evidence=[],
            dependencies=["thought_0", "thought_1", "thought_2"]
        )

        chain = ReasoningChain(
            chain_id="chain_001",
            problem="分析数据质量",
            thoughts=thoughts,
            conclusion=conclusion,
            total_confidence=0.82,
            reasoning_time=1.5
        )

        assert chain.chain_id == "chain_001"
        assert len(chain.thoughts) == 3
        assert chain.conclusion.content == "最终结论"
        assert chain.total_confidence == 0.82


class TestDecision:
    """测试决策"""

    def test_create_option(self):
        """测试创建选项"""
        option = Option(
            option_id="opt_001",
            name="选项A",
            description="第一个选项",
            attributes={"cost": 100, "time": 5}
        )

        assert option.option_id == "opt_001"
        assert option.name == "选项A"
        assert option.attributes["cost"] == 100

    def test_create_criterion(self):
        """测试创建评判标准"""
        criterion = Criterion(
            name="成本",
            weight=0.6,
            optimize_direction="minimize"  # 最小化
        )

        assert criterion.name == "成本"
        assert criterion.weight == 0.6
        assert criterion.optimize_direction == "minimize"

    def test_create_decision(self):
        """测试创建决策"""
        options = [
            Option(option_id="opt_1", name="方案A", description="方案A"),
            Option(option_id="opt_2", name="方案B", description="方案B"),
        ]

        selected = options[0]

        decision = Decision(
            decision_id="dec_001",
            options=options,
            selected=selected,
            criteria=[
                Criterion(name="效率", weight=0.7, optimize_direction="maximize")
            ],
            confidence=0.85,
            reasoning=None,
            risks=[]
        )

        assert decision.decision_id == "dec_001"
        assert decision.selected.name == "方案A"
        assert decision.confidence == 0.85

    def test_decision_with_risks(self):
        """测试带风险评估的决策"""
        risk = Risk(
            risk_id="risk_001",
            description="可能的延迟风险",
            probability=0.3,
            impact="medium",
            mitigation="增加缓冲时间"
        )

        decision = Decision(
            decision_id="dec_002",
            options=[],
            selected=None,
            criteria=[],
            confidence=0.7,
            reasoning=None,
            risks=[risk]
        )

        assert len(decision.risks) == 1
        assert decision.risks[0].probability == 0.3


class TestPlan:
    """测试执行计划"""

    def test_create_step(self):
        """测试创建步骤"""
        step = Step(
            step_id="step_001",
            description="读取数据文件",
            agent_type="reader",
            operation="read",
            parameters={"file": "data.csv"},
            estimated_duration=2.0,
            status="pending"
        )

        assert step.step_id == "step_001"
        assert step.description == "读取数据文件"
        assert step.agent_type == "reader"

    def test_create_plan(self):
        """测试创建执行计划"""
        steps = [
            Step(
                step_id="step_1",
                description="步骤1",
                agent_type="reader",
                operation="read",
                parameters={},
                estimated_duration=1.0,
                status="pending"
            ),
            Step(
                step_id="step_2",
                description="步骤2",
                agent_type="cleaner",
                operation="clean",
                parameters={},
                estimated_duration=2.0,
                status="pending"
            ),
        ]

        plan = Plan(
            plan_id="plan_001",
            goal="处理数据文件",
            steps=steps,
            dependencies={"step_2": ["step_1"]},
            estimated_duration=3.0,
            required_resources=["data.csv"],
            backup_plan=None,
            strategy=CoordinationStrategy.SEQUENTIAL
        )

        assert plan.plan_id == "plan_001"
        assert len(plan.steps) == 2
        assert plan.dependencies["step_2"] == ["step_1"]
        assert plan.estimated_duration == 3.0


class TestThinkingSession:
    """测试思考会话"""

    def test_create_session(self):
        """测试创建思考会话"""
        session = ThinkingSession(
            session_id="session_001",
            problem="如何优化数据处理流程",
            context={"data_size": "large"},
            reasoning_chains=[],
            decisions=[],
            plans=[],
            reflections=[],
            conclusion=None,
            thinking_mode=ThinkingMode.ANALYTICAL
        )

        assert session.session_id == "session_001"
        assert session.problem == "如何优化数据处理流程"
        assert session.thinking_mode == ThinkingMode.ANALYTICAL


class TestThinkingModes:
    """测试思考模式"""

    def test_thinking_modes(self):
        """测试思考模式枚举"""
        modes = [
            ThinkingMode.ANALYTICAL,
            ThinkingMode.INTUITIVE,
            ThinkingMode.CREATIVE,
            ThinkingMode.CRITICAL,
            ThinkingMode.SYSTEMS,
            ThinkingMode.STRATEGIC,
        ]

        for mode in modes:
            assert mode.value is not None

    def test_thinking_mode_values(self):
        """测试思考模式值"""
        assert ThinkingMode.ANALYTICAL.value == "analytical"
        assert ThinkingMode.INTUITIVE.value == "intuitive"
        assert ThinkingMode.CREATIVE.value == "creative"


class TestCoordinationTypes:
    """测试协调相关类型"""

    def test_coordination_strategy(self):
        """测试协调策略"""
        strategies = [
            CoordinationStrategy.SEQUENTIAL,
            CoordinationStrategy.PARALLEL,
            CoordinationStrategy.CONDITIONAL,
            CoordinationStrategy.ITERATIVE,
            CoordinationStrategy.ADAPTIVE,
        ]

        for strategy in strategies:
            assert strategy.value is not None

    def test_subtask_assignment(self):
        """测试子任务分配"""
        assignment = SubTaskAssignment(
            subtask_id="sub_001",
            agent_id="reader_001",
            operation="read",
            parameters={"file": "data.csv"},
            dependencies=[],
            status="assigned"
        )

        assert assignment.subtask_id == "sub_001"
        assert assignment.agent_id == "reader_001"
        assert assignment.status == "assigned"

    def test_coordination_result(self):
        """测试协调结果"""
        result = CoordinationResult(
            coordination_id="coord_001",
            original_task="处理数据",
            subtask_results={"reader": {"success": True}},
            final_result={"status": "completed"},
            success=True,
            total_duration=5.0,
            agents_used=["reader_001", "cleaner_001"]
        )

        assert result.success is True
        assert len(result.agents_used) == 2
