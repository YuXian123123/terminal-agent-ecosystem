"""思考模块核心类型定义

定义思考Agent所需的所有核心数据结构。
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Any


class ThoughtType(Enum):
    """思考类型"""
    INFERENCE = "inference"      # 推论：从已知推导出的结论
    HYPOTHESIS = "hypothesis"    # 假设：需要验证的猜想
    QUESTION = "question"        # 问题：需要解答的疑问
    CONCLUSION = "conclusion"    # 结论：最终确定的结果


class ThinkingMode(Enum):
    """思考模式"""
    ANALYTICAL = "analytical"    # 分析型：逻辑分解、逐步推理
    INTUITIVE = "intuitive"      # 直觉型：模式匹配、快速判断
    CREATIVE = "creative"        # 创造型：发散思维、创新方案
    CRITICAL = "critical"        # 批判型：质疑假设、寻找漏洞
    SYSTEMS = "systems"          # 系统型：全局视角、关联分析
    STRATEGIC = "strategic"      # 战略型：长远规划、资源优化


class CoordinationStrategy(Enum):
    """协调策略"""
    SEQUENTIAL = "sequential"     # 顺序执行：步骤依次执行
    PARALLEL = "parallel"         # 并行执行：独立任务同时执行
    CONDITIONAL = "conditional"   # 条件执行：根据上一步结果决定
    ITERATIVE = "iterative"       # 迭代执行：循环直到满足条件
    ADAPTIVE = "adaptive"         # 自适应执行：根据情况动态调整


@dataclass
class Evidence:
    """证据"""
    source: str                    # 证据来源
    content: str                   # 证据内容
    relevance: float               # 相关性 0-1


@dataclass
class Thought:
    """思考单元"""
    thought_id: str
    content: str
    thought_type: ThoughtType
    confidence: float              # 置信度 0-1
    evidence: List[Evidence] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)  # 依赖的其他思考ID
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def add_evidence(self, evidence: Evidence):
        """添加证据"""
        self.evidence.append(evidence)


@dataclass
class ReasoningChain:
    """推理链"""
    chain_id: str
    problem: str
    thoughts: List[Thought]
    conclusion: Thought
    total_confidence: float
    reasoning_time: float          # 推理耗时（秒）
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class Option:
    """选项"""
    option_id: str
    name: str
    description: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    score: float = 0.0


@dataclass
class Criterion:
    """评判标准"""
    name: str
    weight: float                  # 权重 0-1
    optimize_direction: str = "maximize"  # maximize 或 minimize


@dataclass
class Risk:
    """风险"""
    risk_id: str
    description: str
    probability: float             # 概率 0-1
    impact: str                    # low, medium, high
    mitigation: str = ""           # 缓解措施


@dataclass
class Decision:
    """决策"""
    decision_id: str
    options: List[Option]
    selected: Optional[Option]
    criteria: List[Criterion]
    confidence: float
    reasoning: Optional[ReasoningChain] = None
    risks: List[Risk] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class Step:
    """执行步骤"""
    step_id: str
    description: str
    agent_type: str                # 执行的Agent类型
    operation: str                 # 操作名称
    parameters: Dict[str, Any] = field(default_factory=dict)
    estimated_duration: float = 0.0
    actual_duration: float = 0.0
    status: str = "pending"        # pending, running, completed, failed
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


@dataclass
class Plan:
    """执行计划"""
    plan_id: str
    goal: str
    steps: List[Step]
    dependencies: Dict[str, List[str]] = field(default_factory=dict)  # step_id -> [依赖的step_ids]
    estimated_duration: float = 0.0
    required_resources: List[str] = field(default_factory=list)
    backup_plan: Optional['Plan'] = None
    strategy: CoordinationStrategy = CoordinationStrategy.SEQUENTIAL
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def get_execution_order(self) -> List[str]:
        """获取执行顺序（拓扑排序）"""
        # 简单实现：按照依赖关系排序
        ordered = []
        remaining = {step.step_id for step in self.steps}

        while remaining:
            # 找到没有未满足依赖的步骤
            ready = [
                sid for sid in remaining
                if all(dep in ordered for dep in self.dependencies.get(sid, []))
            ]

            if not ready:
                # 循环依赖，按顺序添加剩余
                ready = list(remaining)

            ordered.extend(ready)
            remaining -= set(ready)

        return ordered


@dataclass
class SubTaskAssignment:
    """子任务分配"""
    subtask_id: str
    agent_id: str
    operation: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    status: str = "assigned"       # assigned, running, completed, failed
    result: Optional[Dict[str, Any]] = None


@dataclass
class CoordinationResult:
    """协调结果"""
    coordination_id: str
    original_task: str
    subtask_results: Dict[str, Any] = field(default_factory=dict)
    final_result: Optional[Dict[str, Any]] = None
    success: bool = True
    total_duration: float = 0.0
    agents_used: List[str] = field(default_factory=list)
    error: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class ThinkingSession:
    """思考会话"""
    session_id: str
    problem: str
    context: Dict[str, Any] = field(default_factory=dict)
    reasoning_chains: List[ReasoningChain] = field(default_factory=list)
    decisions: List[Decision] = field(default_factory=list)
    plans: List[Plan] = field(default_factory=list)
    reflections: List[Any] = field(default_factory=list)  # Reflection from learning_system
    conclusion: Optional[str] = None
    thinking_mode: ThinkingMode = ThinkingMode.ANALYTICAL
    started_at: str = field(default_factory=lambda: datetime.now().isoformat())
    completed_at: Optional[str] = None

    def add_reasoning_chain(self, chain: ReasoningChain):
        """添加推理链"""
        self.reasoning_chains.append(chain)

    def add_decision(self, decision: Decision):
        """添加决策"""
        self.decisions.append(decision)

    def add_plan(self, plan: Plan):
        """添加计划"""
        self.plans.append(plan)

    def finalize(self, conclusion: str):
        """完成会话"""
        self.conclusion = conclusion
        self.completed_at = datetime.now().isoformat()


@dataclass
class MemoryItem:
    """工作记忆项"""
    item_id: str
    content: str
    item_type: str                 # fact, goal, context, etc.
    relevance: float = 1.0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


# 类型别名
ProblemType = str
AgentType = str
OperationName = str
