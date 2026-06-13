"""全系统 Agent 联合测试

将知识黑洞 NLU 系统与项目中所有其他 Agent 联合工作：
- ThinkingAgent (思考/推理)
- DataCleaningAgent (数据清洗)
- DataAnalysisAgent (数据分析)
- NLUAgent (自然语言理解)
- AgentRegistry (注册中心)
- Communication System (通信系统)

工作流程：
1. 用户输入 -> NLUAgent -> 意图识别
2. ThinkingAgent -> 推理决策
3. DataCleaningAgent/DataAnalysisAgent -> 执行任务
4. 知识黑洞系统 -> 持续学习
"""

import asyncio
import sys
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime

# Windows encoding fix
if sys.platform == 'win32':
    import io
    if not isinstance(sys.stdout, io.TextIOWrapper) or sys.stdout.encoding != 'utf-8':
        try:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        except (ValueError, AttributeError):
            pass

# Add project root to path
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import numpy as np

# 导入所有 Agent
from src.core.agent_base import ExpertAgent
from src.core.agent_registry import AgentRegistry, RegistryConfig
from src.core.types import AgentCapability, Task, TaskResult, AgentState
from src.core.learning_system import LearningAgent
from src.core.communication import MessageType, MessagePriority, AgentMessage

# 导入知识黑洞 NLU 系统
from src.core.nlu.probabilistic.knowledge_blackhole_nlu import KnowledgeBlackHoleNLUSystem


@dataclass
class UnifiedTask:
    """统一任务格式"""
    task_id: str
    task_type: str
    input_text: str
    intent: Optional[str] = None
    entities: List[Dict] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    priority: int = 5


class KnowledgeBlackHoleNLUAgent(ExpertAgent, LearningAgent):
    """知识黑洞 NLU Agent

    将知识黑洞 NLU 系统封装为标准 Agent
    """

    def __init__(
        self,
        agent_id: str = "kbh_nlu_001",
        name: str = "知识黑洞理解专家",
    ):
        ExpertAgent.__init__(self, agent_id, name)
        LearningAgent.__init__(self, agent_id, memory_path=f"experiences/{agent_id}")

        # 知识黑洞系统
        self.kbh_system = KnowledgeBlackHoleNLUSystem(
            use_layered=True,
            use_word_vectors=True,
            use_reasoning_chain=True,
            vector_dim=50,
        )

        self._initialized = False

    async def initialize(self) -> None:
        """初始化"""
        if not self._initialized:
            # 初始训练数据
            initial_data = [
                ("分析销售数据", "analyze", []),
                ("统计用户数量", "analyze", []),
                ("清洗数据", "clean", []),
                ("清理重复项", "clean", []),
                ("读取文件", "read", []),
                ("加载配置", "read", []),
                ("生成报告", "report", []),
                ("创建报表", "report", []),
                ("查询用户", "query", []),
                ("搜索记录", "query", []),
            ]
            self.kbh_system.learn(initial_data)
            self._initialized = True

    async def process_task(self, task: Task) -> TaskResult:
        """处理任务"""
        await self.initialize()

        operation = task.operation
        params = task.parameters

        if operation == "understand":
            text = params.get("text", "")
            use_reasoning = params.get("use_reasoning", True)
            result = self.kbh_system.understand(text, use_reasoning=use_reasoning)

            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=True,
                statistics=result
            )

        elif operation == "reason":
            text = params.get("text", "")
            chain = self.kbh_system.reason(text)

            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=True,
                statistics={
                    "query": chain.query,
                    "steps": [s.to_dict() for s in chain.steps],
                    "final_result": chain.final_result,
                    "confidence": chain.compute_total_confidence(),
                }
            )

        elif operation == "learn":
            texts = params.get("texts", [])
            labels = params.get("labels", [])
            training_data = [(t, l, []) for t, l in zip(texts, labels)]
            self.kbh_system.learn(training_data)

            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=True,
                statistics={"learned": len(training_data)}
            )

        elif operation == "feedback":
            text = params.get("text", "")
            correct_intent = params.get("correct_intent", "")
            self.kbh_system.feedback(text, correct_intent)

            # 记录经验
            self.record_experience({
                "text": text,
                "intent": correct_intent,
                "timestamp": datetime.now().isoformat(),
            })

            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=True,
                statistics={"feedback_recorded": True}
            )

        elif operation == "explain":
            text = params.get("text", "")
            explanation = self.kbh_system.explain(text)

            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=True,
                statistics={"explanation": explanation}
            )

        return TaskResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            success=False,
            error=f"Unknown operation: {operation}"
        )

    def get_capabilities(self) -> List[AgentCapability]:
        """获取能力"""
        return [
            AgentCapability(
                name="natural_language_understanding",
                description="基于知识黑洞的自然语言理解",
                operations=["understand", "reason", "learn", "feedback", "explain"]
            )
        ]

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return self.kbh_system.get_stats()


class DataCleaningAgent(ExpertAgent):
    """数据清洗 Agent"""

    def __init__(self, agent_id: str = "cleaner_001", name: str = "数据清洗专家"):
        super().__init__(agent_id, name)
        self._initialized = False

    async def initialize(self) -> None:
        self._initialized = True

    async def process_task(self, task: Task) -> TaskResult:
        operation = task.operation
        params = task.parameters

        if operation == "clean_data":
            data = params.get("data", [])
            # 模拟数据清洗
            cleaned = [d for d in data if d]  # 移除空值
            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=True,
                statistics={"cleaned_count": len(cleaned), "removed": len(data) - len(cleaned)}
            )

        elif operation == "remove_duplicates":
            data = params.get("data", [])
            unique = list(set(str(d) for d in data))
            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=True,
                statistics={"unique_count": len(unique), "duplicates_removed": len(data) - len(unique)}
            )

        return TaskResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            success=False,
            error=f"Unknown operation: {operation}"
        )

    def get_capabilities(self) -> List[AgentCapability]:
        return [
            AgentCapability(
                name="data_cleaning",
                description="数据清洗和处理",
                operations=["clean_data", "remove_duplicates", "detect_outliers"]
            )
        ]


class DataAnalysisAgent(ExpertAgent):
    """数据分析 Agent"""

    def __init__(self, agent_id: str = "analyzer_001", name: str = "数据分析专家"):
        super().__init__(agent_id, name)
        self._initialized = False

    async def initialize(self) -> None:
        self._initialized = True

    async def process_task(self, task: Task) -> TaskResult:
        operation = task.operation
        params = task.parameters

        if operation == "analyze_data":
            data = params.get("data", [])
            # 简单统计分析
            if isinstance(data, list) and len(data) > 0:
                numeric = [d for d in data if isinstance(d, (int, float))]
                if numeric:
                    result = {
                        "count": len(data),
                        "numeric_count": len(numeric),
                        "mean": np.mean(numeric),
                        "std": np.std(numeric),
                        "min": min(numeric),
                        "max": max(numeric),
                    }
                else:
                    result = {"count": len(data), "type": "non-numeric"}
            else:
                result = {"count": 0}

            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=True,
                statistics=result
            )

        elif operation == "generate_report":
            analysis_result = params.get("analysis_result", {})
            report = f"""# 数据分析报告

生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 统计摘要
- 数据条数: {analysis_result.get('count', 'N/A')}
- 数值数量: {analysis_result.get('numeric_count', 'N/A')}
- 平均值: {analysis_result.get('mean', 'N/A')}
- 标准差: {analysis_result.get('std', 'N/A')}
- 最小值: {analysis_result.get('min', 'N/A')}
- 最大值: {analysis_result.get('max', 'N/A')}
"""
            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=True,
                statistics={"report": report}
            )

        return TaskResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            success=False,
            error=f"Unknown operation: {operation}"
        )

    def get_capabilities(self) -> List[AgentCapability]:
        return [
            AgentCapability(
                name="data_analysis",
                description="数据分析和统计",
                operations=["analyze_data", "generate_report", "correlation_analysis"]
            )
        ]


class ThinkingAgent(ExpertAgent, LearningAgent):
    """思考 Agent - 协调其他 Agent"""

    def __init__(self, agent_id: str = "thinker_001", name: str = "思考协调专家"):
        ExpertAgent.__init__(self, agent_id, name)
        LearningAgent.__init__(self, agent_id, memory_path=f"experiences/{agent_id}")
        self.registry: Optional[AgentRegistry] = None
        self._initialized = False

    def set_registry(self, registry: AgentRegistry):
        """设置注册中心"""
        self.registry = registry

    async def initialize(self) -> None:
        self._initialized = True

    async def process_task(self, task: Task) -> TaskResult:
        operation = task.operation
        params = task.parameters

        if operation == "coordinate":
            # 协调任务
            user_input = params.get("user_input", "")
            intent = params.get("intent", "")
            context = params.get("context", {})

            # 根据意图选择执行策略
            plan = self._create_execution_plan(intent, context)

            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=True,
                statistics={"plan": plan, "intent": intent}
            )

        elif operation == "decide":
            options = params.get("options", [])
            criteria = params.get("criteria", [])

            # 简单决策
            if options:
                best = max(options, key=lambda x: x.get("score", 0))
                return TaskResult(
                    task_id=task.task_id,
                    agent_id=self.agent_id,
                    success=True,
                    statistics={"decision": best}
                )

        return TaskResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            success=False,
            error=f"Unknown operation: {operation}"
        )

    def _create_execution_plan(self, intent: str, context: Dict) -> List[Dict]:
        """创建执行计划"""
        plan_map = {
            "analyze": [
                {"agent": "analyzer_001", "operation": "analyze_data"},
                {"agent": "analyzer_001", "operation": "generate_report"},
            ],
            "clean": [
                {"agent": "cleaner_001", "operation": "clean_data"},
                {"agent": "cleaner_001", "operation": "remove_duplicates"},
            ],
            "read": [
                {"agent": "analyzer_001", "operation": "analyze_data"},
            ],
            "report": [
                {"agent": "analyzer_001", "operation": "generate_report"},
            ],
            "query": [
                {"agent": "analyzer_001", "operation": "analyze_data"},
            ],
        }

        return plan_map.get(intent, [])

    def get_capabilities(self) -> List[AgentCapability]:
        return [
            AgentCapability(
                name="thinking_coordination",
                description="推理和协调能力",
                operations=["coordinate", "decide", "plan", "reflect"]
            )
        ]


class MultiAgentSystem:
    """多 Agent 系统"""

    def __init__(self):
        # 注册中心
        self.registry = AgentRegistry(RegistryConfig(
            heartbeat_timeout_seconds=60.0,
            max_agents=20,
        ))

        # Agents
        self.nlu_agent: Optional[KnowledgeBlackHoleNLUAgent] = None
        self.thinking_agent: Optional[ThinkingAgent] = None
        self.cleaning_agent: Optional[DataCleaningAgent] = None
        self.analysis_agent: Optional[DataAnalysisAgent] = None

        # 初始化标志
        self._initialized = False

    async def initialize(self):
        """初始化系统"""
        if self._initialized:
            return

        # 创建 Agents
        self.nlu_agent = KnowledgeBlackHoleNLUAgent()
        self.thinking_agent = ThinkingAgent()
        self.cleaning_agent = DataCleaningAgent()
        self.analysis_agent = DataAnalysisAgent()

        # 设置注册中心
        self.thinking_agent.set_registry(self.registry)

        # 注册 Agents
        await self.registry.register(self.nlu_agent)
        await self.registry.register(self.thinking_agent)
        await self.registry.register(self.cleaning_agent)
        await self.registry.register(self.analysis_agent)

        self._initialized = True

    async def process_user_input(self, user_input: str) -> Dict[str, Any]:
        """处理用户输入"""
        await self.initialize()

        result = {
            "user_input": user_input,
            "pipeline": [],
            "final_result": None,
        }

        # 1. NLU 理解
        understand_task = Task(
            task_id="task_001",
            agent_id="nlu_001",
            operation="understand",
            parameters={"text": user_input, "use_reasoning": True}
        )
        nlu_result = await self.nlu_agent.process_task(understand_task)
        result["pipeline"].append({
            "stage": "nlu_understand",
            "agent": "nlu_agent",
            "result": nlu_result.statistics
        })

        intent = nlu_result.statistics.get("intent", "unknown")
        confidence = nlu_result.statistics.get("confidence", 0.0)

        # 2. Thinking 协调
        coordinate_task = Task(
            task_id="task_002",
            agent_id="thinker_001",
            operation="coordinate",
            parameters={
                "user_input": user_input,
                "intent": intent,
                "context": {"confidence": confidence}
            }
        )
        think_result = await self.thinking_agent.process_task(coordinate_task)
        result["pipeline"].append({
            "stage": "thinking_coordinate",
            "agent": "thinking_agent",
            "result": think_result.statistics
        })

        # 3. 执行计划
        plan = think_result.statistics.get("plan", [])
        execution_results = []

        for step in plan:
            agent_id = step.get("agent")
            operation = step.get("operation")

            # 执行任务
            if agent_id == "cleaner_001":
                task = Task(
                    task_id=f"task_exec_{len(execution_results)}",
                    agent_id=agent_id,
                    operation=operation,
                    parameters={"data": [1, 2, 3, 4, 5]}  # 示例数据
                )
                exec_result = await self.cleaning_agent.process_task(task)
                execution_results.append({
                    "agent": agent_id,
                    "operation": operation,
                    "result": exec_result.statistics
                })

            elif agent_id == "analyzer_001":
                task = Task(
                    task_id=f"task_exec_{len(execution_results)}",
                    agent_id=agent_id,
                    operation=operation,
                    parameters={"data": [10, 20, 30, 40, 50]}  # 示例数据
                )
                exec_result = await self.analysis_agent.process_task(task)
                execution_results.append({
                    "agent": agent_id,
                    "operation": operation,
                    "result": exec_result.statistics
                })

        result["pipeline"].append({
            "stage": "execution",
            "results": execution_results
        })

        # 4. 生成最终结果
        result["final_result"] = {
            "intent": intent,
            "confidence": confidence,
            "reasoning_steps": nlu_result.statistics.get("reasoning_chain", {}).get("num_steps", 0),
            "execution_count": len(execution_results),
            "summary": self._generate_summary(intent, execution_results)
        }

        # 5. 记录经验用于学习
        self.nlu_agent.record_experience(
            task_type="nlu_understand",
            input_pattern={"text": user_input},
            action_taken=f"recognized_intent:{intent}",
            result="success" if confidence > 0.5 else "low_confidence",
            confidence=confidence,
            lessons=[],
            context={"intent": intent}
        )

        return result

    def _generate_summary(self, intent: str, execution_results: List) -> str:
        """生成结果摘要"""
        intent_names = {
            "analyze": "数据分析",
            "clean": "数据清洗",
            "read": "数据读取",
            "report": "报告生成",
            "query": "数据查询",
        }

        intent_name = intent_names.get(intent, intent)
        exec_count = len(execution_results)

        return f"已执行 {intent_name} 任务，共 {exec_count} 个步骤完成。"

    def get_system_stats(self) -> Dict[str, Any]:
        """获取系统统计"""
        return {
            "agents_registered": len(self.registry._agents),
            "nlu_stats": self.nlu_agent.get_stats() if self.nlu_agent else {},
            "agents": list(self.registry._agents.keys()),
        }


async def main():
    """主函数"""
    output = []
    output.append("=" * 70)
    output.append("全系统 Agent 联合测试")
    output.append("=" * 70)

    # 创建系统
    output.append("\n[1] 初始化多 Agent 系统")
    system = MultiAgentSystem()
    await system.initialize()

    stats = system.get_system_stats()
    output.append(f"  注册的 Agent 数: {stats['agents_registered']}")
    output.append(f"  Agent 列表: {stats['agents']}")

    # 测试用例
    test_cases = [
        "分析销售数据",
        "清洗用户数据",
        "生成月度报告",
        "查询销售记录",
        "读取配置文件",
    ]

    output.append("\n" + "=" * 70)
    output.append("[2] 处理测试用例")

    for test_input in test_cases:
        output.append(f"\n  输入: '{test_input}'")
        result = await system.process_user_input(test_input)

        output.append(f"    意图: {result['final_result']['intent']}")
        output.append(f"    置信度: {result['final_result']['confidence']:.2%}")
        output.append(f"    推理步骤: {result['final_result']['reasoning_steps']}")
        output.append(f"    执行步骤: {result['final_result']['execution_count']}")
        output.append(f"    摘要: {result['final_result']['summary']}")

        # 显示 Pipeline 详情
        output.append(f"    Pipeline:")
        for step in result['pipeline']:
            stage = step.get('stage', 'unknown')
            if stage == 'nlu_understand':
                output.append(f"      - NLU: {step['result'].get('intent', 'N/A')}")
            elif stage == 'thinking_coordinate':
                plan_count = len(step['result'].get('plan', []))
                output.append(f"      - Thinking: 规划了 {plan_count} 个执行步骤")
            elif stage == 'execution':
                for exec_r in step.get('results', []):
                    output.append(f"      - 执行: {exec_r['agent']}.{exec_r['operation']}")

    # 显示学习统计
    output.append("\n" + "=" * 70)
    output.append("[3] 学习统计")

    nlu_stats = system.nlu_agent.get_stats()
    output.append(f"  知识点数: {nlu_stats.get('n_knowledge_points', 0)}")
    output.append(f"  意图数: {nlu_stats.get('n_intents', 0)}")
    output.append(f"  词汇表大小: {nlu_stats.get('vocabulary_size', 0)}")

    # 经验记录
    experiences = system.nlu_agent.get_learning_stats()
    output.append(f"  经验记录数: {experiences.get('total_experiences', 0)}")

    # 总结
    output.append("\n" + "=" * 70)
    output.append("总结")
    output.append("=" * 70)
    output.append("""
多 Agent 联合工作流程:

1. 用户输入 → NLUAgent
   - 知识黑洞引擎理解意图
   - 推理链分析语义
   - 词向量计算相似度

2. ThinkingAgent 协调
   - 根据意图制定执行计划
   - 分配任务给专业 Agent

3. 专业 Agent 执行
   - DataCleaningAgent: 数据清洗
   - DataAnalysisAgent: 数据分析

4. 学习反馈
   - 记录每次处理经验
   - 持续改进理解能力

架构特点:
- AgentRegistry: 统一注册发现
- 标准化接口: Task/TaskResult
- 学习能力: LearningAgent 基类
- 物理驱动: 知识黑洞引擎
""")

    # 输出结果
    output_text = "\n".join(output)

    # 保存到文件
    output_file = "multi_agent_system_test_output.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(output_text)

    # 显示结果
    os.system(f"type {output_file}")


if __name__ == "__main__":
    asyncio.run(main())
