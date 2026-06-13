# 智能体学习与反思系统

## 概述

每个智能体都具备独立的学习和反思能力，能够：
1. 从每次任务执行中学习
2. 记忆成功的处理模式
3. 反思失败原因并改进
4. 持续优化处理策略

## 核心组件

### 1. ExperienceMemory (经验记忆系统)

负责存储和检索智能体的所有执行经验。

```python
from src.core.learning_system import ExperienceMemory

memory = ExperienceMemory("experiences/agent_001")

# 记录经验
experience = Experience(
    experience_id="exp_001",
    timestamp="2024-01-01T12:00:00",
    task_type="clean_data",
    input_pattern={"rows": 100, "columns": 5},
    action_taken="smart_clean",
    result="success",
    confidence=0.95,
    lessons_learned=["成功处理缺失值"],
    context={"quality_score": 95}
)
memory.record_experience(experience)

# 查找相似经验
similar = memory.find_similar_experiences("clean_data", {"rows": 90})
```

### 2. ReflectionEngine (反思引擎)

分析成功和失败的模式，提出改进建议。

```python
from src.core.learning_system import ReflectionEngine

engine = ReflectionEngine(memory)

# 对单个经验反思
reflection = engine.reflect_on_experience(experience)
print(reflection.analysis)      # 分析结果
print(reflection.solution_proposed)  # 改进建议

# 批量反思
reflections = engine.reflect_on_batch(experiences)
```

### 3. LearningAgent (学习智能体基类)

所有学习智能体的基类，提供统一的学习接口。

```python
from src.core.learning_system import LearningAgent

class MyLearningAgent(LearningAgent):
    def __init__(self, agent_id: str):
        super().__init__(agent_id, memory_path=f"experiences/{agent_id}")

    async def process_task(self, task):
        # 1. 从过去学习
        input_pattern = self._extract_pattern(task)
        past_learning = self.learn_from_past(task.operation, input_pattern)

        # 2. 执行任务
        result = await self._execute_task(task)

        # 3. 记录经验
        self.record_experience(
            task_type=task.operation,
            input_pattern=input_pattern,
            action_taken="processed",
            result="success" if result.success else "failure",
            confidence=0.9,
            lessons=[...]
        )

        return result
```

## 学习智能体列表

### 1. LearningDataCleaningAgent

具备学习能力的数据清洗智能体。

```python
from src.agents.learning_data_cleaning_agent import LearningDataCleaningAgent

agent = LearningDataCleaningAgent("cleaning_agent_001")
await agent.initialize()

# 执行带学习的清洗
cleaned_data = await agent.learn_and_clean(data)

# 获取学习报告
report = await agent.get_learning_report()
```

**学习内容**:
- 数据模式识别（行数、列数、缺失率、数据类型）
- 最佳清洗策略选择
- 异常值检测模式
- 缺失值填充策略

### 2. LearningDataReaderAgent

具备学习能力的数据读取智能体。

```python
from src.agents.learning_data_reader_agent import LearningDataReaderAgent

agent = LearningDataReaderAgent("reader_agent_001")

# 执行带学习的读取
df = await agent.read_with_learning("data.csv")

# 获取建议参数
suggestions = await agent.suggest_read_params("data.csv")
```

**学习内容**:
- 文件特征识别（扩展名、大小、编码）
- 最佳读取参数
- 格式处理策略
- 错误恢复方法

### 3. LearningDataAnalysisAgent

具备学习能力的数据分析智能体。

```python
from src.agents.learning_data_analysis_agent import LearningDataAnalysisAgent

agent = LearningDataAnalysisAgent("analysis_agent_001")
await agent.initialize()

# 执行带学习的分析
result = await agent.analyze_data_with_learning(data)

# 相关性分析
corr = await agent.correlation_analysis_with_learning(data)

# 分布分析
dist = await agent.distribution_analysis_with_learning(data)
```

**学习内容**:
- 数据特征模式
- 最佳分析方法选择
- 相关性检测阈值
- 分布类型识别

## 经验数据结构

### Experience (经验记录)

```python
@dataclass
class Experience:
    experience_id: str          # 唯一标识
    timestamp: str              # 时间戳
    task_type: str              # 任务类型
    input_pattern: Dict         # 输入模式
    action_taken: str           # 执行的动作
    result: str                 # 结果: success/failure/partial
    confidence: float           # 置信度 0.0-1.0
    lessons_learned: List[str]  # 学到的教训
    context: Dict               # 额外上下文
```

### Reflection (反思记录)

```python
@dataclass
class Reflection:
    reflection_id: str          # 唯一标识
    timestamp: str              # 时间戳
    experience_ids: List[str]   # 相关经验ID
    analysis: str               # 分析结果
    patterns_identified: List   # 识别的模式
    root_cause: Optional[str]   # 根本原因
    solution_proposed: Optional[str]  # 建议方案
    validation_status: str      # 验证状态
```

## 学习工作流

### 标准学习流程

```
1. 接收任务
   ↓
2. 提取输入模式
   ↓
3. 从记忆中查找相似经验
   ↓
4. 应用学到的策略
   ↓
5. 执行任务
   ↓
6. 记录结果
   ↓
7. 检查是否需要反思
   ↓
8. 返回结果
```

### 反思触发条件

- 累积 10 条经验后自动触发批量反思
- 连续 3 次相同类型失败后触发深度反思
- 成功率低于 70% 时生成警告

## 持久化

经验默认存储在 `experiences/` 目录下：

```
experiences/
├── cleaning_agent_001/
│   ├── experiences.json    # 经验记录
│   └── reflections.json    # 反思记录
├── reader_agent_001/
│   ├── experiences.json
│   └── reflections.json
└── analysis_agent_001/
    ├── experiences.json
    └── reflections.json
```

## 测试覆盖

- `tests/unit/core/test_learning_system.py` - 学习系统核心测试
- `tests/unit/agents/test_learning_agents.py` - 学习智能体测试

运行测试：
```bash
python -m pytest tests/unit/agents/test_learning_agents.py -v
```

## 演示

运行学习智能体演示：
```bash
python -m examples.demo_learning_agents
```

## 最佳实践

1. **智能体ID唯一性**: 每个智能体实例应有唯一的ID，确保经验隔离
2. **经验路径管理**: 为不同项目或环境配置不同的经验存储路径
3. **定期清理**: 长期运行后清理过时的经验记录
4. **监控学习状态**: 定期检查学习报告，优化智能体性能

---

**生成时间**: 2026-05-24
