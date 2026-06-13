# 自适应学习清洗系统

## 核心理念

**从失败中学习，持续优化策略**

系统不依赖预定义规则，而是通过以下能力自我进化：
1. **从失败中学习** - 记录失败原因，生成改进建议
2. **动态调整策略** - 根据成功率调整策略选择
3. **新增策略** - 遇到新模式时自动创建处理策略
4. **修改策略** - 根据反馈持续改进

## 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                   输入数据                              │
└─────────────────────────┬───────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│               1. 数据模式提取                           │
│  - 行数、列数、缺失率、数据类型                         │
└─────────────────────────┬───────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│               2. 策略匹配                               │
│  - 查找最佳匹配策略                                     │
│  - 计算模式相似度和成功率                               │
└─────────────────────────┬───────────────────────────────┘
                          │
              ┌───────────┴───────────┐
              │                       │
              ▼                       ▼
┌──────────────────────┐   ┌──────────────────────┐
│   找到策略           │   │   未找到策略         │
│   执行清洗动作       │   │   使用默认处理       │
└──────────┬───────────┘   └──────────┬───────────┘
           │                          │
           └────────────┬─────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│               3. 执行结果                               │
│  成功 -> 记录成功经验                                   │
│  失败 -> 记录失败并触发策略改进                         │
└─────────────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│               4. 策略改进                               │
│  - 分析失败原因                                         │
│  - 建议新策略或更新现有策略                             │
│  - 持久化策略库                                         │
└─────────────────────────────────────────────────────────┘
```

## 核心组件

### 1. CleaningStrategy (清洗策略)

```python
@dataclass
class CleaningStrategy:
    strategy_id: str           # 策略ID
    name: str                  # 策略名称
    description: str           # 描述
    applicable_patterns: Dict  # 适用模式
    actions: List[Dict]        # 处理动作序列
    success_count: int         # 成功次数
    failure_count: int         # 失败次数
    version: int               # 版本号
```

### 2. CleaningFailure (失败记录)

```python
@dataclass
class CleaningFailure:
    failure_id: str            # 失败ID
    timestamp: str             # 时间戳
    data_pattern: Dict         # 数据模式
    attempted_strategy: str    # 尝试的策略
    error_type: str            # 错误类型
    error_message: str         # 错误信息
    root_cause: Optional[str]  # 根本原因
    solution: Optional[str]    # 解决方案
```

### 3. AdaptiveCleaningStrategyManager (策略管理器)

负责：
- 策略的存储和检索
- 失败记录的管理
- 策略匹配和选择
- 失败分析和建议生成

## 学习机制

### 1. 从失败中学习

```python
# 记录失败
failure = strategy_manager.record_failure(
    data_pattern={"rows": 1000000, "has_missing": True},
    attempted_strategy="numeric_missing_median",
    error_type="memory_error",
    error_message="Memory allocation failed"
)

# 自动生成改进建议
suggestion = strategy_manager.suggest_new_strategy(failure)
# 输出:
# {
#   "suggested_name": "handle_memory_error",
#   "suggested_actions": [
#     {"step": 1, "action": "check_file_size", "limit_mb": 100},
#     {"step": 2, "action": "chunk_processing", "chunk_size": 10000},
#     {"step": 3, "action": "stream_mode", "enabled": True}
#   ],
#   "reasoning": "内存错误需要分块处理大数据"
# }
```

### 2. 策略匹配

```python
# 提取数据模式
pattern = {
    "rows": 500000,
    "columns": 5,
    "has_missing": True,
    "missing_ratio": 0.1
}

# 查找最佳策略
best_strategy = strategy_manager.find_best_strategy(pattern)

# 匹配时考虑:
# 1. 模式相似度 (特征匹配)
# 2. 策略成功率 (历史表现)
# adjusted_score = pattern_similarity * (0.5 + 0.5 * success_rate)
```

### 3. 策略演化

```python
# 策略版本控制
策略版本1: numeric_missing_median
  - actions: [{"action": "fill_missing", "method": "median"}]

# 失败后更新
策略版本2: numeric_missing_median
  - actions: [
      {"action": "check_missing_ratio"},
      {"action": "fill_missing", "method": "median"}
    ]
  - description: "基于失败 exp_123 更新"
```

## 演示效果

### 场景1: 遇到内存错误

```
[系统] 处理大数据时内存不足
[记录] failure_type: memory_error
[分析] 内存错误需要分块处理大数据
[创建] 新策略: handle_memory_error
[动作] check_file_size -> chunk_processing -> stream_mode
```

### 场景2: 相似数据重用策略

```
[输入] 相似模式数据 (rows=500000)
[匹配] 找到策略: handle_memory_error (成功率: 90%)
[执行] 应用分块处理策略
[结果] 成功处理大数据
```

### 场景3: 策略持续优化

```
第1次: 策略A失败 -> 创建策略B
第2次: 策略B成功 -> 成功率提升
第3次: 相似数据 -> 自动选择策略B
第4次: 新失败 -> 更新策略B
```

## 失败分析报告

```python
report = strategy_manager.analyze_failures()

# 输出:
{
  "total_failures": 15,
  "error_types": {
    "memory_error": 5,
    "encoding_error": 4,
    "format_error": 3,
    "type_error": 3
  },
  "recommendations": [
    "内存错误出现5次，建议：实现分块处理机制",
    "编码错误出现4次，建议：自动检测编码或尝试多种编码",
    "格式错误出现3次，建议：添加格式预处理步骤"
  ]
}
```

## 使用示例

```python
from src.agents.adaptive_cleaning_agent import AdaptiveLearningCleaningAgent

# 创建智能体
agent = AdaptiveLearningCleaningAgent("my_cleaner")

# 执行清洗
result = await agent.clean_with_adaptive_learning(data)

# 查看策略报告
report = await agent.get_strategy_report()

print(f"策略数: {report['total_strategies']}")
print(f"失败数: {report['failure_analysis']['total_failures']}")
```

## 与传统方法对比

| 特性 | 传统规则 | 自适应学习 |
|------|---------|-----------|
| **策略来源** | 预定义 | 从经验学习 |
| **失败处理** | 报错退出 | 学习改进 |
| **新数据类型** | 无法处理 | 自动适应 |
| **策略维护** | 人工更新 | 自动演化 |
| **跨会话** | 重置 | 持久化记忆 |

## 持久化存储

```
strategies/
├── strategies.json     # 策略库
├── failures.json       # 失败记录
experiences/
├── experiences.json    # 经验记录
└── reflections.json    # 反思记录
```

---

**生成时间**: 2026-05-24
**实现文件**: `src/agents/adaptive_cleaning_agent.py`
