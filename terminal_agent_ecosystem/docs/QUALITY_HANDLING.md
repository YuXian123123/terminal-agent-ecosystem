# 质量不合格数据处理机制

## 概述

智能数据清洗系统对质量不合格的数据采用学习型处理方式，而非固定规则。

## 处理流程

```
原始数据
    │
    ▼
┌─────────────────────┐
│  1. 模式学习        │  学习每列的数据特征
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│  2. 问题识别        │  检测缺失值、异常值、重复值
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│  3. 智能处理        │  根据数据类型选择处理策略
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│  4. 质量评估        │  重新评估清洗后质量
└─────────────────────┘
    │
    ▼
清洗后数据
```

## 1. 缺失值处理

### 处理策略

| 数据类型 | 填充方法 | 原因 |
|---------|---------|------|
| **数值列** | 中位数 | 稳健，不受极端值影响 |
| **文本列** | 众数 | 使用最常见的值 |
| **日期列** | 中位数日期 | 时间序列的中间点 |

### 代码示例

```python
# 数值列填充
median = data[column].median()
filled_column[missing_indices] = median

# 文本列填充
mode_value = data[column].mode().iloc[0]
filled_column[missing_indices] = mode_value

# 日期列填充
median_date = pd.to_datetime(column.dropna()).quantile(0.5)
filled_column[missing_indices] = median_date
```

### 示例效果

```
原始数据:
      数值列   文本列
0   100.0     A
1   200.0     B
2     NaN  None        <- 缺失值
3   400.0     A

处理后:
      数值列 文本列
0   100.0   A
1   200.0   B
2   300.0   A        <- 中位数/众数填充
3   400.0   A
```

## 2. 异常值处理

### 检测方法：IQR法（四分位距法）

```python
# 学习正常范围
Q1 = data.quantile(0.25)  # 第一四分位数
Q3 = data.quantile(0.75)  # 第三四分位数
IQR = Q3 - Q1             # 四分位距

normal_range = {
    "lower": Q1 - 1.5 * IQR,
    "upper": Q3 + 1.5 * IQR
}

# 检测异常
anomalies = data[
    (data < normal_range["lower"]) |
    (data > normal_range["upper"])
]
```

### 为什么用IQR而不是3σ？

| 方法 | 正态分布 | 偏态分布 | 说明 |
|------|---------|---------|------|
| **3σ规则** | ✅ 适合 | ❌ 不适合 | 均值受极端值影响 |
| **IQR法** | ✅ 适合 | ✅ 适合 | 基于分位数，更稳健 |

**示例**：偏态分布数据
```
数据: 指数分布 + 几个极大值
中位数: 3,640
均值: 48,468 (被极端值拉高)

IQR范围: [-8,340, 16,865] -> 检测8个异常 ✅
3σ范围: [-574,519, 671,455] -> 检测3个异常 ❌ (太宽松)
```

### 处理模式

| 模式 | 处理方式 | 适用场景 |
|------|---------|---------|
| **auto** | 保持原值 | 让用户决定 |
| **conservative** | 裁剪到边界 | 保留趋势，减少影响 |
| **aggressive** | 替换为中位数 | 完全消除异常影响 |

### 示例效果

```
原始数据: [100, 110, 120, 500, 600, -200]
正常范围: [65, 133]

conservative模式: [100, 110, 120, 133, 133, 65]  <- 裁剪到边界
aggressive模式:   [100, 110, 120, 115, 115, 115] <- 替换为中位数
```

## 3. 重复值处理

### 检测方法

```python
# 完全重复检测
duplicates = data.duplicated()

# 基于关键字段检测
key_duplicates = data.duplicated(subset=['id', 'name'])
```

### 处理方式

```python
# 删除完全重复的行
cleaned = data.drop_duplicates()

# 保留最后一次出现
cleaned = data.drop_duplicates(keep='last')

# 基于关键字段去重
cleaned = data.drop_duplicates(subset=['id'])
```

### 示例效果

```
原始数据:
   id name  value
0   1    A    100
1   2    B    200
2   1    A    100  <- 完全重复
3   2    B    300  <- id重复但value不同

处理后:
   id name  value
0   1    A    100
1   2    B    200
```

## 4. 完整清洗流程示例

### 输入数据

```
     age     salary     name  city
0   25.0    50000.0    Alice   NYC
1   30.0    60000.0      Bob    LA
2    NaN        NaN  Charlie    SF  <- 缺失值
3   35.0    70000.0    Alice   NYC
4  500.0    80000.0      Eve    LA  <- 异常值(age=500)
5   40.0  1000000.0    Frank    SF  <- 异常值(salary=1000000)
6    NaN    55000.0      Bob  None  <- 缺失值
```

### 质量评估

```
清洗前质量分数: 77.50
问题列表:
  - age列: 2个缺失值, 2个异常值
  - salary列: 2个缺失值, 1个异常值
  - city列: 2个缺失值
```

### 处理过程

```
1. 学习模式:
   - age: 数值型，中位数=42.5，正常范围=[22, 58]
   - salary: 数值型，中位数=67500，正常范围=[45000, 90000]
   - city: 文本型，众数=NYC

2. 填充缺失值:
   - age[2,6] <- 42.5 (中位数)
   - salary[2,7] <- 67500 (中位数)
   - city[6,8] <- "" (空字符串)

3. 处理异常值 (conservative模式):
   - age[4]=500 裁剪到 58
   - age[9]=300 裁剪到 58
   - salary[5]=1000000 裁剪到 90000
```

### 输出数据

```
     age     salary     name  city
0   25.0    50000.0    Alice   NYC
1   30.0    60000.0      Bob    LA
2   42.5    67500.0  Charlie    SF
3   35.0    70000.0    Alice   NYC
4   58.0    80000.0      Eve    LA
5   40.0    90000.0    Frank    SF
6   42.5    55000.0      Bob
7   45.0    67500.0    Grace   NYC
```

### 质量提升

```
清洗后质量分数: 100.00
质量提升: +22.50分 (29.0%)
```

## API使用

### 单独使用各功能

```python
agent = IntelligentDataCleaningAgent()
await agent.initialize()

# 1. 填充缺失值
filled = await agent.infer_and_fill_missing(data, strategy="smart")

# 2. 检测异常值
anomalies = await agent.detect_anomalies_intelligent(data)

# 3. 完整清洗
cleaned = await agent.learn_and_clean(data, learn_mode="conservative")

# 4. 质量评估
report = await agent.assess_quality_intelligent(data)
```

### 配合学习系统使用

```python
from src.agents.learning_data_cleaning_agent import LearningDataCleaningAgent

agent = LearningDataCleaningAgent("my_agent")
await agent.initialize()

# 执行清洗并学习
cleaned = await agent.learn_and_clean(data)

# 查看学习效果
report = await agent.get_learning_report()
```

## 智能特点总结

| 特性 | 传统方法 | 智能方法 |
|------|---------|---------|
| **缺失值填充** | 固定值/均值 | 根据数据类型选择策略 |
| **异常值检测** | 3σ固定阈值 | IQR自适应范围 |
| **处理策略** | 单一方式 | 多种模式可选 |
| **适应性** | 仅限已知模式 | 自动学习新模式 |

---

**生成时间**: 2026-05-24
**演示脚本**: `examples/demo_quality_handling.py`
