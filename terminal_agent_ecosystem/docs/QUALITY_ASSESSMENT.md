# 数据清洗质量评估机制

## 概述

智能数据清洗系统使用学习模式进行质量评估，而非固定规则。质量分数范围 [0, 100]。

## 质量分数计算公式

```
质量分数 = 100
         - 缺失值扣分 (最多-30分)
         - 重复值扣分 (最多-20分)
         - 异常值扣分 (最多-20分)
         + 模式置信度加分 (最多+10分)
```

## 详细扣分规则

### 1. 缺失值扣分 (最多-30分)

**公式**: `扣分 = min(缺失率 × 1.5, 30)`

**示例**:
| 缺失率 | 扣分 |
|--------|------|
| 5% | 7.5分 |
| 10% | 15分 |
| 20% | 30分 (上限) |
| 50% | 30分 (上限) |

**设计理念**: 缺失值是最常见的数据质量问题，扣分权重较高。

### 2. 重复值扣分 (最多-20分)

**公式**: `扣分 = min(重复率 × 2, 20)`

**示例**:
| 重复率 | 扣分 |
|--------|------|
| 5% | 10分 |
| 10% | 20分 (上限) |
| 50% | 20分 (上限) |

**设计理念**: 重复数据影响分析准确性，扣分系数最高(2x)。

### 3. 异常值扣分 (最多-20分) - **智能检测**

**公式**: `扣分 = min(异常率 × 1, 20)`

**智能检测机制**:

```python
# 1. 学习数值模式
pattern_info = {
    "mean": 数据均值,
    "std": 标准差,
    "normal_range": {
        "lower": Q1 - 1.5×IQR,  # 四分位距法
        "upper": Q3 + 1.5×IQR
    }
}

# 2. 检测异常值
anomalies = data[
    (data < normal_range["lower"]) |
    (data > normal_range["upper"])
]
```

**与固定规则的区别**:
| 方法 | 固定规则 | 智能学习 |
|------|---------|---------|
| 阈值 | 预设值 | 从数据学习 |
| 适用性 | 特定数据类型 | 任意数值数据 |
| 灵活性 | 低 | 高 |

### 4. 模式置信度加分 (最多+10分)

**公式**: `加分 = min(平均置信度 × 10, 10)`

**置信度来源**:
- 数值类型: 固定 0.90 (高置信度)
- 文本类型: 基于模式匹配率计算
- 日期类型: 固定 0.85

**设计理念**: 奖励数据的一致性和可预测性。

## 完整计算示例

### 示例数据
```
总单元格: 48
缺失值: 2 (4.17%)
重复行: 2 (16.67%)
异常值: 2 (4.17%)
平均置信度: 0.90
```

### 计算过程
```
基础分数:     100.00
缺失值扣分:   -6.25  (4.17% × 1.5)
重复值扣分:   -20.00 (16.67% × 2, 触发上限)
异常值扣分:   -4.17  (4.17% × 1)
置信度加分:   +9.00  (0.90 × 10)
────────────────────────────────
最终分数:     78.58
```

## 不同数据集的质量评分

| 数据集类型 | 质量分数 | 特点 |
|-----------|---------|------|
| 完美数据 | 100.0 | 无缺失、无重复、无异常 |
| 50%缺失 | 58.0 | 缺失值严重影响质量 |
| 大量异常值 | 98.8 | 异常值扣分较少(系数1x) |
| 大量重复 | 88.8 | 重复值扣分较多(系数2x) |

## 智能特性

### 1. 学习型异常检测

传统方法使用固定阈值（如3σ），智能系统使用四分位距法：

```python
# 传统方法
outliers = data[abs(data - mean) > 3 * std]

# 智能学习
Q1 = data.quantile(0.25)
Q3 = data.quantile(0.75)
IQR = Q3 - Q1
normal_range = (Q1 - 1.5*IQR, Q3 + 1.5*IQR)
outliers = data outside normal_range
```

**优势**: 对偏态分布更鲁棒

### 2. 模式置信度

系统评估数据的一致性：

```python
# 文本模式置信度计算
confidence = 匹配模式的样本数 / 总样本数

# 示例：邮箱列
["user@example.com", "admin@test.org", ...]
# 如果80%匹配邮箱模式，置信度 = 0.80
```

### 3. 清洗建议生成

基于评估结果生成智能建议：

```python
if missing_count > 0:
    if data_type == "numeric":
        suggest("使用中位数或学习的统计值填充")
    elif data_type == "text":
        suggest("使用众数或模式填充")

if outlier_count > 0:
    if data_type == "numeric":
        suggest("裁剪到正常范围或使用中位数替换")
```

## 质量报告结构

```python
@dataclass
class DataQualityReport:
    total_rows: int                    # 总行数
    total_columns: int                 # 总列数
    missing_values: Dict[str, int]     # 每列缺失值数
    duplicate_rows: int                # 重复行数
    outliers: Dict[str, int]           # 每列异常值数
    data_types: Dict[str, str]         # 推断的数据类型
    quality_score: float               # 质量分数 (0-100)
    issues: List[str]                  # 识别的问题
    recommendations: List[str]         # 改进建议
    column_patterns: Dict[str, Dict]   # 学习到的模式
```

## API使用

### 评估质量

```python
agent = IntelligentDataCleaningAgent()
await agent.initialize()

# 评估数据质量
report = await agent.assess_quality_intelligent(data)

print(f"质量分数: {report.quality_score}")
print(f"问题: {report.issues}")
print(f"建议: {report.recommendations}")
```

### 清洗后对比

```python
# 清洗前
before = await agent.assess_quality_intelligent(data)

# 清洗
cleaned = await agent.learn_and_clean(data)

# 清洗后
after = await agent.assess_quality_intelligent(cleaned)

improvement = after.quality_score - before.quality_score
print(f"质量提升: +{improvement:.2f}分")
```

---

**生成时间**: 2026-05-24
**演示脚本**: `examples/demo_quality_assessment.py`
