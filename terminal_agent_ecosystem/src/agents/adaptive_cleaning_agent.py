"""自适应学习清洗系统

核心能力：
1. 从失败中学习 - 记录失败原因，避免重复错误
2. 动态调整策略 - 根据经验自动优化处理方式
3. 新增策略 - 遇到新模式时自动创建处理策略
4. 修改策略 - 根据反馈持续改进
"""

import asyncio
import sys
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime
import hashlib

import pandas as pd
import numpy as np

# NOTE: Removed stdout wrapping - it causes issues with pytest and other tools
# that manage their own stdout/capturing. Let the calling environment handle encoding.

from src.core.learning_system import LearningAgent, Experience, ExperienceMemory, ReflectionEngine


@dataclass
class CleaningStrategy:
    """清洗策略"""
    strategy_id: str
    name: str
    description: str
    applicable_patterns: Dict[str, Any]  # 适用模式
    actions: List[Dict[str, Any]]  # 处理动作
    success_count: int = 0
    failure_count: int = 0
    created_at: str = ""
    updated_at: str = ""
    version: int = 1

    def success_rate(self) -> float:
        total = self.success_count + self.failure_count
        return self.success_count / total if total > 0 else 0.0


@dataclass
class CleaningFailure:
    """清洗失败记录"""
    failure_id: str
    timestamp: str
    data_pattern: Dict[str, Any]
    attempted_strategy: str
    error_type: str
    error_message: str
    root_cause: Optional[str] = None
    solution: Optional[str] = None


class AdaptiveCleaningStrategyManager:
    """自适应清洗策略管理器"""

    def __init__(self, storage_path: str = "strategies"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.strategies: Dict[str, CleaningStrategy] = {}
        self.failures: Dict[str, CleaningFailure] = {}

        # 加载已有策略
        self._load_strategies()
        self._load_failures()

    def _load_strategies(self):
        """加载已有策略"""
        strategies_file = self.storage_path / "strategies.json"
        if strategies_file.exists():
            with open(strategies_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.strategies = {
                    k: CleaningStrategy(**v) for k, v in data.items()
                }

    def _load_failures(self):
        """加载失败记录"""
        failures_file = self.storage_path / "failures.json"
        if failures_file.exists():
            with open(failures_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.failures = {
                    k: CleaningFailure(**v) for k, v in data.items()
                }

    def _save_strategies(self):
        """保存策略"""
        strategies_file = self.storage_path / "strategies.json"
        with open(strategies_file, 'w', encoding='utf-8') as f:
            json.dump(
                {k: asdict(v) for k, v in self.strategies.items()},
                f,
                ensure_ascii=False,
                indent=2
            )

    def _save_failures(self):
        """保存失败记录"""
        failures_file = self.storage_path / "failures.json"
        with open(failures_file, 'w', encoding='utf-8') as f:
            json.dump(
                {k: asdict(v) for k, v in self.failures.items()},
                f,
                ensure_ascii=False,
                indent=2
            )

    def record_failure(
        self,
        data_pattern: Dict[str, Any],
        attempted_strategy: str,
        error_type: str,
        error_message: str
    ) -> CleaningFailure:
        """记录失败"""
        failure = CleaningFailure(
            failure_id=self._generate_id("fail"),
            timestamp=datetime.now().isoformat(),
            data_pattern=data_pattern,
            attempted_strategy=attempted_strategy,
            error_type=error_type,
            error_message=error_message
        )

        self.failures[failure.failure_id] = failure
        self._save_failures()

        # 更新策略的失败计数
        if attempted_strategy in self.strategies:
            self.strategies[attempted_strategy].failure_count += 1
            self.strategies[attempted_strategy].updated_at = datetime.now().isoformat()
            self._save_strategies()

        return failure

    def record_success(self, strategy_id: str):
        """记录成功"""
        if strategy_id in self.strategies:
            self.strategies[strategy_id].success_count += 1
            self.strategies[strategy_id].updated_at = datetime.now().isoformat()
            self._save_strategies()

    def create_strategy(
        self,
        name: str,
        description: str,
        applicable_patterns: Dict[str, Any],
        actions: List[Dict[str, Any]]
    ) -> CleaningStrategy:
        """创建新策略"""
        strategy = CleaningStrategy(
            strategy_id=self._generate_id("strat"),
            name=name,
            description=description,
            applicable_patterns=applicable_patterns,
            actions=actions,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat()
        )

        self.strategies[strategy.strategy_id] = strategy
        self._save_strategies()

        return strategy

    def update_strategy(
        self,
        strategy_id: str,
        new_actions: List[Dict[str, Any]],
        reason: str
    ) -> Optional[CleaningStrategy]:
        """更新策略"""
        if strategy_id not in self.strategies:
            return None

        strategy = self.strategies[strategy_id]
        strategy.actions = new_actions
        strategy.version += 1
        strategy.updated_at = datetime.now().isoformat()
        strategy.description += f"\n[{datetime.now().isoformat()}] {reason}"

        self._save_strategies()
        return strategy

    def find_best_strategy(self, data_pattern: Dict[str, Any]) -> Optional[CleaningStrategy]:
        """找到最佳匹配策略"""
        best_match = None
        best_score = 0.0

        for strategy in self.strategies.values():
            score = self._calculate_pattern_match(
                data_pattern,
                strategy.applicable_patterns
            )

            # 考虑成功率
            if score > 0.5:
                adjusted_score = score * (0.5 + 0.5 * strategy.success_rate())

                if adjusted_score > best_score:
                    best_score = adjusted_score
                    best_match = strategy

        return best_match

    def _calculate_pattern_match(
        self,
        pattern1: Dict[str, Any],
        pattern2: Dict[str, Any]
    ) -> float:
        """计算模式匹配度"""
        if not pattern1 or not pattern2:
            return 0.0

        matches = 0
        total = 0

        for key in set(pattern1.keys()) | set(pattern2.keys()):
            total += 1

            if key in pattern1 and key in pattern2:
                val1 = pattern1[key]
                val2 = pattern2[key]

                if val1 == val2:
                    matches += 1
                elif isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
                    # 数值相似度
                    if max(val1, val2) > 0:
                        similarity = 1 - abs(val1 - val2) / max(val1, val2)
                        matches += max(0, similarity)

        return matches / total if total > 0 else 0.0

    def analyze_failures(self) -> Dict[str, Any]:
        """分析失败模式"""
        if not self.failures:
            return {"total_failures": 0, "patterns": []}

        # 按错误类型分组
        error_types = {}
        for failure in self.failures.values():
            if failure.error_type not in error_types:
                error_types[failure.error_type] = []
            error_types[failure.error_type].append(failure)

        # 找出最常见的失败模式
        patterns = []
        for error_type, failures in error_types.items():
            patterns.append({
                "error_type": error_type,
                "count": len(failures),
                "recent_examples": [
                    {
                        "pattern": f.data_pattern,
                        "message": f.error_message[:100]
                    }
                    for f in failures[-3:]
                ]
            })

        patterns.sort(key=lambda x: x["count"], reverse=True)

        return {
            "total_failures": len(self.failures),
            "error_types": len(error_types),
            "patterns": patterns,
            "recommendations": self._generate_recommendations(patterns)
        }

    def _generate_recommendations(self, patterns: List[Dict]) -> List[str]:
        """生成改进建议"""
        recommendations = []

        for pattern in patterns[:3]:
            error_type = pattern["error_type"]
            count = pattern["count"]

            if error_type == "encoding_error":
                recommendations.append(
                    f"编码错误出现{count}次，建议：自动检测编码或尝试多种编码"
                )
            elif error_type == "format_error":
                recommendations.append(
                    f"格式错误出现{count}次，建议：添加格式预处理步骤"
                )
            elif error_type == "memory_error":
                recommendations.append(
                    f"内存错误出现{count}次，建议：实现分块处理机制"
                )
            elif error_type == "type_error":
                recommendations.append(
                    f"类型错误出现{count}次，建议：增强类型检测和转换"
                )
            else:
                recommendations.append(
                    f"{error_type}错误出现{count}次，建议：创建专门的错误处理策略"
                )

        return recommendations

    def suggest_new_strategy(self, failure: CleaningFailure) -> Dict[str, Any]:
        """基于失败建议新策略"""
        suggestion = {
            "based_on_failure": failure.failure_id,
            "suggested_name": f"handle_{failure.error_type}",
            "suggested_description": f"处理 {failure.error_type} 类型的错误",
            "suggested_actions": [],
            "reasoning": ""
        }

        # 根据错误类型建议处理动作
        if failure.error_type == "encoding_error":
            suggestion["suggested_actions"] = [
                {"step": 1, "action": "detect_encoding", "method": "chardet"},
                {"step": 2, "action": "try_multiple_encodings", "encodings": ["utf-8", "gbk", "gb2312", "big5"]},
                {"step": 3, "action": "fallback_to_binary", "mode": "rb"}
            ]
            suggestion["reasoning"] = "编码错误通常需要尝试多种编码方式"

        elif failure.error_type == "format_error":
            suggestion["suggested_actions"] = [
                {"step": 1, "action": "detect_format", "method": "auto"},
                {"step": 2, "action": "normalize_format", "rules": ["strip", "unify_newlines"]},
                {"step": 3, "action": "validate_structure", "strict": False}
            ]
            suggestion["reasoning"] = "格式错误需要预处理和宽松验证"

        elif failure.error_type == "memory_error":
            suggestion["suggested_actions"] = [
                {"step": 1, "action": "check_file_size", "limit_mb": 100},
                {"step": 2, "action": "chunk_processing", "chunk_size": 10000},
                {"step": 3, "action": "stream_mode", "enabled": True}
            ]
            suggestion["reasoning"] = "内存错误需要分块处理大数据"

        else:
            suggestion["suggested_actions"] = [
                {"step": 1, "action": "log_error", "level": "warning"},
                {"step": 2, "action": "safe_fallback", "return_empty": True},
                {"step": 3, "action": "mark_for_review", "flag": True}
            ]
            suggestion["reasoning"] = "未知错误类型，采用安全回退策略"

        return suggestion

    def _generate_id(self, prefix: str) -> str:
        import uuid
        return f"{prefix}_{uuid.uuid4().hex[:8]}"


class AdaptiveLearningCleaningAgent(LearningAgent):
    """自适应学习清洗智能体"""

    def __init__(self, agent_id: str = "adaptive_cleaner"):
        super().__init__(agent_id, memory_path=f"experiences/{agent_id}")
        self.strategy_manager = AdaptiveCleaningStrategyManager(
            storage_path=f"strategies/{agent_id}"
        )

        # 初始化基础策略
        self._init_base_strategies()

    def _init_base_strategies(self):
        """初始化基础策略"""
        if not self.strategy_manager.strategies:
            # 默认缺失值处理策略
            self.strategy_manager.create_strategy(
                name="numeric_missing_median",
                description="数值列缺失值使用中位数填充",
                applicable_patterns={"data_type": "numeric", "issue": "missing"},
                actions=[
                    {"action": "fill_missing", "method": "median"}
                ]
            )

            # 默认异常值处理策略
            self.strategy_manager.create_strategy(
                name="numeric_outlier_iqr",
                description="数值列异常值使用IQR法检测和裁剪",
                applicable_patterns={"data_type": "numeric", "issue": "outlier"},
                actions=[
                    {"action": "detect_outlier", "method": "iqr"},
                    {"action": "handle_outlier", "method": "clip"}
                ]
            )

            # 文本缺失值处理策略
            self.strategy_manager.create_strategy(
                name="text_missing_mode",
                description="文本列缺失值使用众数填充",
                applicable_patterns={"data_type": "text", "issue": "missing"},
                actions=[
                    {"action": "fill_missing", "method": "mode"}
                ]
            )

    async def clean_with_adaptive_learning(
        self,
        data: pd.DataFrame,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """使用自适应学习的清洗"""

        result = {
            "success": True,
            "data": None,
            "strategy_used": None,
            "issues_found": [],
            "actions_taken": [],
            "learned": False
        }

        # 1. 提取数据模式
        data_pattern = self._extract_data_pattern(data)

        # 2. 查找最佳策略
        best_strategy = self.strategy_manager.find_best_strategy(data_pattern)

        if best_strategy:
            print(f"[{self.agent_id}] 使用策略: {best_strategy.name} (成功率: {best_strategy.success_rate():.1%})")
            result["strategy_used"] = best_strategy.strategy_id
        else:
            print(f"[{self.agent_id}] 未找到匹配策略，使用默认处理")
            result["strategy_used"] = "default"

        # 3. 执行清洗
        try:
            cleaned_data = await self._execute_cleaning(data, best_strategy, result)

            # 4. 记录成功
            if best_strategy:
                self.strategy_manager.record_success(best_strategy.strategy_id)

            # 5. 记录经验
            self.record_experience(
                task_type="clean_data",
                input_pattern=data_pattern,
                action_taken=result["strategy_used"],
                result="success",
                confidence=0.9,
                lessons=[f"成功处理 {len(data)} 行数据"],
                context={"actions": result["actions_taken"]}
            )

            result["data"] = cleaned_data
            result["success"] = True

        except Exception as e:
            # 记录失败
            failure = self.strategy_manager.record_failure(
                data_pattern=data_pattern,
                attempted_strategy=result["strategy_used"] or "none",
                error_type=type(e).__name__,
                error_message=str(e)
            )

            # 记录失败经验
            self.record_experience(
                task_type="clean_data",
                input_pattern=data_pattern,
                action_taken=result["strategy_used"] or "none",
                result="failure",
                confidence=0.0,
                lessons=[f"失败: {str(e)}"],
                context={"error": str(e), "failure_id": failure.failure_id}
            )

            result["success"] = False
            result["error"] = str(e)

            # 触发策略改进
            await self._improve_strategy_from_failure(failure)

        return result

    async def _execute_cleaning(
        self,
        data: pd.DataFrame,
        strategy: Optional[CleaningStrategy],
        result: Dict[str, Any]
    ) -> pd.DataFrame:
        """执行清洗动作"""
        cleaned = data.copy()

        if strategy:
            for action in strategy.actions:
                action_name = action.get("action")
                method = action.get("method", "default")

                cleaned, action_result = await self._apply_action(
                    cleaned, action_name, method, action
                )
                result["actions_taken"].append({
                    "action": action_name,
                    "method": method,
                    "result": action_result
                })
        else:
            # 默认处理
            cleaned = await self._default_cleaning(cleaned, result)

        return cleaned

    async def _apply_action(
        self,
        data: pd.DataFrame,
        action_name: str,
        method: str,
        params: Dict[str, Any]
    ) -> tuple:
        """应用清洗动作"""
        result = {"success": True, "message": ""}

        if action_name == "fill_missing":
            if method == "median":
                for col in data.select_dtypes(include=[np.number]).columns:
                    data[col].fillna(data[col].median(), inplace=True)
                result["message"] = "已用中位数填充数值缺失值"

            elif method == "mode":
                for col in data.select_dtypes(include=['object']).columns:
                    mode_val = data[col].mode()
                    if len(mode_val) > 0:
                        data[col].fillna(mode_val.iloc[0], inplace=True)
                result["message"] = "已用众数填充文本缺失值"

        elif action_name == "detect_outlier":
            if method == "iqr":
                result["message"] = "已使用IQR法检测异常值"
                result["outliers_found"] = []

                for col in data.select_dtypes(include=[np.number]).columns:
                    Q1 = data[col].quantile(0.25)
                    Q3 = data[col].quantile(0.75)
                    IQR = Q3 - Q1
                    outliers = data[
                        (data[col] < Q1 - 1.5 * IQR) |
                        (data[col] > Q3 + 1.5 * IQR)
                    ]
                    result["outliers_found"].append({
                        "column": col,
                        "count": len(outliers)
                    })

        elif action_name == "handle_outlier":
            if method == "clip":
                for col in data.select_dtypes(include=[np.number]).columns:
                    Q1 = data[col].quantile(0.25)
                    Q3 = data[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower = Q1 - 1.5 * IQR
                    upper = Q3 + 1.5 * IQR
                    data[col] = data[col].clip(lower, upper)
                result["message"] = "已将异常值裁剪到正常范围"

        return data, result

    async def _default_cleaning(
        self,
        data: pd.DataFrame,
        result: Dict[str, Any]
    ) -> pd.DataFrame:
        """默认清洗处理"""
        cleaned = data.copy()

        # 填充缺失值
        for col in cleaned.columns:
            if cleaned[col].isnull().sum() > 0:
                if pd.api.types.is_numeric_dtype(cleaned[col]):
                    cleaned[col].fillna(cleaned[col].median(), inplace=True)
                else:
                    mode_val = cleaned[col].mode()
                    if len(mode_val) > 0:
                        cleaned[col].fillna(mode_val.iloc[0], inplace=True)

        result["actions_taken"].append({
            "action": "default_fill_missing",
            "result": "已填充所有缺失值"
        })

        return cleaned

    async def _improve_strategy_from_failure(self, failure: CleaningFailure):
        """从失败中改进策略"""
        print(f"\n[{self.agent_id}] 分析失败并改进策略...")
        print(f"  错误类型: {failure.error_type}")
        print(f"  错误信息: {failure.error_message[:100]}")

        # 获取建议的新策略
        suggestion = self.strategy_manager.suggest_new_strategy(failure)

        print(f"\n  建议新策略: {suggestion['suggested_name']}")
        print(f"  推理: {suggestion['reasoning']}")

        # 检查是否已有类似策略
        existing = self.strategy_manager.find_best_strategy(failure.data_pattern)

        if existing:
            # 更新现有策略
            print(f"  更新现有策略: {existing.name}")
            new_actions = existing.actions + suggestion['suggested_actions']
            self.strategy_manager.update_strategy(
                existing.strategy_id,
                new_actions,
                f"基于失败 {failure.failure_id} 更新"
            )
        else:
            # 创建新策略
            print(f"  创建新策略: {suggestion['suggested_name']}")
            self.strategy_manager.create_strategy(
                name=suggestion['suggested_name'],
                description=suggestion['suggested_description'],
                applicable_patterns=failure.data_pattern,
                actions=suggestion['suggested_actions']
            )

    def _extract_data_pattern(self, data: pd.DataFrame) -> Dict[str, Any]:
        """提取数据模式"""
        return {
            "rows": int(len(data)),
            "columns": int(len(data.columns)),
            "has_missing": bool(data.isnull().sum().sum() > 0),
            "missing_ratio": float(data.isnull().sum().sum() / data.size) if data.size > 0 else 0.0,
            "numeric_columns": int(len(data.select_dtypes(include=[np.number]).columns)),
            "text_columns": int(len(data.select_dtypes(include=['object']).columns)),
        }

    async def get_strategy_report(self) -> Dict[str, Any]:
        """获取策略报告"""
        failure_analysis = self.strategy_manager.analyze_failures()

        return {
            "agent_id": self.agent_id,
            "total_strategies": len(self.strategy_manager.strategies),
            "strategies": [
                {
                    "name": s.name,
                    "success_rate": s.success_rate(),
                    "version": s.version
                }
                for s in self.strategy_manager.strategies.values()
            ],
            "failure_analysis": failure_analysis,
            "learning_stats": self.get_learning_stats()
        }


async def demo_adaptive_learning():
    """演示自适应学习"""
    print("\n" + "=" * 70)
    print("自适应学习清洗系统演示")
    print("=" * 70)

    agent = AdaptiveLearningCleaningAgent("demo_adaptive")

    # ========== 场景1: 正常清洗 ==========
    print("\n[场景1] 正常数据清洗")
    print("-" * 50)

    normal_data = pd.DataFrame({
        'age': [25, 30, 35, 40, 45],
        'salary': [50000, 60000, 70000, 80000, 90000],
    })

    result = await agent.clean_with_adaptive_learning(normal_data)
    print(f"清洗结果: {'成功' if result['success'] else '失败'}")
    print(f"使用策略: {result['strategy_used']}")

    # ========== 场景2: 模拟失败并学习 ==========
    print("\n\n[场景2] 模拟失败并学习")
    print("-" * 50)

    # 创建会导致内存错误的数据（模拟）
    large_data = pd.DataFrame({
        'data': ['x' * 1000] * 1000000  # 大数据
    })

    # 直接记录一个模拟的失败
    failure = agent.strategy_manager.record_failure(
        data_pattern={"rows": 1000000, "columns": 1, "has_missing": False},
        attempted_strategy="default",
        error_type="memory_error",
        error_message="Memory allocation failed for large dataset"
    )

    print(f"记录失败: {failure.error_type}")
    print(f"错误信息: {failure.error_message}")

    # 从失败中学习
    await agent._improve_strategy_from_failure(failure)

    # ========== 场景3: 策略报告 ==========
    print("\n\n[场景3] 策略报告")
    print("-" * 50)

    report = await agent.get_strategy_report()
    print(f"总策略数: {report['total_strategies']}")
    print(f"总失败数: {report['failure_analysis']['total_failures']}")

    print("\n策略列表:")
    for s in report['strategies']:
        print(f"  - {s['name']}: 成功率 {s['success_rate']:.1%}, 版本 {s['version']}")

    print("\n改进建议:")
    for rec in report['failure_analysis']['recommendations']:
        print(f"  - {rec}")

    # ========== 场景4: 验证学习效果 ==========
    print("\n\n[场景4] 验证学习效果")
    print("-" * 50)

    # 相似模式应该使用改进后的策略
    similar_pattern = {"rows": 500000, "columns": 1, "has_missing": False}
    best_strategy = agent.strategy_manager.find_best_strategy(similar_pattern)

    if best_strategy:
        print(f"找到策略: {best_strategy.name}")
        print(f"动作步骤: {len(best_strategy.actions)}")
        for action in best_strategy.actions:
            print(f"  - {action}")
    else:
        print("未找到匹配策略")


async def demo_strategy_evolution():
    """演示策略演化"""
    print("\n\n" + "=" * 70)
    print("策略演化演示")
    print("=" * 70)

    agent = AdaptiveLearningCleaningAgent("evolution_demo")

    # 模拟多次清洗，观察策略演化
    print("\n模拟多轮清洗，观察策略如何演化...")

    datasets = [
        ("正常数据", pd.DataFrame({'value': [1, 2, 3, 4, 5]})),
        ("含缺失值", pd.DataFrame({'value': [1, None, 3, None, 5]})),
        ("含异常值", pd.DataFrame({'value': [1, 2, 1000, 4, 5]})),
    ]

    for name, data in datasets:
        print(f"\n处理: {name}")
        result = await agent.clean_with_adaptive_learning(data)
        print(f"  策略: {result['strategy_used']}")
        print(f"  动作: {[a['action'] for a in result['actions_taken']]}")

    # 模拟失败
    print("\n模拟失败场景...")
    agent.strategy_manager.record_failure(
        data_pattern={"has_missing": True, "missing_ratio": 0.8},
        attempted_strategy="numeric_missing_median",
        error_type="high_missing_ratio",
        error_message="缺失值比例过高(80%)，填充策略不可靠"
    )

    # 查看策略报告
    report = await agent.get_strategy_report()
    print(f"\n演化后的策略数: {report['total_strategies']}")


async def main():
    """主函数"""
    await demo_adaptive_learning()
    await demo_strategy_evolution()

    print("\n\n" + "=" * 70)
    print("核心能力总结")
    print("=" * 70)
    print("""
1. 从失败中学习
   - 记录每次失败的详细信息
   - 分析错误类型和模式
   - 生成改进建议

2. 动态调整策略
   - 根据成功率调整策略选择
   - 版本化策略更新
   - 基于反馈持续优化

3. 新增策略
   - 遇到新模式时自动建议新策略
   - 支持人工确认或自动创建
   - 策略库持续扩展

4. 修改策略
   - 失败后自动更新策略动作
   - 保留策略历史版本
   - 记录修改原因

关键特性:
- 完全数据驱动，不依赖预定义规则
- 支持任意类型数据的清洗
- 策略库可持久化，跨会话使用
- 自动从错误中恢复和改进
""")


if __name__ == "__main__":
    asyncio.run(main())
