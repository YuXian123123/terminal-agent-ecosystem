"""智能数据清洗智能体

使用机器学习和智能算法进行数据清洗，能够处理未见过的数据。
"""

import asyncio
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
import re
from collections import Counter

import pandas as pd
import numpy as np

from src.core.agent_base import ExpertAgent
from src.core.types import Task, TaskResult, AgentCapability, FileFormat
from src.core.types import MissingValueStrategy, CleanConfig


@dataclass
class DataQualityReport:
    """数据质量报告"""
    total_rows: int
    total_columns: int
    missing_values: Dict[str, int]
    duplicate_rows: int
    outliers: Dict[str, int]
    data_types: Dict[str, str]
    quality_score: float
    issues: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    column_patterns: Dict[str, Dict[str, Any]] = field(default_factory=dict)


class PatternLearner:
    """模式学习器 - 学习数据模式并进行智能识别"""

    def __init__(self):
        self.learned_patterns = {}
        self.confidence_threshold = 0.7

    def learn_from_data(self, data: pd.Series) -> Dict[str, Any]:
        """从数据中学习模式

        Args:
            data: 单列数据

        Returns:
            学习到的模式信息
        """
        pattern_info = {
            "data_type": self._infer_data_type(data),
            "pattern": None,
            "examples": [],
            "confidence": 0.0
        }

        # 学习数据类型模式
        if pattern_info["data_type"] == "text":
            # 学习文本模式
            pattern_info["pattern"] = self._learn_text_pattern(data)
            pattern_info["examples"] = data.dropna().head(5).tolist()
            pattern_info["confidence"] = self._calculate_pattern_confidence(data, pattern_info["pattern"])

        elif pattern_info["data_type"] == "numeric":
            # 学习数值模式
            pattern_info["pattern"] = self._learn_numeric_pattern(data)
            pattern_info["confidence"] = 0.9  # 数值类型置信度较高

        elif pattern_info["data_type"] == "datetime":
            pattern_info["pattern"] = self._learn_datetime_pattern(data)
            pattern_info["confidence"] = 0.85

        return pattern_info

    def _infer_data_type(self, data: pd.Series) -> str:
        """推断数据类型"""
        # 检查是否为日期时间
        if self._is_datetime(data):
            return "datetime"

        # 检查是否为数值
        if pd.api.types.is_numeric_dtype(data):
            return "numeric"

        # 默认为文本
        return "text"

    def _is_datetime(self, data: pd.Series) -> bool:
        """检查是否为日期时间类型"""
        sample = data.dropna().head(10)
        if len(sample) == 0:
            return False

        # 常见的日期时间格式
        datetime_patterns = [
            r'\d{4}-\d{2}-\d{2}',  # 2024-01-01
            r'\d{2}/\d{2}/\d{4}',  # 01/01/2024
            r'\d{4}/\d{2}/\d{2}',  # 2024/01/01
            r'\d{2}-\d{2}-\d{4}',  # 01-01-2024
        ]

        for value in sample:
            value_str = str(value)
            is_datetime = any(re.match(pattern, value_str) for pattern in datetime_patterns)
            if not is_datetime:
                return False

        return True

    def _learn_text_pattern(self, data: pd.Series) -> Dict[str, Any]:
        """学习文本数据的模式"""
        sample = data.dropna().astype(str)

        pattern_info = {
            "avg_length": sample.str.len().mean(),
            "length_std": sample.str.len().std(),
            "common_patterns": [],
            "char_distribution": {},
        }

        # 学习字符分布
        all_chars = ''.join(sample)
        char_freq = Counter(all_chars)
        pattern_info["char_distribution"] = dict(char_freq.most_common(10))

        # 识别常见模式（如邮箱、电话、身份证等）
        predefined_patterns = {
            "email": r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}',
            "phone_cn": r'1[3-9]\d{9}',
            "id_card_cn": r'\d{17}[\dXx]',
            "url": r'https?://[^\s]+',
            "ip_address": r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}',
        }

        for pattern_name, pattern_regex in predefined_patterns.items():
            matches = sample.str.contains(pattern_regex, regex=True)
            match_ratio = matches.sum() / len(sample)

            if match_ratio > 0.5:  # 超过50%匹配
                pattern_info["common_patterns"].append({
                    "name": pattern_name,
                    "regex": pattern_regex,
                    "match_ratio": match_ratio
                })

        return pattern_info

    def _learn_numeric_pattern(self, data: pd.Series) -> Dict[str, Any]:
        """学习数值数据的模式"""
        numeric_data = data.dropna()

        pattern_info = {
            "mean": numeric_data.mean(),
            "std": numeric_data.std(),
            "min": numeric_data.min(),
            "max": numeric_data.max(),
            "median": numeric_data.median(),
            "is_integer": numeric_data.apply(lambda x: float(x).is_integer()).all(),
        }

        # 识别数值范围
        q1 = numeric_data.quantile(0.25)
        q3 = numeric_data.quantile(0.75)
        iqr = q3 - q1

        pattern_info["normal_range"] = {
            "lower": q1 - 1.5 * iqr,
            "upper": q3 + 1.5 * iqr
        }

        return pattern_info

    def _learn_datetime_pattern(self, data: pd.Series) -> Dict[str, Any]:
        """学习日期时间数据的模式"""
        sample = data.dropna().head(10)

        # 识别日期格式
        formats = [
            "%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y",
            "%m/%d/%Y", "%Y-%m-%d %H:%M:%S"
        ]

        detected_format = None
        for fmt in formats:
            try:
                pd.to_datetime(sample, format=fmt)
                detected_format = fmt
                break
            except:
                continue

        return {"format": detected_format}

    def _calculate_pattern_confidence(self, data: pd.Series, pattern: Any) -> float:
        """计算模式的置信度"""
        if not pattern:
            return 0.0

        # 基于样本大小和一致性计算置信度
        sample_size = len(data.dropna())

        if sample_size < 10:
            return 0.5
        elif sample_size < 100:
            return 0.7
        else:
            return 0.85

    def detect_anomalies(self, data: pd.Series, pattern_info: Dict) -> List[int]:
        """基于学习到的模式检测异常值

        Args:
            data: 数据列
            pattern_info: 学习到的模式信息

        Returns:
            异常值的索引列表
        """
        anomalies = []
        data_type = pattern_info.get("data_type", "text")

        if data_type == "numeric":
            # 数值异常检测
            pattern = pattern_info.get("pattern", {})
            normal_range = pattern.get("normal_range", {})

            if normal_range:
                lower = normal_range.get("lower", -np.inf)
                upper = normal_range.get("upper", np.inf)

                anomalies = data[
                    (data < lower) | (data > upper)
                ].index.tolist()

        elif data_type == "text":
            # 文本异常检测（基于长度和字符分布）
            pattern = pattern_info.get("pattern", {})
            avg_length = pattern.get("avg_length", 0)
            length_std = pattern.get("length_std", 0)

            if avg_length > 0 and length_std > 0:
                # 长度异常
                lengths = data.dropna().str.len()
                anomalies = lengths[
                    (lengths < avg_length - 3 * length_std) |
                    (lengths > avg_length + 3 * length_std)
                ].index.tolist()

        return anomalies


class IntelligentDataCleaningAgent(ExpertAgent):
    """智能数据清洗智能体

    使用机器学习和模式识别进行智能数据清洗。
    能够处理未见过的数据类型。
    """

    def __init__(self, agent_id: Optional[str] = None):
        super().__init__(agent_id=agent_id, name="IntelligentDataCleaningAgent")
        self.pattern_learner = PatternLearner()
        self.learned_column_patterns = {}

    async def initialize(self) -> None:
        """初始化智能体"""
        await super().initialize()

    async def process_task(self, task: Task) -> TaskResult:
        """处理数据清洗任务"""
        operation = task.operation
        parameters = task.parameters
        data = task.data

        try:
            if operation == "learn_and_clean":
                result_data = await self.learn_and_clean(data, **parameters)
            elif operation == "assess_quality_intelligent":
                result_data = await self.assess_quality_intelligent(data)
            elif operation == "detect_anomalies_intelligent":
                result_data = await self.detect_anomalies_intelligent(data, **parameters)
            elif operation == "infer_and_fill_missing":
                result_data = await self.infer_and_fill_missing(data, **parameters)
            else:
                return TaskResult(
                    task_id=task.task_id,
                    agent_id=self.agent_id,
                    success=False,
                    error=f"不支持的操作: {operation}"
                )

            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=True,
                data=result_data if isinstance(result_data, pd.DataFrame) else None,
                statistics={"result": result_data if not isinstance(result_data, pd.DataFrame) else None}
            )

        except Exception as e:
            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=False,
                error=f"智能数据清洗失败: {str(e)}"
            )

    async def get_capabilities(self) -> List[AgentCapability]:
        """获取智能体能力描述"""
        return [
            AgentCapability(
                name="智能数据清洗",
                description="使用机器学习和模式识别进行智能数据清洗",
                input_formats=[FileFormat.CSV, FileFormat.JSON, FileFormat.EXCEL],
                output_formats=[FileFormat.CSV, FileFormat.JSON],
                supported_operations=[
                    "learn_and_clean",
                    "assess_quality_intelligent",
                    "detect_anomalies_intelligent",
                    "infer_and_fill_missing"
                ]
            )
        ]

    async def learn_and_clean(
        self,
        data: pd.DataFrame,
        learn_mode: str = "auto"
    ) -> pd.DataFrame:
        """学习数据模式并进行智能清洗

        Args:
            data: 要清洗的DataFrame
            learn_mode: 学习模式 ('auto', 'conservative', 'aggressive')

        Returns:
            清洗后的DataFrame
        """
        cleaned_data = data.copy()

        # 1. 学习每列的数据模式
        for column in data.columns:
            pattern_info = self.pattern_learner.learn_from_data(data[column])
            self.learned_column_patterns[column] = pattern_info

        # 2. 基于学习的模式进行智能清洗
        for column, pattern_info in self.learned_column_patterns.items():
            # 智能填充缺失值
            if data[column].isnull().sum() > 0:
                cleaned_data[column] = await self._smart_fill_missing(
                    cleaned_data[column],
                    pattern_info,
                    learn_mode
                )

            # 智能检测和处理异常值
            anomalies = self.pattern_learner.detect_anomalies(
                cleaned_data[column],
                pattern_info
            )

            if anomalies:
                cleaned_data = await self._handle_anomalies(
                    cleaned_data,
                    column,
                    anomalies,
                    pattern_info,
                    learn_mode
                )

        return cleaned_data

    async def assess_quality_intelligent(self, data: pd.DataFrame) -> DataQualityReport:
        """智能化质量评估

        Args:
            data: DataFrame

        Returns:
            智能质量报告
        """
        # 学习数据模式
        column_patterns = {}
        for column in data.columns:
            column_patterns[column] = self.pattern_learner.learn_from_data(data[column])

        # 基础统计
        total_rows = len(data)
        total_columns = len(data.columns)
        missing_values = data.isnull().sum().to_dict()
        duplicate_rows = data.duplicated().sum()

        # 智能异常检测
        outliers = {}
        for column, pattern_info in column_patterns.items():
            anomalies = self.pattern_learner.detect_anomalies(data[column], pattern_info)
            outliers[column] = len(anomalies)

        # 计算质量分数（基于学习的模式）
        quality_score = self._calculate_intelligent_quality_score(
            data, column_patterns, missing_values, duplicate_rows, outliers
        )

        # 生成智能建议
        issues, recommendations = self._generate_intelligent_recommendations(
            column_patterns, missing_values, outliers
        )

        # 数据类型推断
        data_types = {
            col: pattern_info["data_type"]
            for col, pattern_info in column_patterns.items()
        }

        return DataQualityReport(
            total_rows=total_rows,
            total_columns=total_columns,
            missing_values=missing_values,
            duplicate_rows=duplicate_rows,
            outliers=outliers,
            data_types=data_types,
            quality_score=quality_score,
            issues=issues,
            recommendations=recommendations,
            column_patterns=column_patterns
        )

    async def detect_anomalies_intelligent(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None
    ) -> Dict[str, List[int]]:
        """智能异常检测

        Args:
            data: DataFrame
            columns: 要检测的列

        Returns:
            异常值索引字典
        """
        if columns is None:
            columns = data.columns.tolist()

        all_anomalies = {}

        for column in columns:
            if column not in data.columns:
                continue

            # 学习该列的模式
            pattern_info = self.pattern_learner.learn_from_data(data[column])

            # 基于学习到的模式检测异常
            anomalies = self.pattern_learner.detect_anomalies(data[column], pattern_info)
            all_anomalies[column] = anomalies

        return all_anomalies

    async def infer_and_fill_missing(
        self,
        data: pd.DataFrame,
        strategy: str = "smart"
    ) -> pd.DataFrame:
        """推断并填充缺失值

        Args:
            data: DataFrame
            strategy: 填充策略 ('smart', 'predict', 'contextual')

        Returns:
            填充后的DataFrame
        """
        filled_data = data.copy()

        for column in data.columns:
            if data[column].isnull().sum() == 0:
                continue

            # 学习该列模式
            pattern_info = self.pattern_learner.learn_from_data(data[column])

            # 智能填充
            filled_data[column] = await self._smart_fill_missing(
                filled_data[column],
                pattern_info,
                strategy
            )

        return filled_data

    async def _smart_fill_missing(
        self,
        column: pd.Series,
        pattern_info: Dict,
        strategy: str
    ) -> pd.Series:
        """智能填充缺失值

        Args:
            column: 数据列
            pattern_info: 学习到的模式信息
            strategy: 填充策略

        Returns:
            填充后的数据列
        """
        filled_column = column.copy()
        missing_indices = column[column.isnull()].index

        if len(missing_indices) == 0:
            return filled_column

        data_type = pattern_info.get("data_type", "text")

        if data_type == "numeric":
            # 数值类型：使用学习的统计信息智能填充
            pattern = pattern_info.get("pattern", {})

            if strategy == "smart":
                # 使用中位数填充（更稳健）
                fill_value = pattern.get("median", column.median())
            elif strategy == "predict":
                # 可以扩展：使用回归预测
                fill_value = pattern.get("median", column.median())
            else:
                fill_value = pattern.get("median", column.median())

            filled_column[missing_indices] = fill_value

        elif data_type == "text":
            # 文本类型：基于模式填充
            pattern = pattern_info.get("pattern", {})

            if strategy == "smart":
                # 使用众数填充
                mode_value = column.mode()
                fill_value = mode_value.iloc[0] if len(mode_value) > 0 else ""
            elif strategy == "predict":
                # 可以扩展：使用语言模型生成
                fill_value = column.mode().iloc[0] if len(column.mode()) > 0 else ""
            else:
                fill_value = ""

            filled_column[missing_indices] = fill_value

        elif data_type == "datetime":
            # 日期时间类型
            # 使用最常见的日期或中位数日期
            median_date = pd.to_datetime(column.dropna()).quantile(0.5)
            filled_column[missing_indices] = median_date

        return filled_column

    async def _handle_anomalies(
        self,
        data: pd.DataFrame,
        column: str,
        anomaly_indices: List[int],
        pattern_info: Dict,
        mode: str
    ) -> pd.DataFrame:
        """处理异常值

        Args:
            data: DataFrame
            column: 列名
            anomaly_indices: 异常值索引
            pattern_info: 模式信息
            mode: 处理模式

        Returns:
            处理后的DataFrame
        """
        handled_data = data.copy()

        data_type = pattern_info.get("data_type", "text")

        if data_type == "numeric":
            pattern = pattern_info.get("pattern", {})
            normal_range = pattern.get("normal_range", {})

            # 将异常值裁剪到正常范围
            if mode == "conservative":
                # 保守模式：裁剪到边界
                lower = normal_range.get("lower", handled_data[column].min())
                upper = normal_range.get("upper", handled_data[column].max())

                handled_data.loc[anomaly_indices, column] = handled_data.loc[anomaly_indices, column].clip(
                    lower=lower, upper=upper
                )
            elif mode == "aggressive":
                # 激进模式：替换为中位数
                median = handled_data[column].median()
                handled_data.loc[anomaly_indices, column] = median

        return handled_data

    def _calculate_intelligent_quality_score(
        self,
        data: pd.DataFrame,
        column_patterns: Dict,
        missing_values: Dict,
        duplicate_rows: int,
        outliers: Dict
    ) -> float:
        """计算智能质量分数"""
        # 基础分数
        score = 100.0

        total_cells = data.size
        total_missing = sum(missing_values.values())
        missing_percentage = (total_missing / total_cells) * 100 if total_cells > 0 else 0

        # 1. 缺失值扣分
        score -= min(missing_percentage * 1.5, 30)

        # 2. 重复值扣分
        duplicate_percentage = (duplicate_rows / len(data)) * 100 if len(data) > 0 else 0
        score -= min(duplicate_percentage * 2, 20)

        # 3. 异常值扣分（基于学习的模式）
        total_outliers = sum(outliers.values())
        outlier_percentage = (total_outliers / total_cells) * 100 if total_cells > 0 else 0
        score -= min(outlier_percentage * 1, 20)

        # 4. 模式一致性加分
        pattern_confidence_scores = []
        for pattern_info in column_patterns.values():
            pattern_confidence_scores.append(pattern_info.get("confidence", 0))

        avg_confidence = np.mean(pattern_confidence_scores) if pattern_confidence_scores else 0
        score += min(avg_confidence * 10, 10)  # 最多加10分

        return max(min(score, 100.0), 0.0)  # 限制在0-100之间

    def _generate_intelligent_recommendations(
        self,
        column_patterns: Dict,
        missing_values: Dict,
        outliers: Dict
    ) -> Tuple[List[str], List[str]]:
        """生成智能建议"""
        issues = []
        recommendations = []

        # 分析每列的模式
        for column, pattern_info in column_patterns.items():
            data_type = pattern_info.get("data_type", "text")
            confidence = pattern_info.get("confidence", 0)

            # 模式置信度问题
            if confidence < 0.7:
                issues.append(f"列 '{column}' 的模式置信度较低: {confidence:.2f}")
                recommendations.append(f"建议对列 '{column}' 进行人工审核")

            # 缺失值问题
            missing_count = missing_values.get(column, 0)
            if missing_count > 0:
                issues.append(f"列 '{column}' 有 {missing_count} 个缺失值")

                if data_type == "numeric":
                    recommendations.append(f"列 '{column}' 可使用中位数或学习的统计值填充")
                elif data_type == "text":
                    recommendations.append(f"列 '{column}' 可使用众数或模式填充")

            # 异常值问题
            outlier_count = outliers.get(column, 0)
            if outlier_count > 0:
                issues.append(f"列 '{column}' 检测到 {outlier_count} 个异常值")

                if data_type == "numeric":
                    recommendations.append(f"列 '{column}' 的异常值可裁剪到正常范围或使用中位数替换")

        return issues, recommendations

    def __str__(self) -> str:
        """字符串表示"""
        return f"IntelligentDataCleaningAgent(id={self.agent_id})"

    def __repr__(self) -> str:
        """详细表示"""
        return (
            f"IntelligentDataCleaningAgent(agent_id={self.agent_id!r}, "
            f"learned_patterns={len(self.learned_column_patterns)})"
        )