"""涌现语言黑洞

核心理论：
1. L0: 字符层 - 原始输入
2. L1: 词层 - 共现合并
3. L2: 概念层 - 关联聚合
4. L3: 公式层 - 顺序规则
5. L4: 优化层 - 竞争学习

引力模型：
- 共现次数 = 质量
- 关联强度 = 引力
- 越深的层越抽象
"""

from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import math


@dataclass
class Word:
    """涌现的词"""
    text: str
    level: int = 0  # 层级：0=字符, 1=词, 2=概念词
    confidence: float = 0.0
    cooccurrence_count: int = 0
    components: List[str] = field(default_factory=list)  # 组成部分
    purity: float = 1.0  # 词纯度（1.0=纯净词，低=噪声词）
    is_valid: bool = True  # 是否有效词


@dataclass
class Concept:
    """涌现的概念（无实体，关联多个成员）"""
    concept_id: str
    members: List[str] = field(default_factory=list)  # 关联的词
    level: int = 2  # 概念层
    confidence: float = 0.0
    emergent: bool = True  # 涌现的，非直接输入
    label: Optional[str] = None  # 可选的标签（如"水果"）


@dataclass
class Formula:
    """涌现的公式（概念的规则排序）"""
    formula_id: str
    slots: List[Dict[str, Any]] = field(default_factory=list)  # 槽位
    level: int = 3  # 公式层
    confidence: float = 0.0
    usage_count: int = 0
    source_texts: List[str] = field(default_factory=list)
    abstract_slots: List[Dict[str, Any]] = field(default_factory=list)  # 抽象槽位（用概念）
    pattern_signature: str = ""  # 模式签名（用于合并相似公式）


@dataclass
class Understanding:
    """理解结果"""
    matched_formula: Optional[Formula] = None
    slots_filled: Dict[str, str] = field(default_factory=dict)
    action: Optional[str] = None
    verb: Optional[str] = None
    confidence: float = 0.0


class EmergentLanguageBlackhole:
    """涌现语言黑洞

    语言从底层字符涌现到高层语法。

    公共接口：
    - ingest(text): 输入文本，触发涌现
    - get_words(): 获取所有涌现的词
    - get_concepts(): 获取所有涌现的概念
    - get_formulas(): 获取所有涌现的公式
    - understand(text): 使用涌现知识理解文本
    """

    def __init__(
        self,
        merge_threshold: int = 5,  # 词合并阈值
        concept_threshold: int = 3,  # 概念形成阈值
        decay_rate: float = 0.05,  # 衰减率
    ):
        self.merge_threshold = merge_threshold
        self.concept_threshold = concept_threshold
        self.decay_rate = decay_rate

        # 涌现的知识结构
        self._words: Dict[str, Word] = {}
        self._concepts: Dict[str, Concept] = {}
        self._formulas: List[Formula] = []

        # 统计数据（用于涌现）
        self._char_cooccurrence: Dict[Tuple[str, str], int] = defaultdict(int)
        self._word_cooccurrence: Dict[Tuple[str, str], int] = defaultdict(int)
        self._sequence_patterns: Dict[str, int] = defaultdict(int)

        # 概念映射
        self._word_to_concept: Dict[str, str] = {}

        # 公式计数器
        self._formula_counter = 0

    def ingest(self, text: str) -> None:
        """摄入文本，触发涌现学习

        1. 分解为字符
        2. 统计共现
        3. 检查合并（词涌现）
        4. 检查概念聚合
        5. 检查公式形成
        """
        # 1. 字符处理
        chars = list(text)
        self._process_chars(chars)

        # 2. 使用现有词进行分词
        tokens = self._tokenize(text)

        # 3. 统计词共现
        self._process_tokens(tokens)

        # 4. 检查涌现
        self._check_word_emergence(chars)
        self._check_concept_emergence(tokens)
        self._check_formula_emergence(tokens, text)

    def _process_chars(self, chars: List[str]) -> None:
        """处理字符，统计共现"""
        # 添加单个字符作为词（L0）
        for char in chars:
            if char not in self._words:
                self._words[char] = Word(
                    text=char,
                    level=0,
                    confidence=0.1,
                    cooccurrence_count=0
                )

        # 统计相邻字符共现
        for i in range(len(chars) - 1):
            pair = (chars[i], chars[i + 1])
            self._char_cooccurrence[pair] += 1

    def _tokenize(self, text: str) -> List[str]:
        """使用涌现的词进行分词

        改进：
        1. 只使用有效词（is_valid=True）
        2. 优先使用高纯度词
        3. 正向最大匹配
        """
        tokens = []
        remaining = text

        # 按长度和纯度排序，优先匹配长词、高纯度词
        valid_words = [w for w in self._words.values() if w.level >= 1 and w.is_valid]
        sorted_words = sorted(
            valid_words,
            key=lambda x: (-len(x.text), -x.purity, -x.confidence)
        )

        while remaining:
            matched = False
            for word in sorted_words:
                if remaining.startswith(word.text):
                    tokens.append(word.text)
                    remaining = remaining[len(word.text):]
                    matched = True
                    break

            if not matched:
                # 没有匹配的词，取单个字符
                if remaining:
                    tokens.append(remaining[0])
                    remaining = remaining[1:]

        return tokens

    def _process_tokens(self, tokens: List[str]) -> None:
        """处理词序列，统计共现"""
        # 统计所有词对共现（不只是相邻）
        for i in range(len(tokens)):
            for j in range(i + 1, len(tokens)):
                pair = (tokens[i], tokens[j])
                self._word_cooccurrence[pair] += 1

        # 统计相邻词共现（用于序列）
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            self._word_cooccurrence[pair] += 1

        # 统计序列模式
        if len(tokens) >= 2:
            pattern = " ".join(tokens)
            self._sequence_patterns[pattern] += 1

    def _check_word_emergence(self, chars: List[str]) -> None:
        """检查词涌现：字符合并

        改进：
        1. 过滤噪声词（虚词组合）
        2. 计算词纯度
        3. 只保留高质量词
        """
        # 常见虚词/停用词
        stop_chars = {
            '是', '的', '了', '和', '在', '有', '不', '我', '你', '他',
            '她', '它', '这', '那', '就', '也', '都', '会', '能', '要',
            '着', '过', '把', '被', '给', '让', '向', '从', '到', '对',
        }

        for i in range(len(chars) - 1):
            char1, char2 = chars[i], chars[i + 1]
            pair = (char1, char2)
            count = self._char_cooccurrence[pair]

            # 超过阈值，合并为词
            if count >= self.merge_threshold:
                merged = char1 + char2

                # 计算词纯度
                purity = self._calculate_word_purity(merged, char1, char2, stop_chars)

                # 跳过低纯度词
                if purity < 0.3:
                    continue

                if merged not in self._words:
                    self._words[merged] = Word(
                        text=merged,
                        level=1,  # L1: 合并的词
                        confidence=count / (self.merge_threshold * 2),
                        cooccurrence_count=count,
                        components=[char1, char2],
                        purity=purity,
                        is_valid=purity >= 0.5
                    )
                else:
                    # 更新置信度
                    word = self._words[merged]
                    word.cooccurrence_count = count
                    word.confidence = min(1.0, count / (self.merge_threshold * 2))
                    word.purity = max(word.purity, purity)
                    word.is_valid = word.purity >= 0.5

        # 尝试三字词涌现
        self._check_trigram_emergence(chars)

    def _calculate_word_purity(
        self,
        merged: str,
        char1: str,
        char2: str,
        stop_chars: set
    ) -> float:
        """计算词的纯度

        纯度衡量词是否是有意义的独立词：
        - 不包含停用词：高纯度
        - 包含一个停用词：中等纯度
        - 两个都是停用词：低纯度
        """
        # 两个都是停用词 -> 低纯度
        if char1 in stop_chars and char2 in stop_chars:
            return 0.1

        # 一个是停用词 -> 中等纯度
        if char1 in stop_chars or char2 in stop_chars:
            # 但如果是常见的名词后缀（如果、子、头），可能仍然有效
            noun_suffixes = {'果', '子', '头', '儿', '性', '化'}
            if char2 in noun_suffixes:
                return 0.6
            return 0.4

        # 都不是停用词 -> 高纯度
        return 1.0

    def _check_trigram_emergence(self, chars: List[str]) -> None:
        """检查三字词涌现"""
        # 常见停用词
        stop_chars = {
            '是', '的', '了', '和', '在', '有', '不', '我', '你', '他',
            '她', '它', '这', '那', '就', '也', '都', '会', '能', '要',
        }

        for i in range(len(chars) - 2):
            trigram = chars[i] + chars[i + 1] + chars[i + 2]
            pair1 = (chars[i], chars[i + 1])
            pair2 = (chars[i + 1], chars[i + 2])

            count1 = self._char_cooccurrence.get(pair1, 0)
            count2 = self._char_cooccurrence.get(pair2, 0)

            if count1 >= self.merge_threshold and count2 >= self.merge_threshold:
                trigram_count = min(count1, count2)

                # 计算纯度
                stop_count = sum(1 for c in trigram if c in stop_chars)
                purity = 1.0 - stop_count / 3

                # 跳过低纯度三字词
                if purity < 0.3:
                    continue

                if trigram not in self._words:
                    self._words[trigram] = Word(
                        text=trigram,
                        level=1,
                        confidence=trigram_count / (self.merge_threshold * 3),
                        cooccurrence_count=trigram_count,
                        components=[chars[i], chars[i + 1], chars[i + 2]],
                        purity=purity,
                        is_valid=purity >= 0.5
                    )

    def _check_concept_emergence(self, tokens: List[str]) -> None:
        """检查概念涌现：关联聚合

        核心逻辑：
        1. 找到共享关联的词群（如：苹果、香蕉都关联到"水果"）
        2. 如果多个L1+的词共享同一个关联词，形成概念
        3. 概念没有实体，但关联多个成员

        关键改进：
        - 使用字符级共现来发现概念
        - "水果"是概念标签，因为它与苹果、香蕉、橘子都共现
        """
        # 构建词的关联图（只看L1+的词）
        word_associations: Dict[str, set] = defaultdict(set)

        for (w1, w2), count in self._word_cooccurrence.items():
            if count >= self.concept_threshold:
                # 只考虑涌现的词（L1+）
                w1_is_word = w1 in self._words and self._words[w1].level >= 1
                w2_is_word = w2 in self._words and self._words[w2].level >= 1

                if w1_is_word or w2_is_word:
                    word_associations[w1].add(w2)
                    word_associations[w2].add(w1)

        # 也用字符级共现来补充
        for (c1, c2), count in self._char_cooccurrence.items():
            if count >= self.merge_threshold * 2:
                word_associations[c1].add(c2)
                word_associations[c2].add(c1)

        # 寻找概念：多个词都关联到同一个词
        # 那个被多个词关联的词就是概念标签
        for token, associated in word_associations.items():
            # 找到关联中的L1+词
            word_members = [
                w for w in associated
                if w in self._words and self._words[w].level >= 1 and w != token
            ]

            if len(word_members) >= 2:
                # 这些词都关联到token，token可能是概念
                # 但只对L1+的token创建概念
                if token in self._words and self._words[token].level >= 1:
                    self._create_or_update_concept(token, word_members)

                # 也检查token是否是概念标签（即使token本身是概念）
                # 例如：苹果、香蕉、橘子都关联"水果"→ 水果是概念
                for other_token in associated:
                    if other_token in self._words and self._words[other_token].level >= 1:
                        other_assoc = word_associations.get(other_token, set())
                        other_word_members = [
                            w for w in other_assoc
                            if w in self._words and self._words[w].level >= 1 and w != other_token
                        ]
                        if len(other_word_members) >= 2:
                            self._create_or_update_concept(other_token, other_word_members)

    def _find_cluster(
        self,
        center: str,
        associated: set,
        word_associations: Dict[str, set]
    ) -> List[str]:
        """找到形成聚类的词群"""
        cluster = []

        for word in associated:
            # 检查该词是否也与center有共同关联
            word_assoc = word_associations.get(word, set())
            common = associated & word_assoc

            if len(common) >= 1:
                cluster.append(word)

        return cluster

    def _create_or_update_concept(self, label: str, members: List[str]) -> None:
        """创建或更新概念"""
        # 检查是否已存在相似概念
        concept_id = f"concept_{label}"

        if concept_id not in self._concepts:
            self._concepts[concept_id] = Concept(
                concept_id=concept_id,
                members=members,
                level=2,
                confidence=len(members) / 10,
                emergent=True,
                label=label
            )

            # 更新词到概念的映射
            for member in members:
                self._word_to_concept[member] = concept_id
        else:
            # 更新成员
            concept = self._concepts[concept_id]
            for member in members:
                if member not in concept.members:
                    concept.members.append(member)
                    self._word_to_concept[member] = concept_id

            concept.confidence = len(concept.members) / 10

    def _check_formula_emergence(self, tokens: List[str], source_text: str) -> None:
        """检查公式涌现：顺序规则

        改进：
        1. 生成抽象槽位（用概念替换具体词）
        2. 合并相似公式（相同抽象模式）
        3. 公式升级：当概念升级时，公式也升级
        """
        if len(tokens) < 2:
            return

        # 生成抽象槽位
        abstract_slots = self._create_abstract_slots(tokens)

        # 生成模式签名（用于合并相似公式）
        pattern_signature = self._create_pattern_signature(abstract_slots)

        # 检查是否已存在相同签名的公式
        for formula in self._formulas:
            if formula.pattern_signature == pattern_signature:
                # 合并到已有公式
                formula.usage_count += 1
                formula.confidence = min(1.0, formula.usage_count / 10)
                formula.source_texts.append(source_text)
                # 更新槽位的词变体
                self._update_formula_slots(formula, tokens)
                return

        # 创建新公式
        pattern_key = " ".join(tokens)
        count = self._sequence_patterns.get(pattern_key, 1)

        self._formula_counter += 1
        slots = [{"text": t, "type": "word"} for t in tokens]

        self._formulas.append(Formula(
            formula_id=f"formula_{self._formula_counter}",
            slots=slots,
            level=3,
            confidence=count / 10,
            usage_count=count,
            source_texts=[source_text],
            abstract_slots=abstract_slots,
            pattern_signature=pattern_signature
        ))

    def _create_abstract_slots(self, tokens: List[str]) -> List[Dict[str, Any]]:
        """创建抽象槽位

        将具体词替换为概念：
        - 苹果 → [水果]
        - 香蕉 → [水果]
        - 吃 → [动作]
        """
        abstract_slots = []

        for token in tokens:
            slot = {"text": token, "type": "word", "concepts": []}

            # 查找该词所属的概念
            if token in self._word_to_concept:
                concept_id = self._word_to_concept[token]
                if concept_id in self._concepts:
                    concept = self._concepts[concept_id]
                    slot["concepts"].append(concept.label)
                    slot["type"] = "concept_member"

            # 检查是否是动作词（简化判断：中间位置且不是概念成员）
            if not slot["concepts"]:
                # 检查是否在多个句子的相同位置出现
                if self._is_likely_action(token):
                    slot["type"] = "action"

            abstract_slots.append(slot)

        return abstract_slots

    def _is_likely_action(self, token: str) -> bool:
        """判断是否可能是动作词"""
        # 常见动词
        common_verbs = {
            '吃', '喝', '走', '跑', '看', '听', '说', '写', '读', '想',
            '买', '卖', '做', '用', '给', '拿', '放', '打', '开', '关',
        }
        return token in common_verbs

    def _create_pattern_signature(self, abstract_slots: List[Dict[str, Any]]) -> str:
        """创建模式签名

        例如：
        - [我][吃][苹果] → "word:action:concept_member"
        - [我][吃][香蕉] → "word:action:concept_member" (相同签名，会合并)
        """
        parts = []
        for slot in abstract_slots:
            if slot["concepts"]:
                parts.append(f"concept:{slot['concepts'][0]}")
            else:
                parts.append(f"{slot['type']}:{slot['text']}")

        return "|".join(parts)

    def _update_formula_slots(self, formula: Formula, tokens: List[str]) -> None:
        """更新公式槽位，添加新的词变体"""
        for i, token in enumerate(tokens):
            if i < len(formula.slots):
                # 添加变体
                formula.slots[i]["variants"] = formula.slots[i].get("variants", [])
                if token not in formula.slots[i]["variants"]:
                    formula.slots[i]["variants"].append(token)

    def _formula_similarity(self, formula: Formula, tokens: List[str]) -> float:
        """计算公式与token序列的相似度"""
        formula_tokens = [s["text"] for s in formula.slots]
        if len(formula_tokens) != len(tokens):
            return 0.0

        matches = sum(1 for a, b in zip(formula_tokens, tokens) if a == b)
        return matches / len(tokens)

    def get_words(self) -> Dict[str, Dict[str, Any]]:
        """获取所有涌现的词"""
        return {
            text: {
                "level": word.level,
                "confidence": word.confidence,
                "cooccurrence_count": word.cooccurrence_count,
                "components": word.components,
                "purity": word.purity,
                "is_valid": word.is_valid,
            }
            for text, word in self._words.items()
        }

    def get_concepts(self) -> Dict[str, Dict[str, Any]]:
        """获取所有涌现的概念"""
        return {
            c.concept_id: {
                "members": c.members,
                "level": c.level,
                "confidence": c.confidence,
                "emergent": c.emergent,
                "label": c.label,
            }
            for c in self._concepts.values()
        }

    def get_formulas(self) -> List[Dict[str, Any]]:
        """获取所有涌现的公式"""
        return [
            {
                "formula_id": f.formula_id,
                "slots": f.slots,
                "abstract_slots": f.abstract_slots,
                "pattern_signature": f.pattern_signature,
                "level": f.level,
                "confidence": f.confidence,
                "usage_count": f.usage_count,
            }
            for f in self._formulas
        ]

    def understand(self, text: str) -> Dict[str, Any]:
        """使用涌现知识理解文本

        改进：
        1. 使用抽象公式匹配
        2. 填充槽位
        3. 返回更丰富的理解结果
        """
        tokens = self._tokenize(text)

        # 生成输入的抽象槽位
        input_abstract = self._create_abstract_slots(tokens)
        input_signature = self._create_pattern_signature(input_abstract)

        # 尝试匹配公式（优先匹配抽象模式）
        best_formula = None
        best_similarity = 0.0
        match_type = "none"

        for formula in self._formulas:
            # 1. 先尝试精确签名匹配
            if formula.pattern_signature == input_signature:
                best_formula = formula
                best_similarity = 1.0
                match_type = "exact_signature"
                break

            # 2. 尝试抽象槽位匹配
            abstract_sim = self._abstract_similarity(formula.abstract_slots, input_abstract)
            if abstract_sim > best_similarity:
                best_similarity = abstract_sim
                best_formula = formula
                match_type = "abstract_match"

            # 3. 尝试具体词匹配
            token_sim = self._formula_similarity(formula, tokens)
            if token_sim > best_similarity:
                best_similarity = token_sim
                best_formula = formula
                match_type = "token_match"

        result = {
            "matched_formula": best_formula.formula_id if best_formula else None,
            "tokens": tokens,
            "confidence": best_similarity,
            "match_type": match_type,
            "slots_filled": {},
            "action": None,
            "verb": None,
            "abstract_slots": input_abstract,
        }

        # 填充槽位
        if best_formula:
            result["slots_filled"] = self._fill_slots(best_formula, tokens)

        # 提取动作词
        for i, token in enumerate(tokens):
            if token in self._words and self._words[token].level >= 1:
                # 检查是否在中间位置
                if 0 < i < len(tokens) - 1:
                    result["verb"] = token
                    result["action"] = token
                    break

        return result

    def _abstract_similarity(
        self,
        formula_slots: List[Dict],
        input_slots: List[Dict]
    ) -> float:
        """计算抽象槽位相似度"""
        if len(formula_slots) != len(input_slots):
            return 0.0

        matches = 0
        for f_slot, i_slot in zip(formula_slots, input_slots):
            # 检查概念是否匹配
            f_concepts = set(f_slot.get("concepts", []))
            i_concepts = set(i_slot.get("concepts", []))

            if f_concepts and i_concepts and f_concepts & i_concepts:
                matches += 1
            elif f_slot.get("type") == i_slot.get("type"):
                matches += 0.5

        return matches / len(formula_slots) if formula_slots else 0.0

    def _fill_slots(self, formula: Formula, tokens: List[str]) -> Dict[str, str]:
        """填充公式槽位"""
        filled = {}

        for i, (slot, token) in enumerate(zip(formula.slots, tokens)):
            slot_name = f"slot_{i}"

            # 使用概念标签作为槽位名
            if slot.get("concepts"):
                slot_name = slot["concepts"][0]
            elif slot.get("type") == "action":
                slot_name = "action"

            filled[slot_name] = token

        return filled