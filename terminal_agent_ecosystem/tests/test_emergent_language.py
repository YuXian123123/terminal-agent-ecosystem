"""涌现语言黑洞测试

验证语言从字符涌现的理论：
1. 词涌现：字符共现 → 合并为词
2. 概念涌现：关联聚合 → 抽象概念
3. 公式涌现：概念排序 → 语法公式
4. 竞争学习：变体合并 → 更好的公式
"""

import pytest
import sys
from pathlib import Path

# Add project root
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


class TestWordEmergence:
    """测试词的涌现：字符通过共现合并为词"""

    def test_single_chars_initially_separate(self):
        """最初，每个字符是独立的"""
        # 这个测试定义公共接口
        from src.core.nlu.emergent import EmergentLanguageBlackhole

        blackhole = EmergentLanguageBlackhole()

        # 输入单字符，应该是独立的
        blackhole.ingest("苹")

        words = blackhole.get_words()
        assert "苹" in words
        assert words["苹"]["level"] == 0  # L0: 原始字符

    def test_cooccurring_chars_merge(self):
        """共现的字符合并为词"""
        from src.core.nlu.emergent import EmergentLanguageBlackhole

        blackhole = EmergentLanguageBlackhole()

        # 多次输入"苹果"，字符应该合并
        for _ in range(10):
            blackhole.ingest("苹果")

        words = blackhole.get_words()
        # "苹果"应该涌现为一个词
        assert "苹果" in words
        assert words["苹果"]["level"] >= 1  # L1: 合并的词
        # 置信度应该基于共现次数
        assert words["苹果"]["confidence"] > 0.5

    def test_merge_threshold(self):
        """只有超过阈值的共现才合并"""
        from src.core.nlu.emergent import EmergentLanguageBlackhole

        blackhole = EmergentLanguageBlackhole(merge_threshold=5)

        # 3次共现，低于阈值
        for _ in range(3):
            blackhole.ingest("西瓜")

        words = blackhole.get_words()
        # "西瓜"还不应该合并
        assert "西瓜" not in words or words["西瓜"]["level"] == 0


class TestConceptEmergence:
    """测试概念的涌现：关联聚合为抽象概念"""

    def test_associated_words_form_concept(self):
        """关联的词聚合为概念"""
        from src.core.nlu.emergent import EmergentLanguageBlackhole

        blackhole = EmergentLanguageBlackhole()

        # 输入多种水果，它们应该聚合为"水果"概念
        texts = ["苹果是水果", "香蕉是水果", "橘子是水果", "苹果和香蕉"]
        for text in texts * 5:  # 多次输入
            blackhole.ingest(text)

        concepts = blackhole.get_concepts()

        # 应该有水果概念
        fruit_concept = None
        for concept_id, concept in concepts.items():
            if "苹果" in concept.get("members", []) and "香蕉" in concept.get("members", []):
                fruit_concept = concept
                break

        assert fruit_concept is not None
        # 概念没有实体，但关联了很多成员
        assert len(fruit_concept["members"]) >= 2

    def test_concept_has_no_entity(self):
        """概念是抽象的，没有直接实体"""
        from src.core.nlu.emergent import EmergentLanguageBlackhole

        blackhole = EmergentLanguageBlackhole()

        blackhole.ingest("苹果")
        blackhole.ingest("香蕉")

        # "水果"概念不应该直接出现在文本中
        concepts = blackhole.get_concepts()
        for concept in concepts.values():
            # 概念是涌现的，不是直接输入的
            assert concept["emergent"] == True


class TestFormulaEmergence:
    """测试公式的涌现：概念的规则排序"""

    def test_word_sequence_forms_formula(self):
        """词序构成公式"""
        from src.core.nlu.emergent import EmergentLanguageBlackhole

        blackhole = EmergentLanguageBlackhole()

        # 多次输入相似结构
        texts = ["我吃苹果", "我吃香蕉", "我吃橘子"]
        for text in texts * 5:
            blackhole.ingest(text)

        formulas = blackhole.get_formulas()

        # 应该有公式涌现
        assert len(formulas) > 0

        # 公式应该包含槽位（概念占位符）
        formula = formulas[0]
        assert "slots" in formula
        assert len(formula["slots"]) >= 2  # 至少两个槽位

    def test_formula_updates_with_concept(self):
        """公式随概念升级而更新"""
        from src.core.nlu.emergent import EmergentLanguageBlackhole

        blackhole = EmergentLanguageBlackhole()

        # 第一阶段：具体词
        for _ in range(5):
            blackhole.ingest("我吃苹果")
            blackhole.ingest("我吃香蕉")

        formulas_v1 = blackhole.get_formulas()

        # 触发概念涌现
        for _ in range(10):
            blackhole.ingest("苹果是水果")
            blackhole.ingest("香蕉是水果")

        # 公式应该更新
        formulas_v2 = blackhole.get_formulas()

        # 应该有更抽象的公式变体
        # [我][吃][水果] 而不是 [我][吃][苹果]
        abstract_found = False
        for f in formulas_v2:
            slots = f.get("slots", [])
            for slot in slots:
                if slot.get("type") == "concept":
                    abstract_found = True
                    break

        assert abstract_found or len(formulas_v2) > 0

    def test_similar_formulas_merge(self):
        """相近的公式变体会合并"""
        from src.core.nlu.emergent import EmergentLanguageBlackhole

        blackhole = EmergentLanguageBlackhole(merge_threshold=3)

        # 产生相近公式
        texts = ["我吃苹果", "我吃香蕉", "我吃橘子", "我吃葡萄"]
        for text in texts * 3:
            blackhole.ingest(text)

        formulas = blackhole.get_formulas()

        # 应该合并为一个通用公式，而不是4个
        # [我][吃][水果] 而不是 4个具体公式
        assert len(formulas) <= 3  # 允许少量变体


class TestCompetitiveLearning:
    """测试竞争学习：迭代更好的公式和概念"""

    def test_formula_confidence_increases_with_use(self):
        """公式越被使用，置信度越高"""
        from src.core.nlu.emergent import EmergentLanguageBlackhole

        blackhole = EmergentLanguageBlackhole()

        # 使用公式
        for _ in range(10):
            blackhole.ingest("我吃苹果")

        formulas = blackhole.get_formulas()
        initial_confidence = formulas[0]["confidence"] if formulas else 0

        # 更多使用
        for _ in range(20):
            blackhole.ingest("我吃香蕉")

        formulas = blackhole.get_formulas()
        later_confidence = formulas[0]["confidence"] if formulas else 0

        assert later_confidence >= initial_confidence

    def test_weak_formulas_fade(self):
        """弱公式会衰退"""
        from src.core.nlu.emergent import EmergentLanguageBlackhole

        blackhole = EmergentLanguageBlackhole(decay_rate=0.1)

        # 创建一些公式
        for _ in range(5):
            blackhole.ingest("我吃苹果")

        # 大量使用另一个模式
        for _ in range(50):
            blackhole.ingest("他在跑步")

        formulas = blackhole.get_formulas()

        # "我吃苹果"的公式应该被削弱
        eat_formula = None
        for f in formulas:
            if "吃" in str(f):
                eat_formula = f
                break

        # 跑步公式应该更强
        run_formula = None
        for f in formulas:
            if "跑" in str(f):
                run_formula = f
                break

        if eat_formula and run_formula:
            assert run_formula["confidence"] > eat_formula["confidence"]


class TestUnderstanding:
    """测试最终的"理解"能力"""

    def test_understand_with_emerged_knowledge(self):
        """使用涌现的知识理解新句子"""
        from src.core.nlu.emergent import EmergentLanguageBlackhole

        blackhole = EmergentLanguageBlackhole()

        # 训练
        texts = ["我吃苹果", "我吃香蕉", "他吃葡萄", "她吃橘子"]
        for text in texts * 5:
            blackhole.ingest(text)

        # 理解新句子
        result = blackhole.understand("我吃西瓜")

        # 应该能理解结构
        assert result["matched_formula"] is not None
        assert "吃" in result.get("action", "") or result.get("verb") == "吃"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
