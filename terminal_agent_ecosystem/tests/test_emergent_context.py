"""涌现式上下文管理测试

验证上下文保持能力从数据涌现：
1. 槽位填充模式涌现：从成功对话学习什么表达填什么槽位
2. 指代消解涌现：学习"它"、"这个"指代什么
3. 跨轮次状态保持
"""

import pytest
import sys
from pathlib import Path

# Add project root
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


class TestSlotFillerEmergence:
    """测试槽位填充模式的涌现"""

    def test_time_expression_fills_time_slot(self):
        """时间表达应该填充时间槽位（从数据涌现）"""
        from src.core.nlu.emergent.context import EmergentContextManager

        context = EmergentContextManager()

        # 从成功对话学习：观察到"上个月"成功填充了time_range槽位
        context.learn_slot_filling(
            dialogue=[
                {"role": "user", "text": "分析销售数据", "intent": "analyze"},
                {"role": "assistant", "text": "请问时间范围？"},
                {"role": "user", "text": "上个月"},
                {"role": "assistant", "text": "好的", "slots": {"time_range": "上个月"}},
            ],
            success=True
        )

        # 验证：学到了"上个月"可以填充time_range
        fillers = context.get_slot_fillers("time_range")
        assert "上个月" in fillers
        assert fillers["上个月"] > 0  # 有置信度

    def test_multiple_time_expressions_learned(self):
        """多个时间表达都应该学会"""
        from src.core.nlu.emergent.context import EmergentContextManager

        context = EmergentContextManager()

        # 学习多个时间表达
        time_expressions = ["今天", "昨天", "本周", "上周", "本月", "上月"]
        for expr in time_expressions:
            context.learn_slot_filling(
                dialogue=[
                    {"role": "user", "text": "分析数据"},
                    {"role": "user", "text": expr},
                    {"role": "assistant", "slots": {"time_range": expr}},
                ],
                success=True
            )

        fillers = context.get_slot_fillers("time_range")
        for expr in time_expressions:
            assert expr in fillers, f"应该学会 '{expr}'"

    def test_unknown_expression_fills_slot(self):
        """未见过的表达也能通过涌现模式匹配"""
        from src.core.nlu.emergent.context import EmergentContextManager

        context = EmergentContextManager()

        # 学习一些时间表达
        for expr in ["上个月", "上季度", "上年度"]:
            context.learn_slot_filling(
                dialogue=[
                    {"role": "user", "text": expr},
                    {"slots": {"time_range": expr}},
                ],
                success=True
            )

        # "上周期" 虽然没见过，但与学到的模式相似
        # 应该能推断出它是时间表达
        prediction = context.predict_slot("上周期", context="time_range")
        assert prediction["slot_name"] == "time_range"
        assert prediction["confidence"] > 0.3  # 有一定置信度


class TestContextPreservation:
    """测试上下文保持"""

    def test_context_carries_over_turns(self):
        """上下文应该跨轮次保持"""
        from src.core.nlu.emergent.context import EmergentContextManager

        context = EmergentContextManager()

        # 第一轮：建立意图
        context.process_turn(
            user_input="分析销售数据",
            intent="analyze",
            confidence=0.9
        )

        # 验证：意图被保持
        assert context.get_current_intent() == "analyze"

        # 第二轮：填充槽位（需要先学习槽位填充模式）
        context.learn_slot_filling(
            dialogue=[
                {"role": "user", "text": "上个月"},
                {"slots": {"time_range": "上个月"}},
            ],
            success=True
        )
        context.process_turn(
            user_input="上个月",
            intent=None,
            confidence=0.0
        )

        # 验证：槽位被填充，意图保持
        assert context.get_current_intent() == "analyze"
        slots = context.get_filled_slots()
        assert "time_range" in slots

    def test_deixis_resolution(self):
        """指代消解应该涌现"""
        from src.core.nlu.emergent.context import EmergentContextManager

        context = EmergentContextManager()

        # 学习指代模式
        context.learn_deixis(
            dialogue=[
                {"role": "user", "text": "分析销售数据"},
                {"role": "user", "text": "生成它的报告"},
                {"role": "assistant", "resolved": {"它": "销售数据"}},
            ],
            success=True
        )

        # 学习意图触发词（用于实体提取）
        context.learn_slot_filling(
            dialogue=[
                {"role": "user", "text": "分析销售数据", "intent": "analyze"},
                {"slots": {"time_range": "销售数据"}},
            ],
            success=True
        )

        # 测试指代消解
        context.process_turn("分析用户数据", intent="analyze", confidence=0.9)
        context.process_turn("清洗它", intent="clean", confidence=0.9)

        resolved = context.get_deixis_resolution("它")
        assert resolved == "用户数据"


class TestSlotFillingFromContext:
    """测试从上下文填充槽位"""

    def test_fill_slot_from_learned_patterns(self):
        """使用学到的模式填充槽位"""
        from src.core.nlu.emergent.context import EmergentContextManager

        context = EmergentContextManager()

        # 先学习
        context.learn_slot_filling(
            dialogue=[
                {"role": "user", "text": "CRM"},
                {"slots": {"data_source": "CRM"}},
            ],
            success=True
        )

        # 测试填充
        context.process_turn("分析数据", intent="analyze", confidence=0.9)
        context.process_turn("CRM", intent=None, confidence=0.0)

        slots = context.get_filled_slots()
        assert slots.get("data_source") == "CRM"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
