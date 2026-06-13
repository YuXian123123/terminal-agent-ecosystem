"""结果处理器测试

测试 ResultHandler 的核心功能：
- 结果整合
- 报告生成
- 错误处理
"""

import pytest


class TestResultHandler:
    """测试结果处理器"""

    def test_create_handler(self):
        """测试创建处理器"""
        from src.core.scheduling.result_handler import ResultHandler

        handler = ResultHandler()
        assert handler is not None

    def test_process_successful_result(self):
        """测试处理成功结果"""
        from src.core.scheduling.result_handler import ResultHandler
        from src.core.scheduling.types import ScheduledTask, TaskStatus
        from src.core.thinking.types import CoordinationResult

        handler = ResultHandler()
        task = ScheduledTask(task_id="test_001", request="测试任务")

        # 模拟协调结果
        coordination = CoordinationResult(
            coordination_id="coord_001",
            original_task="测试任务",
            success=True,
            final_result={"data": "processed"},
            agents_used=["agent_001"]
        )

        result = handler.process(task, coordination)

        assert result["success"] is True
        assert "data" in result

    def test_process_failed_result(self):
        """测试处理失败结果"""
        from src.core.scheduling.result_handler import ResultHandler
        from src.core.scheduling.types import ScheduledTask
        from src.core.thinking.types import CoordinationResult

        handler = ResultHandler()
        task = ScheduledTask(task_id="test_002", request="失败任务")

        coordination = CoordinationResult(
            coordination_id="coord_002",
            original_task="失败任务",
            success=False,
            error="执行失败"
        )

        result = handler.process(task, coordination)

        assert result["success"] is False
        assert "error" in result

    def test_generate_report(self):
        """测试生成报告"""
        from src.core.scheduling.result_handler import ResultHandler
        from src.core.scheduling.types import ScheduledTask, TaskStatus

        handler = ResultHandler()
        task = ScheduledTask(
            task_id="test_003",
            request="报告测试任务",
            status=TaskStatus.COMPLETED
        )
        task.final_result = {"data": "result"}

        report = handler.generate_report(task)

        assert report is not None
        assert "test_003" in report
        assert "报告测试任务" in report

    def test_update_task_status(self):
        """测试更新任务状态"""
        from src.core.scheduling.result_handler import ResultHandler
        from src.core.scheduling.types import ScheduledTask, TaskStatus
        from src.core.thinking.types import CoordinationResult

        handler = ResultHandler()
        task = ScheduledTask(task_id="test_004", request="状态更新测试")

        coordination = CoordinationResult(
            coordination_id="coord_004",
            original_task="状态更新测试",
            success=True
        )

        handler.process(task, coordination)

        assert task.status == TaskStatus.COMPLETED

    def test_record_execution_time(self):
        """测试记录执行时间"""
        from src.core.scheduling.result_handler import ResultHandler
        from src.core.scheduling.types import ScheduledTask
        from datetime import datetime

        handler = ResultHandler()
        task = ScheduledTask(task_id="test_005", request="时间测试")
        task.started_at = datetime.now().isoformat()

        # 模拟执行完成
        from src.core.thinking.types import CoordinationResult
        coordination = CoordinationResult(
            coordination_id="coord_005",
            original_task="时间测试",
            success=True,
            total_duration=1.5
        )

        result = handler.process(task, coordination)

        assert "execution_time" in result
