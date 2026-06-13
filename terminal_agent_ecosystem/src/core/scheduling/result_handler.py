"""结果处理器模块

整合执行结果并生成报告。
"""

from datetime import datetime
from typing import Dict, Any, Optional

from .types import ScheduledTask, TaskStatus


class ResultHandler:
    """结果处理器

    负责：
    1. 整合协调执行结果
    2. 更新任务状态
    3. 生成执行报告
    """

    def __init__(self, store_path: str = "results"):
        """
        初始化结果处理器

        Args:
            store_path: 结果存储路径
        """
        self.store_path = store_path

    def process(
        self,
        task: ScheduledTask,
        coordination_result
    ) -> Dict[str, Any]:
        """
        处理协调结果

        Args:
            task: 调度任务
            coordination_result: 协调执行结果

        Returns:
            处理后的结果字典
        """
        # 更新任务状态
        if coordination_result.success:
            task.status = TaskStatus.COMPLETED
        else:
            task.status = TaskStatus.FAILED
            task.error = coordination_result.error

        task.completed_at = datetime.now().isoformat()

        # 构建最终结果
        result = {
            "success": coordination_result.success,
            "task_id": task.task_id,
            "coordination_id": coordination_result.coordination_id,
            "execution_time": coordination_result.total_duration,
        }

        if coordination_result.final_result:
            result["data"] = coordination_result.final_result

        if coordination_result.agents_used:
            result["agents_used"] = coordination_result.agents_used

        if not coordination_result.success:
            result["error"] = coordination_result.error

        task.final_result = result

        return result

    def generate_report(self, task: ScheduledTask) -> str:
        """
        生成执行报告

        Args:
            task: 已完成的调度任务

        Returns:
            HTML 格式的报告
        """
        lines = [
            "<!DOCTYPE html>",
            "<html>",
            "<head>",
            "  <meta charset='utf-8'>",
            "  <title>Task Report</title>",
            "  <style>",
            "    body { font-family: Arial, sans-serif; margin: 20px; }",
            "    .header { background: #f0f0f0; padding: 10px; margin-bottom: 20px; }",
            "    .success { color: green; }",
            "    .failed { color: red; }",
            "    .section { margin: 15px 0; }",
            "  </style>",
            "</head>",
            "<body>",
            f"  <div class='header'>",
            f"    <h1>Task Report: {task.task_id}</h1>",
            f"    <p>Request: {task.request}</p>",
            f"    <p>Status: <span class='{task.status.value}'>{task.status.value}</span></p>",
            f"  </div>",
        ]

        # 时间信息
        lines.append("  <div class='section'>")
        lines.append("    <h2>Timeline</h2>")
        lines.append(f"    <p>Created: {task.created_at}</p>")
        if task.started_at:
            lines.append(f"    <p>Started: {task.started_at}</p>")
        if task.completed_at:
            lines.append(f"    <p>Completed: {task.completed_at}</p>")
        lines.append("  </div>")

        # 执行结果
        if task.final_result:
            lines.append("  <div class='section'>")
            lines.append("    <h2>Result</h2>")
            result = task.final_result

            if result.get("success"):
                lines.append("    <p class='success'>SUCCESS</p>")
            else:
                lines.append("    <p class='failed'>FAILED</p>")

            if result.get("agents_used"):
                lines.append(f"    <p>Agents used: {', '.join(result['agents_used'])}</p>")

            if result.get("execution_time"):
                lines.append(f"    <p>Execution time: {result['execution_time']:.2f}s</p>")

            if result.get("error"):
                lines.append(f"    <p class='failed'>Error: {result['error']}</p>")

            lines.append("  </div>")

        # 错误信息
        if task.error:
            lines.append("  <div class='section'>")
            lines.append("    <h2>Error Details</h2>")
            lines.append(f"    <pre>{task.error}</pre>")
            lines.append("  </div>")

        # 警告
        if task.warnings:
            lines.append("  <div class='section'>")
            lines.append("    <h2>Warnings</h2>")
            lines.append("    <ul>")
            for warning in task.warnings:
                lines.append(f"      <li>{warning}</li>")
            lines.append("    </ul>")
            lines.append("  </div>")

        lines.append("</body>")
        lines.append("</html>")

        return "\n".join(lines)

    def generate_summary(self, tasks: list) -> str:
        """
        生成多任务摘要报告

        Args:
            tasks: 任务列表

        Returns:
            HTML 格式的摘要报告
        """
        total = len(tasks)
        completed = sum(1 for t in tasks if t.status == TaskStatus.COMPLETED)
        failed = sum(1 for t in tasks if t.status == TaskStatus.FAILED)

        lines = [
            "<!DOCTYPE html>",
            "<html>",
            "<head>",
            "  <meta charset='utf-8'>",
            "  <title>Task Summary</title>",
            "  <style>",
            "    body { font-family: Arial, sans-serif; margin: 20px; }",
            "    table { border-collapse: collapse; width: 100%; }",
            "    th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }",
            "    th { background-color: #f2f2f2; }",
            "  </style>",
            "</head>",
            "<body>",
            "  <h1>Task Execution Summary</h1>",
            f"  <p>Total tasks: {total}</p>",
            f"  <p>Completed: {completed}</p>",
            f"  <p>Failed: {failed}</p>",
            "  <table>",
            "    <tr><th>Task ID</th><th>Request</th><th>Status</th><th>Time</th></tr>",
        ]

        for task in tasks:
            lines.append(
                f"    <tr>"
                f"<td>{task.task_id}</td>"
                f"<td>{task.request[:50]}...</td>"
                f"<td>{task.status.value}</td>"
                f"<td>{task.completed_at or 'N/A'}</td>"
                f"</tr>"
            )

        lines.append("  </table>")
        lines.append("</body>")
        lines.append("</html>")

        return "\n".join(lines)
