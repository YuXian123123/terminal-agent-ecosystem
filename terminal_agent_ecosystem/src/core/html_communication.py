"""HTML通信系统

完全使用HTML作为智能体通信格式：
1. 人类可读的CSS渲染格式
2. 7天消息保留期
3. 支持浏览器直接查看
4. 结构化数据嵌入HTML
"""

import asyncio
import sys
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from pathlib import Path
import uuid
import shutil

# NOTE: Removed stdout wrapping - it causes issues with pytest and other tools
# that manage their own stdout/capturing. Let the calling environment handle encoding.


# CSS样式模板
MESSAGE_CSS = """
/* 智能体消息样式 */
.agent-message {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    max-width: 900px;
    margin: 20px auto;
    background: #ffffff;
    border-radius: 12px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.1);
    overflow: hidden;
}

.message-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.message-header h2 {
    margin: 0;
    font-size: 18px;
    font-weight: 600;
}

.message-meta {
    font-size: 12px;
    opacity: 0.9;
    text-align: right;
}

.message-body {
    padding: 20px;
}

.message-section {
    margin-bottom: 15px;
    padding-bottom: 15px;
    border-bottom: 1px solid #eee;
}

.message-section:last-child {
    border-bottom: none;
    margin-bottom: 0;
    padding-bottom: 0;
}

.section-title {
    font-weight: 600;
    color: #333;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 8px;
}

.section-title::before {
    content: '';
    width: 4px;
    height: 16px;
    background: #667eea;
    border-radius: 2px;
}

/* 消息类型样式 */
.type-task_request { --type-color: #3498db; }
.type-task_response { --type-color: #2ecc71; }
.type-help_request { --type-color: #f39c12; }
.type-failure_report { --type-color: #e74c3c; }
.type-experience_share { --type-color: #9b59b6; }
.type-status_update { --type-color: #1abc9c; }

.type-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 500;
    background: var(--type-color, #667eea);
    color: white;
}

/* 状态指示器 */
.status-indicator {
    display: inline-flex;
    align-items: center;
    gap: 6px;
}

.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    animation: pulse 2s infinite;
}

.status-success { background: #2ecc71; }
.status-failure { background: #e74c3c; }
.status-pending { background: #f39c12; }

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

/* 数据表格 */
.data-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
}

.data-table th, .data-table td {
    padding: 10px 12px;
    text-align: left;
    border-bottom: 1px solid #eee;
}

.data-table th {
    background: #f8f9fa;
    font-weight: 600;
    color: #555;
}

.data-table tr:hover {
    background: #f8f9fa;
}

/* 代码块 */
.code-block {
    background: #2d2d2d;
    color: #f8f8f2;
    padding: 15px;
    border-radius: 8px;
    overflow-x: auto;
    font-family: 'Consolas', 'Monaco', monospace;
    font-size: 13px;
    line-height: 1.5;
}

/* JSON数据展示 */
.json-data {
    background: #f8f9fa;
    padding: 15px;
    border-radius: 8px;
    font-family: 'Consolas', monospace;
    font-size: 13px;
    overflow-x: auto;
}

.json-key { color: #e74c3c; }
.json-string { color: #27ae60; }
.json-number { color: #3498db; }
.json-boolean { color: #9b59b6; }
.json-null { color: #95a5a6; }

/* 时间线 */
.timeline {
    position: relative;
    padding-left: 30px;
}

.timeline::before {
    content: '';
    position: absolute;
    left: 10px;
    top: 0;
    bottom: 0;
    width: 2px;
    background: #ddd;
}

.timeline-item {
    position: relative;
    padding: 10px 0;
}

.timeline-item::before {
    content: '';
    position: absolute;
    left: -24px;
    top: 14px;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: #667eea;
    border: 2px solid white;
}

/* 消息列表 */
.message-list {
    display: flex;
    flex-direction: column;
    gap: 15px;
}

.message-summary {
    padding: 15px;
    background: #f8f9fa;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.2s;
}

.message-summary:hover {
    background: #e9ecef;
    transform: translateX(5px);
}

/* 优先级标识 */
.priority-low { border-left: 4px solid #95a5a6; }
.priority-normal { border-left: 4px solid #3498db; }
.priority-high { border-left: 4px solid #f39c12; }
.priority-urgent { border-left: 4px solid #e74c3c; }

/* 过期标识 */
.expired {
    opacity: 0.6;
    background: #f5f5f5;
}

.expired-badge {
    background: #e74c3c;
    color: white;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 11px;
}

/* 响应式设计 */
@media (max-width: 768px) {
    .agent-message {
        margin: 10px;
        border-radius: 8px;
    }

    .message-header {
        flex-direction: column;
        gap: 10px;
        text-align: center;
    }

    .message-meta {
        text-align: center;
    }
}
"""


@dataclass
class HTMLMessage:
    """HTML消息"""
    message_id: str
    message_type: str
    sender: str
    receiver: str
    timestamp: str
    payload: Dict[str, Any]
    priority: str = "normal"
    correlation_id: Optional[str] = None
    ttl_days: int = 7
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_expired(self) -> bool:
        """检查是否过期"""
        created = datetime.fromisoformat(self.timestamp)
        expiry = created + timedelta(days=self.ttl_days)
        return datetime.now() > expiry

    def days_remaining(self) -> int:
        """计算剩余天数"""
        created = datetime.fromisoformat(self.timestamp)
        expiry = created + timedelta(days=self.ttl_days)
        remaining = (expiry - datetime.now()).days
        return max(0, remaining)

    def to_html(self) -> str:
        """转换为完整的HTML文档"""
        return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>消息 {self.message_id} | {self.message_type}</title>
    <style>
{MESSAGE_CSS}
    </style>
</head>
<body>
{self._render_message()}
</body>
</html>"""

    def _render_message(self) -> str:
        """渲染消息内容"""
        expired_class = " expired" if self.is_expired() else ""
        priority_class = f"priority-{self.priority}"

        return f"""
    <article class="agent-message type-{self.message_type} {priority_class}{expired_class}"
             data-message-id="{self.message_id}"
             data-message-type="{self.message_type}"
             data-sender="{self.sender}"
             data-receiver="{self.receiver}"
             data-timestamp="{self.timestamp}"
             data-priority="{self.priority}">
        <header class="message-header">
            <div>
                <h2>{self._get_type_display_name()}</h2>
                <span class="type-badge">{self.message_type}</span>
            </div>
            <div class="message-meta">
                <div>#{self.message_id}</div>
                <div>{self._format_timestamp()}</div>
                <div class="status-indicator">
                    <span class="status-dot status-{'success' if not self.is_expired() else 'failure'}"></span>
                    {f'{self.days_remaining()}天有效' if not self.is_expired() else '<span class="expired-badge">已过期</span>'}
                </div>
            </div>
        </header>

        <div class="message-body">
            {self._render_sender_receiver()}
            {self._render_payload()}
            {self._render_metadata()}
        </div>
    </article>"""

    def _get_type_display_name(self) -> str:
        """获取类型显示名称"""
        type_names = {
            "task_request": "任务请求",
            "task_response": "任务响应",
            "task_progress": "任务进度",
            "task_error": "任务错误",
            "help_request": "帮助请求",
            "help_response": "帮助响应",
            "failure_report": "失败报告",
            "experience_share": "经验分享",
            "strategy_update": "策略更新",
            "status_update": "状态更新",
            "heartbeat": "心跳",
            "register": "注册",
            "deregister": "注销"
        }
        return type_names.get(self.message_type, self.message_type)

    def _format_timestamp(self) -> str:
        """格式化时间戳"""
        dt = datetime.fromisoformat(self.timestamp)
        return dt.strftime("%Y-%m-%d %H:%M:%S")

    def _render_sender_receiver(self) -> str:
        """渲染发送者和接收者"""
        return f"""
            <div class="message-section">
                <div class="section-title">通信信息</div>
                <table class="data-table">
                    <tr>
                        <th>发送者</th>
                        <td><code>{self.sender}</code></td>
                    </tr>
                    <tr>
                        <th>接收者</th>
                        <td><code>{'所有智能体 (广播)' if self.receiver == '*' else self.receiver}</code></td>
                    </tr>
                    {f'<tr><th>关联消息</th><td><code>{self.correlation_id}</code></td></tr>' if self.correlation_id else ''}
                    <tr>
                        <th>优先级</th>
                        <td><span class="type-badge">{self.priority.upper()}</span></td>
                    </tr>
                </table>
            </div>"""

    def _render_payload(self) -> str:
        """渲染载荷"""
        return f"""
            <div class="message-section">
                <div class="section-title">消息内容</div>
                <div class="json-data">
{self._format_json_html(self.payload)}
                </div>
            </div>"""

    def _render_metadata(self) -> str:
        """渲染元数据"""
        if not self.metadata:
            return ""

        return f"""
            <div class="message-section">
                <div class="section-title">元数据</div>
                <div class="json-data">
{self._format_json_html(self.metadata)}
                </div>
            </div>"""

    def _format_json_html(self, data: Any, indent: int = 0) -> str:
        """格式化JSON为带语法的HTML"""
        spaces = "    " * indent

        if isinstance(data, dict):
            if not data:
                return "{}"
            lines = ["{"]
            for i, (key, value) in enumerate(data.items()):
                comma = "," if i < len(data) - 1 else ""
                formatted_value = self._format_json_html(value, indent + 1)
                lines.append(f'{spaces}    <span class="json-key">"{key}"</span>: {formatted_value}{comma}')
            lines.append(f'{spaces}}}')
            return "\n".join(lines)

        elif isinstance(data, list):
            if not data:
                return "[]"
            lines = ["["]
            for i, item in enumerate(data):
                comma = "," if i < len(data) - 1 else ""
                formatted_item = self._format_json_html(item, indent + 1)
                lines.append(f'{spaces}    {formatted_item}{comma}')
            lines.append(f'{spaces}]')
            return "\n".join(lines)

        elif isinstance(data, str):
            return f'<span class="json-string">"{data}"</span>'

        elif isinstance(data, bool):
            return f'<span class="json-boolean">{"true" if data else "false"}</span>'

        elif isinstance(data, (int, float)):
            return f'<span class="json-number">{data}</span>'

        elif data is None:
            return '<span class="json-null">null</span>'

        return str(data)


class HTMLMessageStore:
    """HTML消息存储 - 7天保留"""

    def __init__(self, store_path: str = "messages"):
        self.store_path = Path(store_path)
        self.store_path.mkdir(parents=True, exist_ok=True)
        self.retention_days = 7

    def save(self, message: HTMLMessage) -> Path:
        """保存消息为HTML文件"""
        # 按日期组织目录
        date_dir = self.store_path / datetime.now().strftime("%Y-%m-%d")
        date_dir.mkdir(exist_ok=True)

        # 文件名
        filename = f"{datetime.now().strftime('%H%M%S')}_{message.message_id}.html"
        filepath = date_dir / filename

        # 写入HTML
        filepath.write_text(message.to_html(), encoding='utf-8')

        return filepath

    def load(self, message_id: str) -> Optional[HTMLMessage]:
        """加载消息"""
        for filepath in self.store_path.rglob("*.html"):
            if message_id in filepath.name:
                return self._parse_html_file(filepath)
        return None

    def _parse_html_file(self, filepath: Path) -> Optional[HTMLMessage]:
        """解析HTML文件"""
        try:
            content = filepath.read_text(encoding='utf-8')
            # 从HTML中提取数据属性
            import re

            message_id = re.search(r'data-message-id="([^"]+)"', content)
            message_type = re.search(r'data-message-type="([^"]+)"', content)
            sender = re.search(r'data-sender="([^"]+)"', content)
            receiver = re.search(r'data-receiver="([^"]+)"', content)
            timestamp = re.search(r'data-timestamp="([^"]+)"', content)
            priority = re.search(r'data-priority="([^"]+)"', content)

            # 解析JSON载荷
            payload_match = re.search(r'<div class="json-data">\s*(.*?)\s*</div>', content, re.DOTALL)
            payload = {}
            if payload_match:
                # 提取JSON内容并解析
                json_text = payload_match.group(1)
                # 移除HTML标签获取纯JSON
                clean_json = re.sub(r'<[^>]+>', '', json_text)
                try:
                    payload = json.loads(clean_json)
                except:
                    pass

            return HTMLMessage(
                message_id=message_id.group(1) if message_id else "unknown",
                message_type=message_type.group(1) if message_type else "loaded",
                sender=sender.group(1) if sender else "unknown",
                receiver=receiver.group(1) if receiver else "unknown",
                timestamp=timestamp.group(1) if timestamp else datetime.now().isoformat(),
                payload=payload,
                priority=priority.group(1) if priority else "normal"
            )
        except Exception as e:
            print(f"解析HTML文件失败: {e}")
            return None

    def list_messages(self, include_expired: bool = False) -> List[HTMLMessage]:
        """列出所有消息"""
        messages = []

        for filepath in sorted(self.store_path.rglob("*.html"), reverse=True):
            msg = self._parse_html_file(filepath)
            if msg:
                if include_expired or not msg.is_expired():
                    messages.append(msg)

        return messages

    def cleanup_expired(self) -> int:
        """清理过期消息"""
        cleaned = 0
        cutoff_date = datetime.now() - timedelta(days=self.retention_days)

        for date_dir in self.store_path.iterdir():
            if date_dir.is_dir():
                try:
                    dir_date = datetime.strptime(date_dir.name, "%Y-%m-%d")
                    if dir_date < cutoff_date:
                        shutil.rmtree(date_dir)
                        cleaned += 1
                        print(f"清理过期目录: {date_dir.name}")
                except ValueError:
                    continue

        return cleaned

    def get_stats(self) -> Dict[str, Any]:
        """获取存储统计"""
        total_messages = 0
        total_size = 0
        date_counts = {}

        for filepath in self.store_path.rglob("*.html"):
            total_messages += 1
            total_size += filepath.stat().st_size

            # 按日期统计
            date_dir = filepath.parent.name
            date_counts[date_dir] = date_counts.get(date_dir, 0) + 1

        return {
            "total_messages": total_messages,
            "total_size_mb": total_size / (1024 * 1024),
            "date_counts": date_counts,
            "retention_days": self.retention_days
        }


class HTMLCommunicator:
    """HTML通信器"""

    def __init__(
        self,
        agent_id: str,
        store_path: str = "messages",
        retention_days: int = 7
    ):
        self.agent_id = agent_id
        self.store = HTMLMessageStore(store_path)
        self.store.retention_days = retention_days
        self.handlers: Dict[str, callable] = {}

        # 创建收件箱和发件箱
        self.inbox_path = Path(store_path) / "inbox" / agent_id
        self.outbox_path = Path(store_path) / "outbox" / agent_id
        self.inbox_path.mkdir(parents=True, exist_ok=True)
        self.outbox_path.mkdir(parents=True, exist_ok=True)

    async def send(
        self,
        receiver: str,
        message_type: str,
        payload: Dict[str, Any],
        priority: str = "normal",
        correlation_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> HTMLMessage:
        """发送HTML消息"""
        message = HTMLMessage(
            message_id=str(uuid.uuid4())[:8],
            message_type=message_type,
            sender=self.agent_id,
            receiver=receiver,
            timestamp=datetime.now().isoformat(),
            payload=payload,
            priority=priority,
            correlation_id=correlation_id,
            metadata=metadata or {}
        )

        # 保存到发件箱
        filepath = self.store.save(message)

        # 如果是定向消息，复制到收件人的收件箱
        if receiver != "*":
            receiver_inbox = Path(self.store.store_path) / "inbox" / receiver
            receiver_inbox.mkdir(parents=True, exist_ok=True)
            shutil.copy(filepath, receiver_inbox / filepath.name)

        # 日志消息ID用于追踪（不使用print避免stdout问题）
        # print(f"[{self.agent_id}] 发送消息: {message.message_id} -> {receiver}")
        return message

    async def broadcast(
        self,
        message_type: str,
        payload: Dict[str, Any],
        priority: str = "normal"
    ) -> HTMLMessage:
        """广播HTML消息"""
        return await self.send(
            receiver="*",
            message_type=message_type,
            payload=payload,
            priority=priority
        )

    async def receive(self) -> List[HTMLMessage]:
        """接收消息"""
        messages = []

        for filepath in self.inbox_path.glob("*.html"):
            msg = self.store._parse_html_file(filepath)
            if msg and not msg.is_expired():
                messages.append(msg)

        return messages

    def register_handler(self, message_type: str, handler: callable):
        """注册消息处理器"""
        self.handlers[message_type] = handler

    async def process_messages(self):
        """处理收到的消息"""
        messages = await self.receive()

        for msg in messages:
            handler = self.handlers.get(msg.message_type)
            if handler:
                try:
                    await handler(msg)
                except Exception as e:
                    print(f"处理消息失败: {e}")

        return len(messages)


def generate_index_html(store_path: str = "messages") -> str:
    """生成消息索引页面"""
    store = HTMLMessageStore(store_path)
    stats = store.get_stats()
    messages = store.list_messages()

    message_list_html = ""
    for msg in messages[:50]:  # 显示最近50条
        expired_class = " expired" if msg.is_expired() else ""
        message_list_html += f"""
        <div class="message-summary priority-{msg.priority}{expired_class}">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <span class="type-badge type-{msg.message_type}">{msg.message_type}</span>
                    <strong>{msg._get_type_display_name()}</strong>
                    <span style="color: #666; margin-left: 10px;">
                        {msg.sender} → {'广播' if msg.receiver == '*' else msg.receiver}
                    </span>
                </div>
                <div style="text-align: right;">
                    <div style="font-size: 12px; color: #666;">{msg._format_timestamp()}</div>
                    <div style="font-size: 11px;">
                        {f'{msg.days_remaining()}天有效' if not msg.is_expired() else '<span class="expired-badge">已过期</span>'}
                    </div>
                </div>
            </div>
            <div style="margin-top: 8px; font-size: 13px; color: #444;">
                <code>{msg.message_id}</code>
            </div>
        </div>"""

    # 使用普通字符串拼接，避免f-string解析CSS中的花括号
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>智能体消息中心</title>
    <style>
""" + MESSAGE_CSS + """

/* 索引页特有样式 */
.dashboard {
    max-width: 1000px;
    margin: 0 auto;
    padding: 20px;
}

.header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 30px;
    border-radius: 12px;
    margin-bottom: 20px;
}

.stats-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 15px;
    margin-bottom: 20px;
}

.stat-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    text-align: center;
}

.stat-value {
    font-size: 32px;
    font-weight: bold;
    color: #667eea;
}

.stat-label {
    color: #666;
    font-size: 14px;
    margin-top: 5px;
}

.message-list {
    background: white;
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
}

.list-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 15px;
    padding-bottom: 15px;
    border-bottom: 2px solid #eee;
}

.filters {
    display: flex;
    gap: 10px;
}

.filter-btn {
    padding: 8px 16px;
    border: 1px solid #ddd;
    border-radius: 20px;
    background: white;
    cursor: pointer;
    transition: all 0.2s;
}

.filter-btn:hover, .filter-btn.active {
    background: #667eea;
    color: white;
    border-color: #667eea;
}

.message-summary {
    background: #f8f9fa;
    padding: 15px;
    border-radius: 8px;
    margin-bottom: 10px;
    border-left: 4px solid #667eea;
}

.message-summary.expired {
    opacity: 0.5;
    border-left-color: #ccc;
}

.message-summary.priority-high {
    border-left-color: #e74c3c;
}

.message-summary.priority-urgent {
    border-left-color: #c0392b;
    background: #fff5f5;
}

.expired-badge {
    background: #e74c3c;
    color: white;
    padding: 2px 8px;
    border-radius: 10px;
    font-size: 11px;
}
    </style>
</head>
<body>
    <div class="dashboard">
        <div class="header">
            <h1>🤖 智能体消息中心</h1>
            <p>消息保留期: """ + f"{stats['retention_days']}" + """ 天 | 总消息数: """ + f"{stats['total_messages']}" + """ | 存储大小: """ + f"{stats['total_size_mb']:.2f}" + """ MB</p>
        </div>

        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">""" + f"{stats['total_messages']}" + """</div>
                <div class="stat-label">总消息数</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">""" + f"{len([m for m in messages if not m.is_expired()])}" + """</div>
                <div class="stat-label">有效消息</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">""" + f"{len([m for m in messages if m.is_expired()])}" + """</div>
                <div class="stat-label">已过期</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">""" + f"{stats['total_size_mb']:.2f}" + """</div>
                <div class="stat-label">存储大小 (MB)</div>
            </div>
        </div>

        <div class="message-list">
            <div class="list-header">
                <h3>最近消息</h3>
                <div class="filters">
                    <button class="filter-btn active" onclick="filterMessages('all')">全部</button>
                    <button class="filter-btn" onclick="filterMessages('task')">任务</button>
                    <button class="filter-btn" onclick="filterMessages('help')">帮助</button>
                    <button class="filter-btn" onclick="filterMessages('failure')">失败</button>
                </div>
            </div>

            <div class="message-list" id="message-list">
                """ + message_list_html + """
            </div>
        </div>

        <footer style="text-align: center; padding: 20px; color: #666;">
            <p>生成时间: """ + f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}" + """</p>
            <p>每条消息保留 """ + f"{stats['retention_days']}" + """ 天后自动清理</p>
        </footer>
    </div>

    <script>
    function filterMessages(type) {
        const buttons = document.querySelectorAll('.filter-btn');
        buttons.forEach(btn => btn.classList.remove('active'));
        event.target.classList.add('active');

        const messages = document.querySelectorAll('.message-summary');
        messages.forEach(msg => {
            if (type === 'all') {
                msg.style.display = 'block';
            } else {
                const msgType = msg.querySelector('.type-badge').textContent;
                msg.style.display = msgType.includes(type) ? 'block' : 'none';
            }
        });
    }
    </script>
</body>
</html>"""


async def demo_html_communication():
    """演示HTML通信"""
    print("\n" + "=" * 70)
    print("HTML通信系统演示")
    print("=" * 70)

    # 创建通信器
    cleaner = HTMLCommunicator("cleaner_001", "messages_demo", retention_days=7)
    analyzer = HTMLCommunicator("analyzer_001", "messages_demo", retention_days=7)

    # 发送各种消息
    print("\n[1] 发送任务请求")
    await cleaner.send(
        receiver="analyzer_001",
        message_type="task_request",
        payload={
            "task_type": "analyze_data",
            "data_info": {
                "file": "sales.csv",
                "rows": 10000,
                "columns": 15
            },
            "requirements": {
                "analysis_type": "correlation",
                "output_format": "html"
            }
        },
        priority="high"
    )

    print("\n[2] 发送任务响应")
    await analyzer.send(
        receiver="cleaner_001",
        message_type="task_response",
        payload={
            "status": "completed",
            "results": {
                "correlations_found": 12,
                "strong_correlations": [
                    {"columns": ["price", "sales"], "coefficient": 0.89},
                    {"columns": ["age", "income"], "coefficient": 0.76}
                ]
            },
            "quality_score": 95.5
        },
        correlation_id="task_001"
    )

    print("\n[3] 广播失败报告")
    await cleaner.broadcast(
        message_type="failure_report",
        payload={
            "error_type": "encoding_error",
            "error_message": "无法识别文件编码",
            "context": {
                "file": "data.txt",
                "attempted_encodings": ["utf-8", "gbk"],
                "file_size_mb": 50
            }
        },
        priority="urgent"
    )

    print("\n[4] 分享经验")
    await analyzer.broadcast(
        message_type="experience_share",
        payload={
            "experience_type": "encoding_detection",
            "solution": "使用chardet库自动检测编码",
            "success_rate": 0.95,
            "recommended_approach": "try chardet first, then fallback"
        }
    )

    print("\n[5] 更新策略")
    await cleaner.broadcast(
        message_type="strategy_update",
        payload={
            "strategy_name": "smart_encoding",
            "version": 2,
            "changes": [
                "添加chardet自动检测",
                "添加多编码尝试回退",
                "优化大文件处理"
            ]
        }
    )

    # 生成索引页
    print("\n[6] 生成消息索引页")
    index_html = generate_index_html("messages_demo")
    index_path = Path("messages_demo/index.html")
    index_path.write_text(index_html, encoding='utf-8')
    print(f"索引页已保存: {index_path}")

    # 显示统计
    store = HTMLMessageStore("messages_demo")
    stats = store.get_stats()

    print(f"\n消息存储统计:")
    print(f"  总消息数: {stats['total_messages']}")
    print(f"  存储大小: {stats['total_size_mb']:.2f} MB")
    print(f"  保留天数: {stats['retention_days']}天")

    # 清理过期
    print(f"\n清理过期消息...")
    cleaned = store.cleanup_expired()
    print(f"  清理目录数: {cleaned}")

    print(f"\n✅ HTML消息文件保存在: messages_demo/")
    print(f"✅ 用浏览器打开 messages_demo/index.html 查看所有消息")


async def demo_html_file_preview():
    """演示HTML文件预览"""
    print("\n\n" + "=" * 70)
    print("HTML消息文件示例")
    print("=" * 70)

    # 创建一个示例消息
    msg = HTMLMessage(
        message_id="demo_001",
        message_type="task_request",
        sender="cleaner_001",
        receiver="analyzer_001",
        timestamp=datetime.now().isoformat(),
        payload={
            "task_type": "clean_data",
            "data_info": {
                "file": "sales_2024.csv",
                "rows": 50000,
                "columns": 20,
                "missing_values": 1250
            },
            "requirements": {
                "quality_target": 95,
                "handle_missing": True,
                "detect_outliers": True
            }
        },
        priority="high",
        metadata={
            "session_id": "sess_abc123",
            "user_id": "user_001",
            "environment": "production"
        }
    )

    print("\n生成的HTML文件内容预览:")
    print("-" * 50)
    print(msg.to_html()[:2000] + "\n... (内容已截断)")

    print("\n\nHTML文件特性:")
    print("  ✅ 完全人类可读")
    print("  ✅ 浏览器直接渲染")
    print("  ✅ CSS样式美化")
    print("  ✅ JSON语法高亮")
    print("  ✅ 状态指示器")
    print("  ✅ 优先级标识")
    print("  ✅ 过期状态显示")
    print("  ✅ 响应式设计")


async def main():
    """主函数"""
    await demo_html_communication()
    await demo_html_file_preview()

    print("\n\n" + "=" * 70)
    print("总结")
    print("=" * 70)
    print("""
HTML通信系统特点:

1. 格式: 完全使用HTML
   - 人类可读，浏览器直接查看
   - CSS美化渲染
   - JSON语法高亮

2. 保留期: 7天
   - 自动清理过期消息
   - 按日期组织存储
   - 每个文件独立可访问

3. 存储结构:
   messages/
   ├── inbox/           # 收件箱
   │   ├── agent_001/   # 每个智能体的收件箱
   │   └── agent_002/
   ├── outbox/          # 发件箱
   ├── 2024-01-01/      # 按日期存储
   │   ├── 120000_msg1.html
   │   └── 130000_msg2.html
   └── index.html       # 消息索引页

4. 消息特性:
   - 唯一消息ID
   - 发送者/接收者
   - 时间戳
   - 优先级
   - 关联消息ID
   - TTL过期机制

5. 使用方式:
   - 发送: communicator.send()
   - 接收: communicator.receive()
   - 广播: communicator.broadcast()
   - 查看索引页: 浏览器打开 index.html
""")


if __name__ == "__main__":
    asyncio.run(main())
