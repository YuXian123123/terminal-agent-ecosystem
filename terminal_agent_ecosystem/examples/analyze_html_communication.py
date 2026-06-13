"""HTML通信方案分析

对比HTML与JSON作为智能体通信格式的优劣。
"""

import asyncio
import sys
from dataclasses import dataclass
from typing import Dict, Any, Optional
from datetime import datetime
import re

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


@dataclass
class ComparisonItem:
    """对比项"""
    feature: str
    json_score: int  # 1-5分
    html_score: int
    json_note: str
    html_note: str


def compare_formats():
    """对比JSON和HTML格式"""
    items = [
        ComparisonItem(
            feature="解析效率",
            json_score=5,
            html_score=2,
            json_note="原生支持，O(n)复杂度",
            html_note="需要HTML解析器，较慢"
        ),
        ComparisonItem(
            feature="数据密度",
            json_score=5,
            html_score=2,
            json_note="紧凑，无冗余标签",
            html_note="大量标签开销"
        ),
        ComparisonItem(
            feature="类型安全",
            json_score=4,
            html_score=2,
            json_note="支持基本类型",
            html_note="全是字符串"
        ),
        ComparisonItem(
            feature="人类可读",
            json_score=3,
            html_score=5,
            json_note="需要格式化",
            html_note="天然可读，浏览器渲染"
        ),
        ComparisonItem(
            feature="嵌套支持",
            json_score=5,
            html_score=3,
            json_note="原生支持无限嵌套",
            html_note="需要特殊编码"
        ),
        ComparisonItem(
            feature="二进制数据",
            json_score=3,
            html_score=2,
            json_note="需要Base64编码",
            html_note="需要额外处理"
        ),
        ComparisonItem(
            feature="流式处理",
            json_score=4,
            html_score=2,
            json_note="支持流式解析",
            html_note="需要完整DOM"
        ),
        ComparisonItem(
            feature="跨语言",
            json_score=5,
            html_score=5,
            json_note="所有语言支持",
            html_note="所有语言支持"
        ),
        ComparisonItem(
            feature="安全性",
            json_score=5,
            html_score=3,
            json_note="无执行风险",
            html_note="XSS风险"
        ),
        ComparisonItem(
            feature="调试友好",
            json_score=4,
            html_score=5,
            json_note="工具支持好",
            html_note="浏览器直接查看"
        ),
    ]

    print("\n" + "=" * 80)
    print("JSON vs HTML 通信格式对比")
    print("=" * 80)

    print(f"\n{'特性':<15} {'JSON':>8} {'HTML':>8} {'JSON说明':<20} {'HTML说明'}")
    print("-" * 80)

    json_total = 0
    html_total = 0

    for item in items:
        print(f"{item.feature:<15} {item.json_score:>8} {item.html_score:>8} {item.json_note:<20} {item.html_note}")
        json_total += item.json_score
        html_total += item.html_score

    print("-" * 80)
    print(f"{'总分':<15} {json_total:>8} {html_total:>8}")

    print(f"\n结论:")
    print(f"  JSON更适合程序间通信 (得分: {json_total}/50)")
    print(f"  HTML更适合人类查看 (得分: {html_total}/50)")


def show_html_use_cases():
    """展示HTML通信的适用场景"""
    print("\n\n" + "=" * 80)
    print("HTML通信的适用场景")
    print("=" * 80)

    scenarios = [
        {
            "场景": "智能体状态报告",
            "适合HTML": True,
            "原因": "可直接在浏览器中展示，支持图表和样式",
            "示例": """
<div class="agent-report">
  <h1>智能体状态报告</h1>
  <div class="agent" data-id="cleaner_001">
    <span class="status running">运行中</span>
    <span class="success-rate">95%</span>
    <table class="stats">
      <tr><td>处理任务数</td><td>1234</td></tr>
      <tr><td>成功率</td><td>95%</td></tr>
    </table>
  </div>
</div>
"""
        },
        {
            "场景": "错误报告",
            "适合HTML": True,
            "原因": "可以包含堆栈跟踪、代码高亮、链接",
            "示例": """
<div class="error-report">
  <h2 class="error-type">EncodingError</h2>
  <pre class="stack-trace">
File: data_cleaner.py, Line: 42
  at detect_encoding()
  at process_file()
  </pre>
  <div class="suggestion">
    <a href="/help/encoding">查看解决方案</a>
  </div>
</div>
"""
        },
        {
            "场景": "实时任务请求",
            "适合HTML": False,
            "原因": "性能要求高，JSON更高效",
            "建议": "使用JSON，响应后再渲染为HTML"
        },
        {
            "场景": "大量数据传输",
            "适合HTML": False,
            "原因": "HTML标签会显著增加数据量",
            "建议": "JSON体积更小"
        },
        {
            "场景": "邮件通知",
            "适合HTML": True,
            "原因": "邮件客户端原生支持HTML",
            "示例": """
<!DOCTYPE html>
<html>
<body>
  <h1>任务完成通知</h1>
  <p>智能体 <b>cleaner_001</b> 已完成任务</p>
  <ul>
    <li>处理行数: 10,000</li>
    <li>质量分数: 95</li>
  </ul>
</body>
</html>
"""
        },
        {
            "场景": "Web界面展示",
            "适合HTML": True,
            "原因": "直接渲染，无需转换",
            "示例": "状态面板、任务列表、报告页面"
        },
    ]

    for scenario in scenarios:
        print(f"\n{scenario['场景']}:")
        if scenario['适合HTML']:
            print(f"  ✅ 适合使用HTML")
            print(f"  原因: {scenario['原因']}")
            if '示例' in scenario:
                print(f"  示例: {scenario['示例'][:100]}...")
        else:
            print(f"  ❌ 不适合使用HTML")
            print(f"  原因: {scenario['原因']}")
            if '建议' in scenario:
                print(f"  建议: {scenario['建议']}")


def show_hybrid_approach():
    """展示混合方案"""
    print("\n\n" + "=" * 80)
    print("推荐方案：JSON + HTML 混合使用")
    print("=" * 80)

    print("""
┌─────────────────────────────────────────────────────────────────────┐
│                        智能体通信架构                                │
└─────────────────────────────────────────────────────────────────────┘

                    ┌──────────────┐
                    │   Agent A    │
                    └──────┬───────┘
                           │
         ┌─────────────────┼─────────────────┐
         │                 │                 │
         ▼                 ▼                 ▼
   ┌───────────┐    ┌───────────┐    ┌───────────┐
   │ JSON消息  │    │ HTML报告  │    │ 混合格式  │
   │ (机器通信) │    │ (人类查看) │    │ (灵活场景) │
   └───────────┘    └───────────┘    └───────────┘
         │                 │                 │
         │                 │                 │
         ▼                 ▼                 ▼
   ┌───────────┐    ┌───────────┐    ┌───────────┐
   │ Agent B   │    │ Web界面   │    │ 邮件/文档  │
   │ (程序处理) │    │ (用户查看) │    │ (归档)    │
   └───────────┘    └───────────┘    └───────────┘
""")

    print("\n使用场景划分:")

    print("""
┌─────────────────────────┬─────────────────────────────────────────┐
│       使用JSON          │              使用HTML                   │
├─────────────────────────┼─────────────────────────────────────────┤
│ • 任务请求/响应         │ • 状态报告展示                          │
│ • 实时通信              │ • 错误报告（含代码高亮）                │
│ • 大量数据传输          │ • 邮件通知                              │
│ • API调用               │ • Web界面渲染                           │
│ • 数据库存储            │ • 文档生成                              │
│ • 配置文件              │ • 用户仪表板                            │
│ • 学习数据              │ • 可视化报告                            │
└─────────────────────────┴─────────────────────────────────────────┘
""")


class HybridMessage:
    """混合消息格式"""

    def __init__(
        self,
        message_id: str,
        sender: str,
        receiver: str,
        payload: Dict[str, Any],
        render_as: str = "json"  # json, html, both
    ):
        self.message_id = message_id
        self.sender = sender
        self.receiver = receiver
        self.timestamp = datetime.now().isoformat()
        self.payload = payload
        self.render_as = render_as

    def to_json(self) -> str:
        """导出为JSON"""
        import json
        return json.dumps({
            "message_id": self.message_id,
            "sender": self.sender,
            "receiver": self.receiver,
            "timestamp": self.timestamp,
            "payload": self.payload
        }, ensure_ascii=False, indent=2)

    def to_html(self) -> str:
        """导出为HTML"""
        return f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>消息 {self.message_id}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 20px; }}
    .message {{ border: 1px solid #ccc; padding: 15px; border-radius: 5px; }}
    .header {{ background: #f5f5f5; padding: 10px; margin-bottom: 10px; }}
    .payload {{ background: #fff; padding: 10px; }}
    .key {{ color: #0066cc; font-weight: bold; }}
    .value {{ color: #333; }}
  </style>
</head>
<body>
  <div class="message">
    <div class="header">
      <p><span class="key">消息ID:</span> <span class="value">{self.message_id}</span></p>
      <p><span class="key">发送者:</span> <span class="value">{self.sender}</span></p>
      <p><span class="key">接收者:</span> <span class="value">{self.receiver}</span></p>
      <p><span class="key">时间:</span> <span class="value">{self.timestamp}</span></p>
    </div>
    <div class="payload">
      <p class="key">载荷:</p>
      <pre>{self._format_payload_html()}</pre>
    </div>
  </div>
</body>
</html>
"""

    def _format_payload_html(self) -> str:
        """格式化载荷为HTML"""
        import json
        return json.dumps(self.payload, ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> 'HybridMessage':
        """从JSON创建"""
        import json
        data = json.loads(json_str)
        return cls(
            message_id=data["message_id"],
            sender=data["sender"],
            receiver=data["receiver"],
            payload=data["payload"]
        )

    @classmethod
    def from_html(cls, html_str: str) -> 'HybridMessage':
        """从HTML解析（简化版）"""
        # 提取关键字段
        message_id = re.search(r'消息ID:</span>\s*<span[^>]*>([^<]+)', html_str)
        sender = re.search(r'发送者:</span>\s*<span[^>]*>([^<]+)', html_str)
        receiver = re.search(r'接收者:</span>\s*<span[^>]*>([^<]+)', html_str)

        return cls(
            message_id=message_id.group(1).strip() if message_id else "unknown",
            sender=sender.group(1).strip() if sender else "unknown",
            receiver=receiver.group(1).strip() if receiver else "unknown",
            payload={}
        )


async def demo_hybrid_message():
    """演示混合消息"""
    print("\n\n" + "=" * 80)
    print("混合消息格式演示")
    print("=" * 80)

    # 创建消息
    msg = HybridMessage(
        message_id="msg_001",
        sender="cleaner_001",
        receiver="analyzer_001",
        payload={
            "task_type": "clean_data",
            "rows_processed": 10000,
            "quality_score": 95.5,
            "issues_fixed": ["missing_values", "outliers"]
        }
    )

    print("\n[JSON格式] - 用于程序间通信:")
    print(msg.to_json())

    print("\n[HTML格式] - 用于浏览器展示/邮件:")
    print(msg.to_html()[:500] + "...")


async def demo_html_scenarios():
    """演示HTML适合的场景"""
    print("\n\n" + "=" * 80)
    print("HTML通信场景演示")
    print("=" * 80)

    # 场景1: 状态报告
    print("\n[场景1] 状态报告 - 适合HTML")

    status_html = """
<div class="agent-dashboard">
  <style>
    .agent-card { border: 1px solid #ddd; padding: 15px; margin: 10px; }
    .status-running { color: green; }
    .status-idle { color: gray; }
    .status-error { color: red; }
    .progress-bar { background: #e0e0e0; height: 20px; }
    .progress { background: #4CAF50; height: 100%; }
  </style>

  <div class="agent-card">
    <h3>数据清洗智能体 <span class="status-running">●运行中</span></h3>
    <div class="progress-bar">
      <div class="progress" style="width: 75%"></div>
    </div>
    <p>当前任务: 处理文件 data.csv (75%)</p>
    <p>已处理: 7,500 / 10,000 行</p>
    <p>预计剩余时间: 2分钟</p>
  </div>

  <div class="agent-card">
    <h3>数据分析智能体 <span class="status-idle">●空闲</span></h3>
    <p>等待任务...</p>
  </div>
</div>
"""
    print("HTML状态报告可以直接在浏览器渲染:")
    print(status_html[:300] + "...")

    # 场景2: 错误报告
    print("\n[场景2] 错误报告 - 适合HTML")

    error_html = """
<div class="error-report">
  <style>
    .error { background: #ffebee; border-left: 4px solid #f44336; padding: 15px; }
    .code { background: #f5f5f5; padding: 10px; font-family: monospace; }
    .suggestion { background: #e8f5e9; padding: 10px; margin-top: 10px; }
  </style>

  <div class="error">
    <h3>❌ 编码错误</h3>
    <p><b>文件:</b> data/chinese_text.txt</p>
    <p><b>错误:</b> 无法识别文件编码</p>
  </div>

  <div class="code">
    <pre>
Traceback (most recent call last):
  File "reader.py", line 42, in detect_encoding
    raise EncodingError("Unknown encoding")
    </pre>
  </div>

  <div class="suggestion">
    <h4>💡 建议解决方案</h4>
    <ol>
      <li>使用 chardet 库自动检测编码</li>
      <li>尝试常见编码: UTF-8, GBK, GB2312</li>
      <li><a href="/help/encoding">查看详细文档</a></li>
    </ol>
  </div>
</div>
"""
    print("HTML错误报告可以包含样式、链接和格式化:")
    print(error_html[:300] + "...")

    # 场景3: 邮件通知
    print("\n[场景3] 邮件通知 - 适合HTML")

    email_html = """
<!DOCTYPE html>
<html>
<body style="font-family: Arial, sans-serif;">
  <div style="max-width: 600px; margin: 0 auto;">
    <h1 style="color: #4CAF50;">✅ 任务完成通知</h1>

    <div style="background: #f5f5f5; padding: 20px; border-radius: 5px;">
      <h2>数据清洗任务</h2>
      <table style="width: 100%;">
        <tr>
          <td><b>处理文件:</b></td>
          <td>sales_data.csv</td>
        </tr>
        <tr>
          <td><b>处理行数:</b></td>
          <td>50,000 行</td>
        </tr>
        <tr>
          <td><b>质量分数:</b></td>
          <td style="color: #4CAF50; font-weight: bold;">95 分</td>
        </tr>
        <tr>
          <td><b>修复问题:</b></td>
          <td>125 个缺失值, 23 个异常值</td>
        </tr>
      </table>
    </div>

    <p style="text-align: center; margin-top: 20px;">
      <a href="http://localhost:8080/report/123"
         style="background: #4CAF50; color: white; padding: 10px 20px;
                text-decoration: none; border-radius: 5px;">
        查看详细报告
      </a>
    </p>
  </div>
</body>
</html>
"""
    print("HTML邮件可以包含样式和交互链接:")
    print(email_html[:400] + "...")


async def main():
    """主函数"""
    compare_formats()
    show_html_use_cases()
    show_hybrid_approach()
    await demo_hybrid_message()
    await demo_html_scenarios()

    print("\n\n" + "=" * 80)
    print("总结")
    print("=" * 80)
    print("""
HTML通信方案分析:

✅ HTML适合的场景:
   1. 状态报告展示 - 直接在浏览器渲染
   2. 错误报告 - 支持代码高亮、链接
   3. 邮件通知 - 邮件客户端原生支持
   4. Web界面 - 直接渲染，无需转换
   5. 文档归档 - 人类可读

❌ HTML不适合的场景:
   1. 实时通信 - 解析慢，体积大
   2. 大量数据 - 标签开销大
   3. API调用 - 类型不安全
   4. 数据存储 - 解析复杂

推荐方案:
┌─────────────────────────────────────────────────────────────┐
│  智能体间通信 ────────────────> JSON格式                    │
│  (高效、类型安全、易于解析)                                  │
├─────────────────────────────────────────────────────────────┤
│  用户展示/报告 ──────────────> HTML格式                     │
│  (可视化、样式丰富、人类友好)                                │
├─────────────────────────────────────────────────────────────┤
│  混合方案 ────────────────────> JSON载荷 + HTML渲染         │
│  (通信用JSON，展示时转换为HTML)                              │
└─────────────────────────────────────────────────────────────┘

实现建议:
1. 智能体间通信使用JSON
2. Web界面/邮件使用HTML
3. 存储JSON，按需渲染HTML
4. 支持双向转换 (JSON <-> HTML)
""")


if __name__ == "__main__":
    asyncio.run(main())
