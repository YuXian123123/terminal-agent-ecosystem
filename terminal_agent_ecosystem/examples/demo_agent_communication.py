"""智能体通信演示

展示智能体之间的各种通信场景：
1. 任务请求与响应
2. 帮助请求与协作
3. 失败报告与学习
4. 经验分享与策略更新
5. 多种通信协议对比
"""

import asyncio
import sys
from typing import Dict, Any, Optional

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.core.communication import (
    AgentCommunicator,
    AgentMessage,
    AgentInfo,
    MessageType,
    MessagePriority,
    InMemoryChannel,
    FileChannel,
    get_global_channel
)


class DemoCleaningAgent:
    """演示清洗智能体"""

    def __init__(self, agent_id: str, channel: Optional[InMemoryChannel] = None):
        self.agent_id = agent_id
        self.channel = channel or get_global_channel()
        self.communicator = AgentCommunicator(agent_id, self.channel)

        # 注册自定义处理器
        self.communicator.register_handler(
            MessageType.HELP_REQUEST,
            self.handle_help_request
        )
        self.communicator.register_handler(
            MessageType.FAILURE_REPORT,
            self.handle_failure_report
        )
        self.communicator.register_handler(
            MessageType.EXPERIENCE_SHARE,
            self.handle_experience_share
        )
        self.communicator.register_handler(
            MessageType.STRATEGY_UPDATE,
            self.handle_strategy_update
        )
        self.communicator.register_handler(
            MessageType.TASK_REQUEST,
            self.handle_task_request
        )

        # 本地知识
        self.learned_strategies: Dict[str, Any] = {}
        self.shared_experiences: list = []

    async def start(self):
        """启动智能体"""
        await self.communicator.start()

        # 注册能力
        self.channel.register_agent(AgentInfo(
            agent_id=self.agent_id,
            agent_type="data_cleaning",
            capabilities=["clean_data", "handle_missing", "detect_outliers", "fix_encoding"],
            status="idle",
            last_heartbeat=""
        ))

        print(f"[{self.agent_id}] 已启动并注册")

    async def stop(self):
        """停止智能体"""
        await self.communicator.stop()
        print(f"[{self.agent_id}] 已停止")

    async def send_heartbeat(self):
        """发送心跳"""
        await self.communicator.send_message(
            receiver="*",
            message_type=MessageType.HEARTBEAT,
            payload={"agent_id": self.agent_id}
        )

    async def request_help(self, problem: str, context: Dict[str, Any]) -> Optional[AgentMessage]:
        """请求帮助"""
        print(f"\n[{self.agent_id}] 请求帮助: {problem[:50]}...")

        response = await self.communicator.request_help(
            problem=problem,
            context=context,
            target_capabilities=["clean_data"]
        )

        if response:
            print(f"[{self.agent_id}] 收到帮助响应: {response.payload.get('solution', 'N/A')[:50]}...")
        else:
            print(f"[{self.agent_id}] 未收到帮助响应")

        return response

    async def handle_help_request(self, message: AgentMessage):
        """处理帮助请求"""
        problem = message.payload.get("problem", "")
        print(f"\n[{self.agent_id}] 收到帮助请求:")
        print(f"  问题: {problem[:100]}...")

        # 模拟提供解决方案
        solution = f"建议使用IQR方法处理异常值，或尝试多种编码方式"

        # 发送响应
        await self.communicator.send_response(
            receiver=message.sender,
            correlation_id=message.message_id,
            payload={
                "solution": solution,
                "confidence": 0.85,
                "suggested_actions": [
                    {"action": "detect_encoding", "method": "chardet"},
                    {"action": "try_multiple_encodings", "encodings": ["utf-8", "gbk"]}
                ]
            }
        )

        print(f"[{self.agent_id}] 已发送帮助响应")

    async def handle_task_request(self, message: AgentMessage):
        """处理任务请求"""
        task_type = message.payload.get("task_type", "")
        print(f"\n[{self.agent_id}] 收到任务请求: {task_type}")

        # 模拟处理任务
        result = {"status": "completed", "quality_score": 95.0}

        await self.communicator.send_response(
            receiver=message.sender,
            correlation_id=message.message_id,
            payload=result
        )

        print(f"[{self.agent_id}] 任务完成，已发送响应")

    async def report_failure(self, error_type: str, error_message: str, context: Dict[str, Any]):
        """报告失败"""
        print(f"\n[{self.agent_id}] 报告失败: {error_type}")

        await self.communicator.report_failure(
            error_type=error_type,
            error_message=error_message,
            context=context
        )

        print(f"[{self.agent_id}] 失败报告已广播")

    async def handle_failure_report(self, message: AgentMessage):
        """处理失败报告"""
        error_type = message.payload.get("error_type")
        error_message = message.payload.get("error_message")

        print(f"\n[{self.agent_id}] 收到失败报告:")
        print(f"  来自: {message.sender}")
        print(f"  错误类型: {error_type}")
        print(f"  错误信息: {error_message[:50]}...")

        # 记录失败以学习
        self.shared_experiences.append({
            "type": "failure",
            "agent": message.sender,
            "error_type": error_type,
            "lesson": f"避免 {error_type} 类型的错误"
        })

    async def share_experience(self, experience_type: str, data: Dict[str, Any]):
        """分享经验"""
        print(f"\n[{self.agent_id}] 分享经验: {experience_type}")

        await self.communicator.share_experience(
            experience_type=experience_type,
            experience_data=data
        )

        print(f"[{self.agent_id}] 经验已分享")

    async def handle_experience_share(self, message: AgentMessage):
        """处理经验分享"""
        exp_type = message.payload.get("experience_type")
        exp_data = message.payload.get("experience_data")

        print(f"\n[{self.agent_id}] 收到经验分享:")
        print(f"  来自: {message.sender}")
        print(f"  类型: {exp_type}")

        self.shared_experiences.append({
            "type": "success",
            "agent": message.sender,
            "experience_type": exp_type,
            "data": exp_data
        })

        print(f"[{self.agent_id}] 经验已记录 (总数: {len(self.shared_experiences)})")

    async def update_strategy(self, strategy_name: str, strategy_data: Dict[str, Any]):
        """更新策略"""
        print(f"\n[{self.agent_id}] 更新策略: {strategy_name}")

        await self.communicator.update_strategy(
            strategy_name=strategy_name,
            strategy_data=strategy_data
        )

        print(f"[{self.agent_id}] 策略已广播")

    async def handle_strategy_update(self, message: AgentMessage):
        """处理策略更新"""
        strategy_name = message.payload.get("strategy_name")
        strategy_data = message.payload.get("strategy_data")

        print(f"\n[{self.agent_id}] 收到策略更新:")
        print(f"  来自: {message.sender}")
        print(f"  策略名: {strategy_name}")

        self.learned_strategies[strategy_name] = strategy_data
        print(f"[{self.agent_id}] 策略已学习 (总数: {len(self.learned_strategies)})")


async def demo_basic_communication():
    """演示基础通信"""
    print("\n" + "=" * 70)
    print("[1] 基础通信演示")
    print("=" * 70)

    # 获取全局通道
    channel = get_global_channel()

    # 创建两个智能体
    agent1 = DemoCleaningAgent("cleaner_1", channel)
    agent2 = DemoCleaningAgent("cleaner_2", channel)

    # 启动
    await agent1.start()
    await agent2.start()

    # 显示注册的智能体
    print(f"\n已注册智能体: {[a.agent_id for a in channel.get_all_agents()]}")

    # 停止
    await agent1.stop()
    await agent2.stop()


async def demo_task_communication():
    """演示任务通信"""
    print("\n\n" + "=" * 70)
    print("[2] 任务通信演示")
    print("=" * 70)

    channel = get_global_channel()

    # 创建协调者和执行者
    coordinator = DemoCleaningAgent("coordinator", channel)
    executor = DemoCleaningAgent("executor", channel)

    await coordinator.start()
    await executor.start()

    # 发送任务请求
    print("\n--- 发送任务请求 ---")
    response = await coordinator.communicator.send_request(
        receiver="executor",
        message_type=MessageType.TASK_REQUEST,
        payload={
            "task_type": "clean_data",
            "data_info": {"rows": 1000, "columns": 10},
            "requirements": {"quality_target": 90}
        },
        timeout=10.0
    )

    if response:
        print(f"任务结果: {response.payload}")

    await coordinator.stop()
    await executor.stop()


async def demo_help_collaboration():
    """演示帮助协作"""
    print("\n\n" + "=" * 70)
    print("[3] 帮助协作演示")
    print("=" * 70)

    channel = get_global_channel()

    agent1 = DemoCleaningAgent("agent_1", channel)
    agent2 = DemoCleaningAgent("agent_2", channel)
    agent3 = DemoCleaningAgent("agent_3", channel)

    await agent1.start()
    await agent2.start()
    await agent3.start()

    # Agent1遇到问题请求帮助
    print("\n--- Agent1 遇到问题请求帮助 ---")
    await agent1.request_help(
        problem="处理大文件时内存不足，文件大小200MB",
        context={
            "file_size_mb": 200,
            "available_memory_mb": 500,
            "error_type": "memory_error"
        }
    )

    await asyncio.sleep(0.5)  # 等待消息处理

    await agent1.stop()
    await agent2.stop()
    await agent3.stop()


async def demo_failure_learning():
    """演示失败学习和广播"""
    print("\n\n" + "=" * 70)
    print("[4] 失败学习演示")
    print("=" * 70)

    channel = get_global_channel()

    agent1 = DemoCleaningAgent("learner_1", channel)
    agent2 = DemoCleaningAgent("learner_2", channel)
    agent3 = DemoCleaningAgent("learner_3", channel)

    await agent1.start()
    await agent2.start()
    await agent3.start()

    # Agent1 报告失败
    print("\n--- Agent1 报告失败 ---")
    await agent1.report_failure(
        error_type="encoding_error",
        error_message="无法识别文件编码，尝试了UTF-8和GBK都失败",
        context={
            "file": "data.txt",
            "attempted_encodings": ["utf-8", "gbk"],
            "partial_success_rate": 0.6
        }
    )

    await asyncio.sleep(0.5)

    # Agent2 分享成功经验
    print("\n--- Agent2 分享成功经验 ---")
    await agent2.share_experience(
        experience_type="encoding_detection",
        data={
            "problem": "编码检测失败",
            "solution": "使用chardet库自动检测编码",
            "success_rate": 0.95,
            "recommended_approach": "try chardet first, then fallback to common encodings"
        }
    )

    await asyncio.sleep(0.5)

    # Agent3 更新策略
    print("\n--- Agent3 更新策略 ---")
    await agent3.update_strategy(
        strategy_name="smart_encoding",
        strategy_data={
            "version": 2,
            "steps": [
                {"action": "detect_encoding", "tool": "chardet"},
                {"action": "try_detected_encoding"},
                {"action": "fallback_to_common", "encodings": ["utf-8", "gbk", "gb2312"]}
            ]
        }
    )

    await asyncio.sleep(0.5)

    # 显示学习结果
    print(f"\n学习结果:")
    print(f"  Agent1 经验数: {len(agent1.shared_experiences)}")
    print(f"  Agent2 经验数: {len(agent2.shared_experiences)}")
    print(f"  Agent3 学习策略数: {len(agent3.learned_strategies)}")

    await agent1.stop()
    await agent2.stop()
    await agent3.stop()


async def demo_protocol_comparison():
    """演示通信协议对比"""
    print("\n\n" + "=" * 70)
    print("[5] 通信协议对比")
    print("=" * 70)

    protocols = [
        {
            "name": "内存通道 (InMemoryChannel)",
            "description": "单进程内通信，速度最快",
            "pros": ["延迟极低", "实现简单", "无外部依赖"],
            "cons": ["仅限单进程", "重启丢失状态"],
            "use_case": "单机应用、开发测试"
        },
        {
            "name": "文件通道 (FileChannel)",
            "description": "跨进程持久化通信",
            "pros": ["跨进程", "持久化", "可审计"],
            "cons": ["延迟较高", "需要清理", "磁盘IO"],
            "use_case": "批处理任务、进程间通信"
        },
        {
            "name": "WebSocket通道",
            "description": "实时双向通信",
            "pros": ["实时性好", "支持远程", "双向通信"],
            "cons": ["需要服务器", "网络依赖", "连接管理复杂"],
            "use_case": "分布式系统、Web应用"
        },
        {
            "name": "MQTT通道",
            "description": "轻量级消息队列",
            "pros": ["低带宽", "支持订阅", "消息可靠"],
            "cons": ["需要Broker", "QoS配置复杂", "调试困难"],
            "use_case": "IoT场景、大规模分布式"
        },
    ]

    print("\n可用通信协议:")
    for i, protocol in enumerate(protocols, 1):
        print(f"\n{i}. {protocol['name']}")
        print(f"   描述: {protocol['description']}")
        print(f"   优点: {', '.join(protocol['pros'])}")
        print(f"   缺点: {', '.join(protocol['cons'])}")
        print(f"   适用场景: {protocol['use_case']}")

    # 推荐选择
    print("\n\n推荐选择策略:")
    print("""
  ┌────────────────────┬────────────────────┐
  │      场景          │    推荐协议        │
  ├────────────────────┼────────────────────┤
  │ 单进程应用         │ InMemoryChannel    │
  │ 开发/测试          │ InMemoryChannel    │
  │ 多进程同机器       │ FileChannel        │
  │ 分布式系统         │ WebSocket/MQTT     │
  │ 需要持久化         │ FileChannel/MQTT   │
  │ 实时性要求高       │ WebSocket          │
  │ 低带宽环境         │ MQTT               │
  └────────────────────┴────────────────────┘
""")


async def demo_message_format():
    """演示消息格式"""
    print("\n\n" + "=" * 70)
    print("[6] 消息格式说明")
    print("=" * 70)

    # JSON格式
    print("\n消息使用JSON格式传输:")
    print("""
{
  "message_id": "uuid",
  "message_type": "task_request|help_request|failure_report|...",
  "sender": "agent_001",
  "receiver": "agent_002",  // "*" 表示广播
  "timestamp": "2024-01-01T12:00:00",
  "payload": {
    // 消息内容，根据类型不同而不同
  },
  "priority": 5,  // 1=LOW, 5=NORMAL, 10=HIGH, 20=URGENT
  "correlation_id": "uuid",  // 用于请求-响应关联
  "ttl": 60,  // 消息生存时间（秒）
  "metadata": {}  // 额外元数据
}
""")

    print("\n消息类型说明:")
    message_types = [
        ("task_request", "任务请求"),
        ("task_response", "任务响应"),
        ("task_progress", "任务进度更新"),
        ("help_request", "帮助请求"),
        ("help_response", "帮助响应"),
        ("failure_report", "失败报告"),
        ("experience_share", "经验分享"),
        ("strategy_update", "策略更新"),
        ("heartbeat", "心跳"),
        ("register/deregister", "注册/注销"),
    ]

    for msg_type, desc in message_types:
        print(f"  {msg_type:<20}: {desc}")

    print("\n\n为什么不使用MD文档?")
    print("""
  1. MD文档适合人类阅读，不适合程序解析
  2. JSON格式易于序列化/反序列化
  3. 支持结构化的元数据
  4. 可以直接映射到编程对象
  5. 支持嵌套和复杂类型
""")


async def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("智能体通信系统演示")
    print("=" * 70)

    await demo_basic_communication()
    await demo_task_communication()
    await demo_help_collaboration()
    await demo_failure_learning()
    await demo_protocol_comparison()
    await demo_message_format()

    print("\n\n" + "=" * 70)
    print("总结")
    print("=" * 70)
    print("""
智能体通信设计要点:

1. 消息格式: JSON (结构化、易解析、跨语言)

2. 通信协议选择:
   - 内存通道: 单进程、低延迟
   - 文件通道: 跨进程、持久化
   - WebSocket: 实时双向、分布式
   - MQTT: 轻量级、大规模

3. 消息类型:
   - 任务相关: request/response/progress/error
   - 协作相关: help/status/capability
   - 学习相关: experience/strategy/failure
   - 系统相关: heartbeat/register/shutdown

4. 关键特性:
   - 请求-响应模式 (correlation_id)
   - 广播机制 (receiver="*")
   - 消息优先级
   - 消息过期 (TTL)
   - 订阅机制

5. 不使用MD文档的原因:
   - 不适合程序解析
   - 缺乏结构化
   - 难以自动处理
""")


if __name__ == "__main__":
    asyncio.run(main())
