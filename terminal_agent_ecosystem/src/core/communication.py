"""智能体通信系统

支持多种通信协议的智能体间通信框架：
1. 内存事件总线 - 单进程内通信
2. WebSocket - 实时双向通信
3. MQTT - 轻量级消息队列
4. 文件通道 - 跨进程持久化通信
"""

import asyncio
import json
import sys
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from enum import Enum
import uuid

# NOTE: Removed stdout wrapping - it causes issues with pytest and other tools
# that manage their own stdout/capturing. Let the calling environment handle encoding.


class MessageType(Enum):
    """消息类型"""
    # 任务相关
    TASK_REQUEST = "task_request"           # 任务请求
    TASK_RESPONSE = "task_response"         # 任务响应
    TASK_PROGRESS = "task_progress"         # 任务进度
    TASK_ERROR = "task_error"               # 任务错误

    # 协作相关
    HELP_REQUEST = "help_request"           # 帮助请求
    HELP_RESPONSE = "help_response"         # 帮助响应
    STATUS_UPDATE = "status_update"         # 状态更新
    CAPABILITY_QUERY = "capability_query"   # 能力查询

    # 学习相关
    EXPERIENCE_SHARE = "experience_share"   # 经验分享
    STRATEGY_UPDATE = "strategy_update"     # 策略更新
    FAILURE_REPORT = "failure_report"       # 失败报告

    # 系统相关
    HEARTBEAT = "heartbeat"                 # 心跳
    SHUTDOWN = "shutdown"                   # 关闭
    REGISTER = "register"                   # 注册
    DEREGISTER = "deregister"               # 注销


class MessagePriority(Enum):
    """消息优先级"""
    LOW = 1
    NORMAL = 5
    HIGH = 10
    URGENT = 20


@dataclass
class AgentMessage:
    """智能体消息"""
    message_id: str
    message_type: MessageType
    sender: str
    receiver: str  # "*" 表示广播
    timestamp: str
    payload: Dict[str, Any]
    priority: MessagePriority = MessagePriority.NORMAL
    correlation_id: Optional[str] = None  # 关联消息ID（用于请求-响应）
    ttl: int = 60  # 生存时间（秒）
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "message_id": self.message_id,
            "message_type": self.message_type.value,
            "sender": self.sender,
            "receiver": self.receiver,
            "timestamp": self.timestamp,
            "payload": self.payload,
            "priority": self.priority.value,
            "correlation_id": self.correlation_id,
            "ttl": self.ttl,
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AgentMessage':
        """从字典创建"""
        return cls(
            message_id=data["message_id"],
            message_type=MessageType(data["message_type"]),
            sender=data["sender"],
            receiver=data["receiver"],
            timestamp=data["timestamp"],
            payload=data["payload"],
            priority=MessagePriority(data.get("priority", 5)),
            correlation_id=data.get("correlation_id"),
            ttl=data.get("ttl", 60),
            metadata=data.get("metadata", {})
        )

    def is_expired(self) -> bool:
        """检查是否过期"""
        created = datetime.fromisoformat(self.timestamp)
        age = (datetime.now() - created).total_seconds()
        return age > self.ttl


@dataclass
class AgentInfo:
    """智能体信息"""
    agent_id: str
    agent_type: str
    capabilities: List[str]
    status: str  # idle, busy, error, offline
    last_heartbeat: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class CommunicationChannel(ABC):
    """通信通道抽象基类"""

    @abstractmethod
    async def connect(self) -> bool:
        """连接通道"""
        pass

    @abstractmethod
    async def disconnect(self) -> bool:
        """断开通道"""
        pass

    @abstractmethod
    async def send(self, message: AgentMessage) -> bool:
        """发送消息"""
        pass

    @abstractmethod
    async def receive(self) -> Optional[AgentMessage]:
        """接收消息"""
        pass

    @abstractmethod
    async def subscribe(self, topic: str, callback: Callable) -> None:
        """订阅主题"""
        pass

    @abstractmethod
    async def unsubscribe(self, topic: str, callback: Callable) -> None:
        """取消订阅"""
        pass


class InMemoryChannel(CommunicationChannel):
    """内存通信通道"""

    def __init__(self):
        self.connected = False
        self.message_queue: asyncio.Queue = asyncio.Queue()
        self.subscribers: Dict[str, List[Callable]] = {}
        self.agent_registry: Dict[str, AgentInfo] = {}

    async def connect(self) -> bool:
        self.connected = True
        return True

    async def disconnect(self) -> bool:
        self.connected = False
        return True

    async def send(self, message: AgentMessage) -> bool:
        if not self.connected:
            return False

        # 广播消息
        if message.receiver == "*":
            for topic, callbacks in self.subscribers.items():
                for callback in callbacks:
                    try:
                        await callback(message)
                    except Exception as e:
                        print(f"回调执行错误: {e}")
        else:
            # 定向消息
            topic = f"agent.{message.receiver}"
            if topic in self.subscribers:
                for callback in self.subscribers[topic]:
                    try:
                        await callback(message)
                    except Exception as e:
                        print(f"回调执行错误: {e}")

        return True

    async def receive(self) -> Optional[AgentMessage]:
        if not self.connected:
            return None
        try:
            return await asyncio.wait_for(
                self.message_queue.get(),
                timeout=1.0
            )
        except asyncio.TimeoutError:
            return None

    async def subscribe(self, topic: str, callback: Callable) -> None:
        if topic not in self.subscribers:
            self.subscribers[topic] = []
        self.subscribers[topic].append(callback)

    async def unsubscribe(self, topic: str, callback: Callable) -> None:
        if topic in self.subscribers:
            try:
                self.subscribers[topic].remove(callback)
            except ValueError:
                pass

    def register_agent(self, agent_info: AgentInfo):
        """注册智能体"""
        self.agent_registry[agent_info.agent_id] = agent_info

    def get_agent(self, agent_id: str) -> Optional[AgentInfo]:
        """获取智能体信息"""
        return self.agent_registry.get(agent_id)

    def get_all_agents(self) -> List[AgentInfo]:
        """获取所有智能体"""
        return list(self.agent_registry.values())


class FileChannel(CommunicationChannel):
    """文件通信通道 - 用于跨进程通信"""

    def __init__(self, channel_path: str = "channels/default"):
        self.channel_path = Path(channel_path)
        self.inbox_path = self.channel_path / "inbox"
        self.outbox_path = self.channel_path / "outbox"
        self.agent_id: Optional[str] = None
        self._running = False
        self._task: Optional[asyncio.Task] = None

    async def connect(self) -> bool:
        self.inbox_path.mkdir(parents=True, exist_ok=True)
        self.outbox_path.mkdir(parents=True, exist_ok=True)
        self._running = True
        return True

    async def disconnect(self) -> bool:
        self._running = False
        if self._task:
            self._task.cancel()
        return True

    async def send(self, message: AgentMessage) -> bool:
        """发送消息到文件"""
        file_path = self.outbox_path / f"{message.message_id}.json"
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(message.to_dict(), f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            print(f"发送消息失败: {e}")
            return False

    async def receive(self) -> Optional[AgentMessage]:
        """从文件接收消息"""
        try:
            for file_path in self.inbox_path.glob("*.json"):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    # 删除已读消息
                    file_path.unlink()
                    return AgentMessage.from_dict(data)
                except Exception:
                    continue
        except Exception:
            pass
        return None

    async def subscribe(self, topic: str, callback: Callable) -> None:
        # 文件通道通过轮询实现订阅
        pass

    async def unsubscribe(self, topic: str, callback: Callable) -> None:
        pass


class WebSocketChannel(CommunicationChannel):
    """WebSocket通信通道"""

    def __init__(self, url: str = "ws://localhost:8765"):
        self.url = url
        self.websocket = None
        self.subscribers: Dict[str, List[Callable]] = {}
        self._running = False

    async def connect(self) -> bool:
        try:
            import websockets
            self.websocket = await websockets.connect(self.url)
            self._running = True
            return True
        except Exception as e:
            print(f"WebSocket连接失败: {e}")
            return False

    async def disconnect(self) -> bool:
        self._running = False
        if self.websocket:
            await self.websocket.close()
        return True

    async def send(self, message: AgentMessage) -> bool:
        if not self.websocket:
            return False
        try:
            await self.websocket.send(json.dumps(message.to_dict()))
            return True
        except Exception as e:
            print(f"WebSocket发送失败: {e}")
            return False

    async def receive(self) -> Optional[AgentMessage]:
        if not self.websocket:
            return None
        try:
            data = await self.websocket.recv()
            return AgentMessage.from_dict(json.loads(data))
        except Exception:
            return None

    async def subscribe(self, topic: str, callback: Callable) -> None:
        if topic not in self.subscribers:
            self.subscribers[topic] = []
        self.subscribers[topic].append(callback)

    async def unsubscribe(self, topic: str, callback: Callable) -> None:
        if topic in self.subscribers:
            try:
                self.subscribers[topic].remove(callback)
            except ValueError:
                pass


class MQTTChannel(CommunicationChannel):
    """MQTT通信通道"""

    def __init__(self, broker: str = "localhost", port: int = 1883):
        self.broker = broker
        self.port = port
        self.client = None
        self.subscribers: Dict[str, List[Callable]] = {}
        self.message_queue: asyncio.Queue = asyncio.Queue()

    async def connect(self) -> bool:
        try:
            import aiomqtt
            self.client = aiomqtt.Client(self.broker, self.port)
            await self.client.__aenter__()
            return True
        except Exception as e:
            print(f"MQTT连接失败: {e}")
            return False

    async def disconnect(self) -> bool:
        if self.client:
            await self.client.__aexit__(None, None, None)
        return True

    async def send(self, message: AgentMessage) -> bool:
        if not self.client:
            return False
        try:
            topic = f"agent/{message.receiver}"
            await self.client.publish(
                topic,
                json.dumps(message.to_dict()).encode()
            )
            return True
        except Exception as e:
            print(f"MQTT发送失败: {e}")
            return False

    async def receive(self) -> Optional[AgentMessage]:
        try:
            return await asyncio.wait_for(
                self.message_queue.get(),
                timeout=1.0
            )
        except asyncio.TimeoutError:
            return None

    async def subscribe(self, topic: str, callback: Callable) -> None:
        if topic not in self.subscribers:
            self.subscribers[topic] = []
        self.subscribers[topic].append(callback)

        if self.client:
            await self.client.subscribe(topic)

    async def unsubscribe(self, topic: str, callback: Callable) -> None:
        if topic in self.subscribers:
            try:
                self.subscribers[topic].remove(callback)
            except ValueError:
                pass


class AgentCommunicator:
    """智能体通信器"""

    def __init__(
        self,
        agent_id: str,
        channel: Optional[CommunicationChannel] = None
    ):
        self.agent_id = agent_id
        self.channel = channel or InMemoryChannel()
        self.message_handlers: Dict[MessageType, Callable] = {}
        self.pending_responses: Dict[str, asyncio.Future] = {}
        self.agent_registry: Dict[str, AgentInfo] = {}

        # 注册默认处理器
        self._register_default_handlers()

    def _register_default_handlers(self):
        """注册默认消息处理器"""
        self.register_handler(MessageType.HEARTBEAT, self._handle_heartbeat)
        self.register_handler(MessageType.REGISTER, self._handle_register)
        self.register_handler(MessageType.TASK_RESPONSE, self._handle_response)

    def register_handler(self, message_type: MessageType, handler: Callable):
        """注册消息处理器"""
        self.message_handlers[message_type] = handler

    async def start(self):
        """启动通信器"""
        await self.channel.connect()

        # 订阅自己的消息
        await self.channel.subscribe(
            f"agent.{self.agent_id}",
            self._handle_message
        )

        # 订阅广播消息
        await self.channel.subscribe(
            "agent.*",
            self._handle_message
        )

        # 注册自己
        await self._register_self()

    async def stop(self):
        """停止通信器"""
        # 发送注销消息
        await self.send_message(
            receiver="*",
            message_type=MessageType.DEREGISTER,
            payload={"agent_id": self.agent_id}
        )
        await self.channel.disconnect()

    async def _register_self(self):
        """注册自己"""
        # 子类可以重写此方法提供更详细的信息
        pass

    async def send_message(
        self,
        receiver: str,
        message_type: MessageType,
        payload: Dict[str, Any],
        priority: MessagePriority = MessagePriority.NORMAL,
        correlation_id: Optional[str] = None
    ) -> str:
        """发送消息"""
        message = AgentMessage(
            message_id=str(uuid.uuid4()),
            message_type=message_type,
            sender=self.agent_id,
            receiver=receiver,
            timestamp=datetime.now().isoformat(),
            payload=payload,
            priority=priority,
            correlation_id=correlation_id
        )

        await self.channel.send(message)
        return message.message_id

    async def send_request(
        self,
        receiver: str,
        message_type: MessageType,
        payload: Dict[str, Any],
        timeout: float = 30.0
    ) -> Optional[AgentMessage]:
        """发送请求并等待响应"""
        message_id = str(uuid.uuid4())
        future = asyncio.Future()
        self.pending_responses[message_id] = future

        await self.send_message(
            receiver=receiver,
            message_type=message_type,
            payload=payload,
            correlation_id=message_id
        )

        try:
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            return None
        finally:
            self.pending_responses.pop(message_id, None)

    async def send_response(
        self,
        receiver: str,
        correlation_id: str,
        payload: Dict[str, Any]
    ):
        """发送响应"""
        await self.send_message(
            receiver=receiver,
            message_type=MessageType.TASK_RESPONSE,
            payload=payload,
            correlation_id=correlation_id
        )

    async def broadcast(
        self,
        message_type: MessageType,
        payload: Dict[str, Any]
    ):
        """广播消息"""
        await self.send_message(
            receiver="*",
            message_type=message_type,
            payload=payload
        )

    async def _handle_message(self, message: AgentMessage):
        """处理接收到的消息"""
        # 检查消息是否过期
        if message.is_expired():
            return

        # 检查是否是发给自己的
        if message.receiver != "*" and message.receiver != self.agent_id:
            return

        # 处理响应
        if message.correlation_id and message.correlation_id in self.pending_responses:
            future = self.pending_responses[message.correlation_id]
            if not future.done():
                future.set_result(message)
            return

        # 调用注册的处理器
        handler = self.message_handlers.get(message.message_type)
        if handler:
            try:
                await handler(message)
            except Exception as e:
                print(f"消息处理错误: {e}")

    async def _handle_heartbeat(self, message: AgentMessage):
        """处理心跳"""
        agent_id = message.payload.get("agent_id")
        if agent_id and hasattr(self.channel, 'agent_registry'):
            if agent_id in self.channel.agent_registry:
                self.channel.agent_registry[agent_id].last_heartbeat = message.timestamp

    async def _handle_register(self, message: AgentMessage):
        """处理注册"""
        if hasattr(self.channel, 'register_agent'):
            agent_info = AgentInfo(
                agent_id=message.payload.get("agent_id"),
                agent_type=message.payload.get("agent_type", "unknown"),
                capabilities=message.payload.get("capabilities", []),
                status="idle",
                last_heartbeat=message.timestamp
            )
            self.channel.register_agent(agent_info)

    async def _handle_response(self, message: AgentMessage):
        """处理响应"""
        # 响应已在 _handle_message 中处理
        pass

    async def request_help(
        self,
        problem: str,
        context: Dict[str, Any],
        target_capabilities: Optional[List[str]] = None
    ) -> Optional[AgentMessage]:
        """请求帮助"""
        payload = {
            "problem": problem,
            "context": context,
            "requester": self.agent_id,
            "required_capabilities": target_capabilities
        }

        # 查找合适的智能体
        if hasattr(self.channel, 'get_all_agents'):
            suitable_agents = self._find_suitable_agents(target_capabilities)
            if suitable_agents:
                # 选择第一个合适的智能体
                return await self.send_request(
                    receiver=suitable_agents[0].agent_id,
                    message_type=MessageType.HELP_REQUEST,
                    payload=payload
                )

        # 广播请求
        return await self.send_request(
            receiver="*",
            message_type=MessageType.HELP_REQUEST,
            payload=payload
        )

    def _find_suitable_agents(
        self,
        required_capabilities: Optional[List[str]]
    ) -> List[AgentInfo]:
        """查找合适的智能体"""
        if not hasattr(self.channel, 'get_all_agents'):
            return []

        agents = self.channel.get_all_agents()

        if not required_capabilities:
            return [a for a in agents if a.agent_id != self.agent_id and a.status == "idle"]

        suitable = []
        for agent in agents:
            if agent.agent_id == self.agent_id:
                continue
            if agent.status != "idle":
                continue
            if all(cap in agent.capabilities for cap in required_capabilities):
                suitable.append(agent)

        return suitable

    async def report_failure(
        self,
        error_type: str,
        error_message: str,
        context: Dict[str, Any]
    ):
        """报告失败"""
        await self.broadcast(
            MessageType.FAILURE_REPORT,
            {
                "agent_id": self.agent_id,
                "error_type": error_type,
                "error_message": error_message,
                "context": context
            }
        )

    async def share_experience(
        self,
        experience_type: str,
        experience_data: Dict[str, Any]
    ):
        """分享经验"""
        await self.broadcast(
            MessageType.EXPERIENCE_SHARE,
            {
                "agent_id": self.agent_id,
                "experience_type": experience_type,
                "experience_data": experience_data
            }
        )

    async def update_strategy(
        self,
        strategy_name: str,
        strategy_data: Dict[str, Any]
    ):
        """更新策略"""
        await self.broadcast(
            MessageType.STRATEGY_UPDATE,
            {
                "agent_id": self.agent_id,
                "strategy_name": strategy_name,
                "strategy_data": strategy_data
            }
        )


# 全局通信管理器
_global_channel: Optional[InMemoryChannel] = None


def get_global_channel() -> InMemoryChannel:
    """获取全局通信通道"""
    global _global_channel
    if _global_channel is None:
        _global_channel = InMemoryChannel()
    return _global_channel
