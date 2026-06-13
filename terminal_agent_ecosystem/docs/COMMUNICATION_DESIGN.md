# 智能体通信系统设计

## 核心问题回答

### Q: 使用MD文档还是其他传输协议？

**答案：使用JSON格式的消息，支持多种传输协议**

| 方案 | 适用性 | 说明 |
|------|--------|------|
| **MD文档** | ❌ 不适合 | 仅适合人类阅读，程序解析困难 |
| **JSON消息** | ✅ 推荐 | 结构化、易解析、跨语言支持 |
| **Protobuf** | 可选 | 高性能场景，但需要预定义schema |

### Q: 使用什么传输协议？

**答案：根据场景选择，系统支持多种协议**

| 协议 | 场景 | 延迟 | 复杂度 |
|------|------|------|--------|
| **InMemoryChannel** | 单进程应用 | 极低 | 低 |
| **FileChannel** | 跨进程持久化 | 中 | 低 |
| **WebSocket** | 分布式实时通信 | 低 | 中 |
| **MQTT** | IoT/大规模分布式 | 中 | 高 |

## 消息格式设计

### 标准消息结构（JSON）

```json
{
  "message_id": "msg_abc123",
  "message_type": "task_request",
  "sender": "cleaner_001",
  "receiver": "analyzer_001",
  "timestamp": "2024-01-01T12:00:00",
  "payload": {
    "task": "analyze_data",
    "parameters": {...}
  },
  "priority": 5,
  "correlation_id": "req_xyz789",
  "ttl": 60,
  "metadata": {}
}
```

### 字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| message_id | string | 消息唯一标识 |
| message_type | enum | 消息类型 |
| sender | string | 发送者ID |
| receiver | string | 接收者ID，"*"表示广播 |
| timestamp | ISO8601 | 时间戳 |
| payload | object | 消息内容 |
| priority | int | 优先级 1-20 |
| correlation_id | string | 关联消息ID（请求-响应） |
| ttl | int | 生存时间（秒） |
| metadata | object | 扩展元数据 |

## 消息类型定义

### 1. 任务相关

```python
class MessageType(Enum):
    # 任务流程
    TASK_REQUEST = "task_request"      # 任务请求
    TASK_RESPONSE = "task_response"    # 任务响应
    TASK_PROGRESS = "task_progress"    # 进度更新
    TASK_ERROR = "task_error"          # 任务错误
```

**任务请求示例**:
```json
{
  "message_type": "task_request",
  "payload": {
    "task_type": "clean_data",
    "data_id": "file_001",
    "requirements": {"quality_target": 90}
  }
}
```

### 2. 协作相关

```python
    # 协作机制
    HELP_REQUEST = "help_request"      # 请求帮助
    HELP_RESPONSE = "help_response"    # 帮助响应
    STATUS_UPDATE = "status_update"    # 状态更新
    CAPABILITY_QUERY = "capability_query"  # 能力查询
```

**帮助请求示例**:
```json
{
  "message_type": "help_request",
  "payload": {
    "problem": "内存不足，文件200MB",
    "context": {"available_memory": "500MB"},
    "required_capabilities": ["chunk_processing"]
  }
}
```

### 3. 学习相关

```python
    # 学习共享
    EXPERIENCE_SHARE = "experience_share"  # 经验分享
    STRATEGY_UPDATE = "strategy_update"    # 策略更新
    FAILURE_REPORT = "failure_report"      # 失败报告
```

**失败报告示例**:
```json
{
  "message_type": "failure_report",
  "payload": {
    "error_type": "encoding_error",
    "error_message": "无法识别编码",
    "context": {"attempted_encodings": ["utf-8", "gbk"]}
  }
}
```

### 4. 系统相关

```python
    # 系统管理
    HEARTBEAT = "heartbeat"        # 心跳
    SHUTDOWN = "shutdown"          # 关闭
    REGISTER = "register"          # 注册
    DEREGISTER = "deregister"      # 注销
```

## 通信通道实现

### 1. 内存通道（推荐单进程）

```python
from src.core.communication import InMemoryChannel, AgentCommunicator

# 创建通道
channel = InMemoryChannel()

# 创建通信器
communicator = AgentCommunicator("agent_001", channel)
await communicator.start()

# 发送消息
await communicator.send_message(
    receiver="agent_002",
    message_type=MessageType.TASK_REQUEST,
    payload={"task": "clean_data"}
)
```

**优点**: 延迟极低、无外部依赖
**缺点**: 仅限单进程

### 2. 文件通道（跨进程持久化）

```python
from src.core.communication import FileChannel

channel = FileChannel("channels/my_app")
communicator = AgentCommunicator("agent_001", channel)
```

**优点**: 跨进程、持久化、可审计
**缺点**: 延迟较高

### 3. WebSocket通道（分布式实时）

```python
from src.core.communication import WebSocketChannel

channel = WebSocketChannel("ws://localhost:8765")
communicator = AgentCommunicator("agent_001", channel)
```

**优点**: 实时双向、支持远程
**缺点**: 需要服务器

### 4. MQTT通道（大规模分布式）

```python
from src.core.communication import MQTTChannel

channel = MQTTChannel(broker="localhost", port=1883)
communicator = AgentCommunicator("agent_001", channel)
```

**优点**: 低带宽、消息可靠
**缺点**: 需要Broker

## 通信模式

### 1. 请求-响应模式

```python
# 发送请求并等待响应
response = await communicator.send_request(
    receiver="analyzer_001",
    message_type=MessageType.TASK_REQUEST,
    payload={"task": "analyze"},
    timeout=30.0
)

if response:
    print(f"结果: {response.payload}")
```

### 2. 广播模式

```python
# 广播消息给所有智能体
await communicator.broadcast(
    message_type=MessageType.FAILURE_REPORT,
    payload={"error": "encoding_failed"}
)
```

### 3. 订阅模式

```python
# 订阅特定消息类型
async def handle_help_request(message):
    print(f"收到帮助请求: {message.payload}")

communicator.register_handler(
    MessageType.HELP_REQUEST,
    handle_help_request
)
```

## 典型通信场景

### 场景1: 任务协作

```
Coordinator                    Executor
    │                              │
    │──── task_request ────────────>
    │                              │
    │                              │── 处理任务
    │                              │
    │<─── task_response ───────────│
    │                              │
```

### 场景2: 帮助协作

```
Agent1              Agent2              Agent3
  │                    │                   │
  │── help_request ────>                   │
  │                    │                   │
  │                    │<── help_response ─│
  │                    │                   │
  │<── help_response ──│                   │
  │                    │                   │
```

### 场景3: 经验共享

```
Agent1              Agent2              Agent3
  │                    │                   │
  │── experience_share (broadcast) ───────>
  │                    │                   │
  │                    │<── 记录经验        │
  │                    │                   │
```

## 协议选择指南

```
┌─────────────────────────────────────────────────────┐
│                    开始选择                          │
└─────────────────────┬───────────────────────────────┘
                      │
                      ▼
              ┌───────────────┐
              │ 是否需要跨进程？ │
              └───────┬───────┘
                      │
           ┌──────────┴──────────┐
           │                     │
           ▼                     ▼
    ┌──────────┐          ┌──────────┐
    │    否    │          │    是    │
    └────┬─────┘          └────┬─────┘
         │                     │
         ▼                     ▼
  ┌─────────────┐     ┌───────────────┐
  │InMemoryChannel│   │是否需要实时？  │
  └─────────────┘     └───────┬───────┘
                              │
                   ┌──────────┴──────────┐
                   │                     │
                   ▼                     ▼
            ┌──────────┐          ┌──────────┐
            │    是    │          │    否    │
            └────┬─────┘          └────┬─────┘
                 │                     │
                 ▼                     ▼
          ┌──────────┐          ┌──────────┐
          │WebSocket │          │   MQTT   │
          └──────────┘          └──────────┘
```

## 为什么不使用MD文档？

| 特性 | MD文档 | JSON消息 |
|------|--------|---------|
| 程序解析 | ❌ 困难 | ✅ 简单 |
| 结构化 | ❌ 弱 | ✅ 强 |
| 类型检查 | ❌ 无 | ✅ 有 |
| 跨语言 | ❌ 差 | ✅ 好 |
| 性能 | ❌ 低 | ✅ 高 |
| 流式处理 | ❌ 不支持 | ✅ 支持 |

**结论**: MD文档适合写文档，JSON适合程序间通信。

---

**生成时间**: 2026-05-24
**实现文件**: `src/core/communication.py`
**演示脚本**: `examples/demo_agent_communication.py`
