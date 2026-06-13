"""事件总线模块

实现基于内存的事件驱动架构，支持发布-订阅模式。
"""

import asyncio
import json
from typing import Dict, List, Callable, Optional, Any
from collections import defaultdict
from datetime import datetime

from .types import Event, generate_event_id, get_current_timestamp


class EventBus:
    """事件总线

    基于内存的事件总线，支持异步事件处理和订阅者管理。
    """

    def __init__(self, name: str = "default"):
        """
        初始化事件总线

        Args:
            name: 事件总线名称
        """
        self.name = name
        self.subscribers: Dict[str, List[Callable]] = defaultdict(list)
        self.event_history: List[Event] = []
        self.max_history_size: int = 1000
        self._lock = asyncio.Lock()

    async def publish(self, event_type: str, payload: Dict[str, Any],
                     source: str = "system") -> Event:
        """发布事件

        Args:
            event_type: 事件类型
            payload: 事件载荷
            source: 事件源

        Returns:
            发布的事件对象
        """
        event = Event(
            event_id=generate_event_id(),
            event_type=event_type,
            source=source,
            timestamp=get_current_timestamp(),
            payload=payload,
        )

        async with self._lock:
            # 添加到历史记录
            self.event_history.append(event)
            if len(self.event_history) > self.max_history_size:
                self.event_history = self.event_history[-self.max_history_size:]

            # 通知订阅者
            subscribers = self.subscribers[event_type].copy()
            if "*" in self.subscribers:  # 通配符订阅者
                subscribers.extend(self.subscribers["*"])

        # 异步通知所有订阅者
        if subscribers:
            tasks = [callback(event) for callback in subscribers]
            await asyncio.gather(*tasks, return_exceptions=True)

        return event

    def subscribe(self, event_type: str, callback: Callable) -> None:
        """订阅事件

        Args:
            event_type: 要订阅的事件类型，使用"*"订阅所有事件
            callback: 回调函数，接收Event对象作为参数
        """
        self.subscribers[event_type].append(callback)

    def unsubscribe(self, event_type: str, callback: Callable) -> bool:
        """取消订阅事件

        Args:
            event_type: 事件类型
            callback: 要取消的回调函数

        Returns:
            是否成功取消订阅
        """
        if event_type in self.subscribers:
            try:
                self.subscribers[event_type].remove(callback)
                return True
            except ValueError:
                pass
        return False

    def get_subscriber_count(self, event_type: Optional[str] = None) -> int:
        """获取订阅者数量

        Args:
            event_type: 事件类型，None表示所有类型

        Returns:
            订阅者数量
        """
        if event_type is None:
            return sum(len(callbacks) for callbacks in self.subscribers.values())
        return len(self.subscribers.get(event_type, []))

    async def get_event_history(self,
                               event_type: Optional[str] = None,
                               limit: int = 100) -> List[Event]:
        """获取事件历史

        Args:
            event_type: 筛选事件类型，None表示所有类型
            limit: 返回的事件数量限制

        Returns:
            事件历史列表
        """
        async with self._lock:
            history = self.event_history.copy()

        if event_type:
            history = [event for event in history if event.event_type == event_type]

        return history[-limit:]

    def clear_history(self) -> None:
        """清空事件历史"""
        self.event_history.clear()

    def get_stats(self) -> Dict[str, Any]:
        """获取事件总线统计信息

        Returns:
            统计信息字典
        """
        total_events = len(self.event_history)
        event_types = set(event.event_type for event in self.event_history)

        return {
            "name": self.name,
            "total_events_published": total_events,
            "unique_event_types": len(event_types),
            "subscriber_counts": {
                event_type: len(callbacks)
                for event_type, callbacks in self.subscribers.items()
            },
            "latest_event": (
                self.event_history[-1] if self.event_history else None
            ),
        }

    def __str__(self) -> str:
        """字符串表示"""
        return f"EventBus(name={self.name}, subscribers={self.get_subscriber_count()})"

    def __repr__(self) -> str:
        """详细表示"""
        stats = self.get_stats()
        return (
            f"EventBus(name={self.name!r}, "
            f"total_events={stats['total_events_published']}, "
            f"subscribers={stats['subscriber_counts']})"
        )


class EventLogger:
    """事件日志记录器

    用于记录事件总线的活动。
    """

    def __init__(self, log_file: Optional[str] = None):
        """
        初始化事件日志记录器

        Args:
            log_file: 日志文件路径，None表示不写入文件
        """
        self.log_file = log_file
        self.logs: List[Dict[str, Any]] = []

    async def log_event(self, event: Event) -> None:
        """记录事件

        Args:
            event: 要记录的事件
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "event_id": event.event_id,
            "event_type": event.event_type,
            "source": event.source,
            "payload": event.payload,
        }

        self.logs.append(log_entry)

        # 写入文件
        if self.log_file:
            try:
                with open(self.log_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
            except IOError as e:
                print(f"写入事件日志失败: {e}")

    def get_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        """获取日志记录

        Args:
            limit: 返回的日志数量限制

        Returns:
            日志记录列表
        """
        return self.logs[-limit:]

    def clear_logs(self) -> None:
        """清空日志记录"""
        self.logs.clear()


# 全局事件总线实例
_global_event_bus: Optional[EventBus] = None


def get_global_event_bus() -> EventBus:
    """获取全局事件总线实例

    Returns:
        全局事件总线实例
    """
    global _global_event_bus
    if _global_event_bus is None:
        _global_event_bus = EventBus(name="global")
    return _global_event_bus


async def publish_global_event(event_type: str, payload: Dict[str, Any],
                              source: str = "system") -> Event:
    """发布全局事件

    Args:
        event_type: 事件类型
        payload: 事件载荷
        source: 事件源

    Returns:
        发布的事件对象
    """
    event_bus = get_global_event_bus()
    return await event_bus.publish(event_type, payload, source)


def subscribe_global_event(event_type: str, callback: Callable) -> None:
    """订阅全局事件

    Args:
        event_type: 要订阅的事件类型
        callback: 回调函数
    """
    event_bus = get_global_event_bus()
    event_bus.subscribe(event_type, callback)