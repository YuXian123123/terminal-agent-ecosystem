"""Agent注册中心模块

提供Agent的注册、发现、健康检查等功能。
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Set
from enum import Enum

from .types import AgentState, AgentCapability
from .agent_base import ExpertAgent


@dataclass
class RegistryConfig:
    """注册中心配置"""
    heartbeat_timeout_seconds: float = 30.0  # 心跳超时时间
    max_agents: int = 100  # 最大Agent数量
    auto_cleanup_interval: float = 60.0  # 自动清理间隔


@dataclass
class AgentInfo:
    """Agent信息"""
    agent_id: str
    name: str
    state: AgentState
    capabilities: List[AgentCapability]
    operations: Set[str]
    created_at: str
    last_heartbeat: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_healthy(self) -> bool:
        """检查Agent是否健康"""
        return self.state not in [AgentState.OFFLINE, AgentState.ERROR]


class AgentRegistry:
    """Agent注册中心

    负责Agent的注册、发现、健康检查和状态管理。
    """

    def __init__(self, config: Optional[RegistryConfig] = None):
        """
        初始化注册中心

        Args:
            config: 注册中心配置
        """
        self.config = config or RegistryConfig()
        self._agents: Dict[str, AgentInfo] = {}
        self._agent_instances: Dict[str, ExpertAgent] = {}
        self._operation_index: Dict[str, Set[str]] = {}  # operation -> agent_ids

    async def register(self, agent: ExpertAgent) -> bool:
        """
        注册Agent

        Args:
            agent: 要注册的智能体

        Returns:
            是否注册成功
        """
        agent_id = agent.agent_id

        # 检查是否已存在
        if agent_id in self._agents:
            return False

        # 确保Agent已初始化
        if not agent._initialized:
            await agent.initialize()

        # 获取能力
        capabilities = agent.capabilities
        operations = set()
        for cap in capabilities:
            operations.update(cap.supported_operations)

        # 创建Agent信息
        now = datetime.now().isoformat()
        info = AgentInfo(
            agent_id=agent_id,
            name=agent.name,
            state=agent.state,
            capabilities=capabilities,
            operations=operations,
            created_at=now,
            last_heartbeat=now,
        )

        # 存储
        self._agents[agent_id] = info
        self._agent_instances[agent_id] = agent

        # 更新操作索引
        for op in operations:
            if op not in self._operation_index:
                self._operation_index[op] = set()
            self._operation_index[op].add(agent_id)

        return True

    async def deregister(self, agent_id: str) -> bool:
        """
        注销Agent

        Args:
            agent_id: 要注销的智能体ID

        Returns:
            是否注销成功
        """
        if agent_id not in self._agents:
            return False

        info = self._agents[agent_id]

        # 从操作索引中移除
        for op in info.operations:
            if op in self._operation_index:
                self._operation_index[op].discard(agent_id)

        # 删除Agent
        del self._agents[agent_id]
        if agent_id in self._agent_instances:
            del self._agent_instances[agent_id]

        return True

    def get_agent(self, agent_id: str) -> Optional[AgentInfo]:
        """
        获取Agent信息

        Args:
            agent_id: 智能体ID

        Returns:
            Agent信息，如果不存在返回None
        """
        return self._agents.get(agent_id)

    def find_agents_by_operation(self, operation: str) -> List[AgentInfo]:
        """
        通过操作查找Agent

        Args:
            operation: 操作名称

        Returns:
            支持该操作的Agent列表
        """
        agent_ids = self._operation_index.get(operation, set())
        return [
            self._agents[aid]
            for aid in agent_ids
            if aid in self._agents
        ]

    def find_agents_by_capability(self, capability_name: str) -> List[AgentInfo]:
        """
        通过能力查找Agent

        Args:
            capability_name: 能力名称

        Returns:
            具有该能力的Agent列表
        """
        result = []
        for info in self._agents.values():
            for cap in info.capabilities:
                if cap.name == capability_name:
                    result.append(info)
                    break
        return result

    def list_all_agents(self) -> List[AgentInfo]:
        """
        列出所有Agent

        Returns:
            所有Agent信息列表
        """
        return list(self._agents.values())

    def list_healthy_agents(self) -> List[AgentInfo]:
        """
        列出健康的Agent

        Returns:
            健康的Agent信息列表
        """
        return [info for info in self._agents.values() if info.is_healthy()]

    async def health_check(self, agent_id: str) -> Dict[str, Any]:
        """
        检查Agent健康状态

        Args:
            agent_id: 智能体ID

        Returns:
            健康状态信息
        """
        info = self._agents.get(agent_id)
        if not info:
            return {
                "agent_id": agent_id,
                "healthy": False,
                "error": "Agent not registered",
            }

        # 尝试调用Agent的健康检查
        instance = self._agent_instances.get(agent_id)
        if instance:
            try:
                health = await instance.health_check()
                return health
            except Exception as e:
                return {
                    "agent_id": agent_id,
                    "healthy": False,
                    "error": str(e),
                }

        return {
            "agent_id": agent_id,
            "healthy": info.is_healthy(),
            "state": info.state,
        }

    async def heartbeat(self, agent_id: str) -> bool:
        """
        发送心跳

        Args:
            agent_id: 智能体ID

        Returns:
            是否成功
        """
        info = self._agents.get(agent_id)
        if not info:
            return False

        info.last_heartbeat = datetime.now().isoformat()

        # 如果Agent是离线状态，恢复为空闲状态
        if info.state == AgentState.OFFLINE:
            info.state = AgentState.IDLE
            instance = self._agent_instances.get(agent_id)
            if instance:
                instance.state = AgentState.IDLE

        return True

    def check_timeouts(self):
        """
        检查超时的Agent并标记为离线
        """
        now = datetime.now()
        timeout = timedelta(seconds=self.config.heartbeat_timeout_seconds)

        for info in self._agents.values():
            last_heartbeat = datetime.fromisoformat(info.last_heartbeat)
            if now - last_heartbeat > timeout:
                if info.state != AgentState.OFFLINE:
                    info.state = AgentState.OFFLINE
                    instance = self._agent_instances.get(info.agent_id)
                    if instance:
                        instance.state = AgentState.OFFLINE

    def get_stats(self) -> Dict[str, Any]:
        """
        获取注册中心统计信息

        Returns:
            统计信息字典
        """
        total = len(self._agents)
        healthy = len(self.list_healthy_agents())
        offline = sum(1 for info in self._agents.values()
                      if info.state == AgentState.OFFLINE)

        return {
            "total_agents": total,
            "healthy_agents": healthy,
            "offline_agents": offline,
            "total_operations": len(self._operation_index),
        }

    def get_agent_instance(self, agent_id: str) -> Optional[ExpertAgent]:
        """
        获取Agent实例

        Args:
            agent_id: 智能体ID

        Returns:
            Agent实例，如果不存在返回None
        """
        return self._agent_instances.get(agent_id)
