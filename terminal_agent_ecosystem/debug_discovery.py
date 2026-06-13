from src.core.agent_registry import AgentRegistry, AgentInfo
from src.core.types import AgentState

registry = AgentRegistry()

# 添加Agent
info = AgentInfo(
    agent_id="reader_001",
    name="Reader",
    state=AgentState.IDLE,
    capabilities=[],
    operations={"read", "parse"},
    created_at="2024-01-01",
    last_heartbeat="2024-01-01"
)
registry._agents["reader_001"] = info

# 更新操作索引
registry._operation_index["read"] = {"reader_001"}

# 测试查找
found = registry.find_agents_by_operation("read")
print(f"Found agents: {[a.agent_id for a in found]}")

# 直接检查
print(f"Agents in registry: {list(registry._agents.keys())}")
print(f"Operation index: {registry._operation_index}")
