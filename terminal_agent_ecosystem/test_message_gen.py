import asyncio
from pathlib import Path
import shutil

from src.core.thinking import ThinkingAgent
from src.core.agent_registry import AgentRegistry

async def test():
    # 清理
    test_path = Path("test_msg_gen")
    if test_path.exists():
        shutil.rmtree(test_path)

    # 创建Agent
    registry = AgentRegistry()
    thinker = ThinkingAgent(
        agent_id="thinker_test",
        registry=registry,
        message_store="test_msg_gen"
    )
    await thinker.initialize()

    # 发送消息
    await thinker.send_message(
        receiver="agent_002",
        message_type="task_request",
        payload={"task": "analyze", "data": "test.csv"},
        priority="high"
    )

    # 广播
    await thinker.broadcast(
        message_type="status_update",
        payload={"status": "processing"}
    )

    # 检查生成的文件
    msg_dir = test_path
    date_dirs = list(msg_dir.glob("20*")) if msg_dir.exists() else []

    with open("msg_gen_results.txt", "w") as f:
        f.write(f"Messages directory exists: {msg_dir.exists()}\n")
        f.write(f"Date directories: {len(date_dirs)}\n")
        if date_dirs:
            html_files = list(date_dirs[0].glob("*.html"))
            f.write(f"HTML files: {len(html_files)}\n")
            for hf in html_files[:3]:
                f.write(f"  - {hf.name}\n")

    # 清理
    if test_path.exists():
        shutil.rmtree(test_path)

asyncio.run(test())
