"""Phase 3.5 · 第二段：全新进程，从 SQLite 恢复，跑完 finalize。

关键：这是一次【独立的 python 运行】——它没有进程A的任何内存。
它能接着跑，靠的完全是 data/checkpoints.sqlite 里的存档 + 同一个 thread_id。
这就是 durable execution 的证明：状态活在外部存储，进程可随意销毁重建。
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from job_copilot.graph_v3 import build_graph

DB = str(Path(__file__).parent.parent / "data" / "checkpoints.sqlite")
THREAD_ID = "session-001"


def main() -> None:
    if not Path(DB).exists():
        print(f"❌ 找不到存档 {DB}，请先运行 run_phase3_start.py")
        return

    # ⭐ 契约3：同一个 SQLite 文件 + 同一个 thread_id = 续上进程A的状态
    with SqliteSaver.from_conn_string(DB) as cp:
        graph = build_graph().compile(checkpointer=cp)
        config = {"configurable": {"thread_id": THREAD_ID}}

        # 先看一眼从磁盘恢复出来的状态：图停在哪个节点、有没有待处理的中断
        snapshot = graph.get_state(config)
        print("=== 进程B：从 SQLite 恢复的状态 ===")
        print(f"  下一步待执行节点: {snapshot.next}")   # 应该是 ('human_review',)
        print(f"  已起草岗位数: {len(snapshot.values.get('drafts', []))}")
        print()

        # 模拟人工决定（真实场景：Web/CLI 输入）
        human_decision = "approve"
        print(f">>> 模拟人工决定: {human_decision}\n")

        print("=== Command(resume) 恢复，跑完 finalize ===\n")
        # ⭐ 契约4：Command(resume=值) 恢复，同一 thread_id；不用再传 state（已在磁盘）
        final = graph.invoke(Command(resume=human_decision), config=config)

        print("\n=== 最终结果 ===")
        print(f"批准可发送的岗位: {final.get('approved_job_ids')}")
        print("\n🎉 全新进程成功接续了上一个进程的中断——durable execution 验证通过！")


if __name__ == "__main__":
    main()
