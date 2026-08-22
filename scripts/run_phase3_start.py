"""Phase 3.5 · 第一段：跑到 interrupt 就【退出进程】，状态存进 SQLite。

演示 durable execution（第10/17轮）：这个脚本跑完就结束、进程销毁。
状态不在内存里，而在 data/checkpoints.sqlite 文件里。
之后运行 run_phase3_resume.py（全新进程）能从这里接着跑。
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

from job_copilot.graph_v3 import build_graph
from job_copilot.mock_data import load_resume_prefs

DB = str(Path(__file__).parent.parent / "data" / "checkpoints.sqlite")
THREAD_ID = "session-001"


def main() -> None:
    # 为了演示可重复：每次 start 清掉旧存档，从干净的会话开始
    db_path = Path(DB)
    if db_path.exists():
        db_path.unlink()

    resume, prefs = load_resume_prefs()

    # ⭐ 契约2：SqliteSaver 用 with 打开
    with SqliteSaver.from_conn_string(DB) as cp:
        # 复用 graph_v3 的 build_graph()，用 SQLite checkpointer 编译（不改 graph_v3）
        graph = build_graph().compile(checkpointer=cp)
        config = {"configurable": {"thread_id": THREAD_ID}}

        print("=== 进程A：从头跑到 human_review 中断 ===\n")
        result = graph.invoke(
            {
                "resume": resume,
                "preferences": prefs,
                "jobs": [],
                "screened": [],
                "evaluations": [],
                "ranked": [],
                "drafts": [],
                "human_decisions": {},
                "approved_job_ids": [],
            },
            config=config,
        )

        if "__interrupt__" not in result:
            print("（没触发中断——可能没有值得起草的岗位）")
            return

        payload = result["__interrupt__"][0].value
        print(f"\n⏸ 已暂停：{payload['message']}\n")
        for d in payload["drafts"]:
            print(f"--- {d['job_id']} ---")
            print(f"  {d['greeting']}\n")

    # with 块结束 = SQLite 连接关闭。下面 main 返回 = 进程退出。
    print("=" * 50)
    print(f"✅ 状态已持久化到: {DB}")
    print(f"✅ thread_id = {THREAD_ID}")
    print("✅ 本进程即将退出。运行下面命令用【全新进程】恢复：")
    print("   uv run python scripts/run_phase3_resume.py")


if __name__ == "__main__":
    main()
