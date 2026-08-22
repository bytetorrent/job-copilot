"""Phase 7 · 方式B：子图 —— add_node 直接传编译好的 deep agent。

验证点：
1. 契约2：父 state 声明 messages + add_messages，子图经共享 channel 收发任务/结论
2. 契约3：checkpoint 表里出现 checkpoint_ns='research:<uuid>' —— 子图状态隔离的实战复现
3. 子图的 messages（含工具调用往返）经 add_messages 合并回父 state

只跑 job-002 一个岗位，控制配额。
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

from job_copilot.mock_data import ensure_mock_data
from job_copilot.multi_agent import build_graph_b

DB = str(Path(__file__).parent.parent / "data" / "phase7_b.sqlite")


def main() -> None:
    db = Path(DB)
    if db.exists():
        db.unlink()

    job = next(j for j in ensure_mock_data() if j.job_id == "job-002")

    with SqliteSaver.from_conn_string(DB) as cp:
        graph = build_graph_b().compile(checkpointer=cp)
        result = graph.invoke(
            {"messages": [], "job": job,
             "resume_summary": "6年后端工程师，近一年做LLM客服agent(工具调用+评估体系)，熟悉LangChain/RAG",
             "research_report": ""},
            config={"configurable": {"thread_id": "p7b-1"}},
        )

    print("\n===== 方式B 调研报告 =====")
    print(result["research_report"][:800])

    # 验证点2：checkpoint_ns 应出现 'research:<uuid>'（子图状态隔离）
    import sqlite3
    conn = sqlite3.connect(DB)
    nss = {r[0] for r in conn.execute("SELECT DISTINCT checkpoint_ns FROM checkpoints")}
    conn.close()
    print(f"\ncheckpoint_ns 集合: {nss}")
    print("（应包含 '' 父图 + 'research:<uuid>' 子图 —— 契约3 实战复现）")


if __name__ == "__main__":
    main()
