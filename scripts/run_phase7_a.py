"""Phase 7 · 方式A：黑盒调用 —— 节点里手动 invoke 子agent。

验证点：
1. 父 state 没有 messages 字段也能跑（父子 state 完全隔离，翻译靠自己）
2. 父图 checkpointer 里【不会】出现子agent的中间态（黑盒的证据）
3. 子agent自主多步调工具（查公司→查薪资→综合）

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
from job_copilot.multi_agent import build_graph_a

DB = str(Path(__file__).parent.parent / "data" / "phase7_a.sqlite")


def main() -> None:
    db = Path(DB)
    if db.exists():
        db.unlink()

    job = next(j for j in ensure_mock_data() if j.job_id == "job-002")

    with SqliteSaver.from_conn_string(DB) as cp:
        graph = build_graph_a().compile(checkpointer=cp)
        result = graph.invoke(
            {"job": job, "resume_summary": "6年后端工程师，近一年做LLM客服agent(工具调用+评估体系)，熟悉LangChain/RAG",
             "research_report": ""},
            config={"configurable": {"thread_id": "p7a-1"}},
        )

    print("\n===== 方式A 调研报告 =====")
    print(result["research_report"][:800])

    # 验证点2：checkpoint 表里不应有子图命名空间（黑盒调用=子的状态不进父checkpoint）
    import sqlite3
    conn = sqlite3.connect(DB)
    nss = {r[0] for r in conn.execute("SELECT DISTINCT checkpoint_ns FROM checkpoints")}
    conn.close()
    print(f"\ncheckpoint_ns 集合: {nss}")
    print("（应只有空串 '' —— 证明子agent的中间态没进父图 checkpoint，黑盒成立）")


if __name__ == "__main__":
    main()
