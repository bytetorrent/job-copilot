"""Phase 8：MCP 集成 —— 端到端两轮测试（改自 run_phase5.py）。

与 Phase 5 的唯一区别：数据流经过 MCP（stdio 子进程），图的逻辑不变。
预期输出与 Phase 5 一致：
  第1轮：5 岗位 → 粗筛3 → 评估3 → draft → human_review 暂停
    → 模拟审批（故意拒绝 job-001，制造"某电商公司"负面信号）→ finalize 经 MCP 记录
  第2轮：6 岗位（多 job-006，同公司）→ job-001~003 缓存命中 → job-006 正常评估
    （prompt 里带"该公司你拒绝过"的 MCP 偏好信号）→ 全部批准

【运行方式】uv run python scripts/run_phase8.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command

from job_copilot.graph_v5 import build_graph
from job_copilot.mcp_client import JobCopilotMCP
from job_copilot.mock_data import load_resume_prefs

CKPT_DB = str(Path(__file__).parent.parent / "data" / "phase8_checkpoints.sqlite")
STORE_DB = str(Path(__file__).parent.parent / "data" / "phase8_store.sqlite")
USER_ID = "demo-user"

ROUND1_JOB_IDS = ["job-001", "job-002", "job-003", "job-004", "job-005"]
ROUND2_JOB_IDS = ["job-001", "job-002", "job-003", "job-004", "job-005", "job-006"]


def _fresh(path: str) -> None:
    p = Path(path)
    if p.exists():
        p.unlink()
    for suffix in ("-shm", "-wal"):
        extra = Path(path + suffix)
        if extra.exists():
            extra.unlink()


async def _run_one_round(graph, mcp_client, thread_id, job_ids, resume, prefs, decide_fn, label):
    config = {"configurable": {"thread_id": thread_id, "mcp_client": mcp_client}}
    print(f"\n{'=' * 60}\n{label}\n{'=' * 60}")

    result = await graph.ainvoke(
        {
            "user_id": USER_ID,
            "resume": resume,
            "preferences": prefs,
            "job_ids": job_ids,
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
        print("（没有值得起草的岗位，本轮没有触发 human_review）")
        return

    payload = result["__interrupt__"][0].value
    print(f"\n⏸ 已暂停：{payload['message']}")
    for d in payload["drafts"]:
        print(f"  - {d['job_id']}: {d['greeting'][:50]}...")

    decisions = decide_fn(payload["drafts"])
    print(f"\n👤 人工审批：{decisions}")

    result = await graph.ainvoke(
        Command(resume=decisions),  # 契约：resume 值就是 decisions 本身，不要再包一层
        config=config,
    )
    print(f"\n✅ {label} 完成，批准: {result.get('approved_job_ids')}")


async def main():
    print("=" * 60)
    print("Phase 8: MCP 集成端到端测试")
    print("=" * 60)

    print("\n[准备] 清除旧数据库...")
    _fresh(CKPT_DB)
    _fresh(STORE_DB)

    print("[准备] 创建 MCP client（拉起两个 stdio server）...")
    mcp_client = JobCopilotMCP()
    print(f"✅ 工具清单: {await mcp_client.tool_names()}")

    print("[准备] 编译图（checkpointer + store）...")
    # 契约（Phase 3.5 老坑）：from_conn_string 返回 context manager，必须 with/as 打开；
    # 且 async 图要用 AsyncSqliteSaver（ainvoke 下同步 Saver 不可用）
    async with AsyncSqliteSaver.from_conn_string(CKPT_DB) as checkpointer:
        import sqlite3
        store_conn = sqlite3.connect(STORE_DB, check_same_thread=False, isolation_level=None)
        store = SqliteStore(store_conn)
        store.setup()
        graph = build_graph().compile(checkpointer=checkpointer, store=store)
        print("✅ 图已编译")

        resume, prefs = load_resume_prefs()

        # 第1轮：故意拒绝 job-001（制造"某电商公司"负面偏好信号）
        def decide_round1(drafts):
            return {
                d["job_id"]: ("reject" if d["job_id"] == "job-001" else "approve")
                for d in drafts
            }

        await _run_one_round(
            graph, mcp_client, "phase8-r1", ROUND1_JOB_IDS, resume, prefs,
            decide_round1, "第1轮：5 个岗位，故意拒绝 job-001",
        )

        # 第2轮：多了同公司的 job-006，观察缓存命中 + 偏好信号
        def decide_round2(drafts):
            return {d["job_id"]: "approve" for d in drafts}

        await _run_one_round(
            graph, mcp_client, "phase8-r2", ROUND2_JOB_IDS, resume, prefs,
            decide_round2, "第2轮：6 个岗位（新增 job-006），全部批准",
        )

    print("\n" + "=" * 60)
    print("✅ Phase 8 端到端测试完成")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
