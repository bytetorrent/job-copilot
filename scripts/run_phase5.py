"""Phase 5：长期记忆闭环 + 评估缓存 —— 端到端跑两轮，观察"学习"效果。

流程：
  第1轮（job-001~005，5个岗位）：跑到 human_review 暂停 → 模拟人工审批
    （故意拒绝 job-001，即便匹配分不低——制造一条"某电商公司"的负面偏好信号）
    → resume → finalize 把决定沉淀进 Store。
  第2轮（job-001~006，多了 job-006——同一家"某电商公司"发的新岗位）：
    → job-001~005 应该命中评估缓存（简历+JD都没变），不再调 LLM
    → job-006 是新岗位，会调 LLM，但 prompt 里会带上"这家公司你拒绝过"的历史信号
    → 观察模型怎么处理这条"仅供参考"的信号（不是硬性拒绝，而是列进评估依据）

跑之前建议先看 src/job_copilot/graph_v4.py 顶部的契约说明。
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
from langgraph.store.sqlite import SqliteStore

from job_copilot.graph_v4 import build_graph
from job_copilot.mock_data import load_resume_prefs
from langgraph.types import Command

CKPT_DB = str(Path(__file__).parent.parent / "data" / "phase5_checkpoints.sqlite")
STORE_DB = str(Path(__file__).parent.parent / "data" / "phase5_store.sqlite")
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


def _run_one_round(graph, thread_id: str, job_ids: list[str], resume, prefs, decide_fn, label: str) -> None:
    config = {"configurable": {"thread_id": thread_id}}
    print(f"\n{'=' * 60}\n{label}\n{'=' * 60}")

    result = graph.invoke(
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
    drafts = payload["drafts"]
    for d in drafts:
        print(f"  --- {d['job_id']} ---\n  {d['greeting']}")

    decisions = decide_fn(drafts)
    print(f"\n[人工审批] 模拟决定: {decisions}")

    final_result = graph.invoke(Command(resume=decisions), config=config)
    print(f"[人工审批] 恢复完成，approved_job_ids = {final_result.get('approved_job_ids')}")


def main() -> None:
    _fresh(CKPT_DB)
    _fresh(STORE_DB)

    resume, prefs = load_resume_prefs()

    with SqliteSaver.from_conn_string(CKPT_DB) as cp, SqliteStore.from_conn_string(STORE_DB) as store:
        store.setup()
        graph = build_graph().compile(checkpointer=cp, store=store)

        # ---- 第1轮：5个岗位，故意拒绝 job-001（哪怕分数不低），制造公司维度的负面信号 ----
        def decide_round1(drafts):
            return {d["job_id"]: ("reject" if d["job_id"] == "job-001" else "approve") for d in drafts}

        _run_one_round(
            graph, "phase5-round1", ROUND1_JOB_IDS, resume, prefs, decide_round1,
            "第1轮：5个岗位（原始mock集），故意拒绝 job-001（某电商公司）",
        )

        # ---- 第2轮：多了 job-006（同一家"某电商公司"），观察缓存命中 + 历史信号注入 ----
        def decide_round2(drafts):
            return {d["job_id"]: "approve" for d in drafts}  # 这轮全部批准，不影响观察重点

        _run_one_round(
            graph, "phase5-round2", ROUND2_JOB_IDS, resume, prefs, decide_round2,
            "第2轮：6个岗位（多了同公司的 job-006），观察缓存 + 偏好信号注入",
        )

    print("\n" + "=" * 60)
    print("看日志重点核对两件事：")
    print("  1. 第2轮里 job-001~005 是否打印'💾缓存命中，跳过 LLM'（成本优化生效）")
    print("  2. job-006 的评估 prompt 是否带着'某电商公司：历史上拒绝过...'这条信号")
    print(f"  （Store 文件在 {STORE_DB}，可以用 scripts/inspect_state.py 同款思路自己查表验证）")


if __name__ == "__main__":
    main()
