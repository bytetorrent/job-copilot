"""Phase 3.7b · 给 v3 HITL 流程接 Langfuse，并打标签区分 v2。

看点（去网页重点观察）：
- v3 的 trace 会多出 draft / human_review / finalize 节点
- interrupt 的两段调用（start 到中断 + resume 恢复）在 trace 里怎么呈现
- 用 tags=["v3-hitl"] 和 session 区分，方便和 v2 那条 trace 对照
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from job_copilot.graph_v3 import build_graph
from job_copilot.mock_data import load_resume_prefs


def main() -> None:
    resume, prefs = load_resume_prefs()
    graph = build_graph().compile(checkpointer=InMemorySaver())
    handler = CallbackHandler()

    # ⭐ 打标签区分 v3，挂 session 聚合；thread_id 用于 LangGraph 恢复（与 langfuse session 是两回事）
    base_config = {
        "callbacks": [handler],
        "configurable": {"thread_id": "session-001"},
        "metadata": {"langfuse_session_id": "job-hunt-001", "langfuse_tags": ["v3-hitl"]},
    }

    print("=== 第一段：跑到 human_review 中断 ===\n")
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
        config=base_config,
    )

    if "__interrupt__" not in result:
        print("（没有触发中断）")
        get_client().flush()
        return

    payload = result["__interrupt__"][0].value
    print(f"\n⏸ 已暂停：{payload['message']}")
    for d in payload["drafts"]:
        print(f"  {d['job_id']}: {d['greeting'][:40]}...")

    print("\n>>> 模拟人工决定: approve\n")
    print("=== 第二段：Command(resume) 恢复，跑完 finalize ===\n")
    final = graph.invoke(Command(resume="approve"), config=base_config)

    print(f"\n批准可发送的岗位: {final.get('approved_job_ids')}")

    get_client().flush()
    print("\n✅ trace 已上报（tags=v3-hitl, session=job-hunt-001）。去网页对照 v2 那条看差异。")


if __name__ == "__main__":
    main()
