"""Phase 3 运行：完整 HITL 流程 —— 跑到中断 → 模拟人审批 → resume 恢复。

这是本 Phase 的机制核心：一次"求职会话"被 interrupt 切成两段调用，
中间进程甚至可以退出，靠 checkpointer + thread_id 续上（第10/17/23轮）。
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from langgraph.types import Command

from job_copilot.graph_v3 import compile_graph
from job_copilot.mock_data import load_resume_prefs


def main() -> None:
    resume, prefs = load_resume_prefs()
    graph = compile_graph()  # 已带 checkpointer

    # ⭐ 契约2：带 checkpointer 必须给 thread_id（这次求职会话的存档位）
    config = {"configurable": {"thread_id": "session-001"}}

    print("=== 第一段：跑到 human_review 中断 ===\n")
    # ⭐ 契约5：invoke 遇到 interrupt 会【返回】（不阻塞），返回值里带 __interrupt__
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
        print("（没有触发中断——可能没有值得起草的岗位）")
        return

    # 图暂停了。拿到 interrupt 抛出的数据，展示给"人"看
    intr = result["__interrupt__"][0]
    payload = intr.value
    print(f"\n⏸ 图已暂停在 human_review。{payload['message']}\n")
    for d in payload["drafts"]:
        print(f"--- {d['job_id']} ---")
        print(f"  打招呼语: {d['greeting']}")
        print(f"  简历要点: {d['resume_talking_points']}")
        print()

    # ---- 模拟"人"的审批（真实场景这里是 Web 按钮/CLI 输入）----
    # 这里演示：全部 approve。你也可以改成 {"job-001": "approve", "job-002": "reject"}
    human_decision = "approve"
    print(f">>> 模拟人工决定: {human_decision}\n")

    print("=== 第二段：Command(resume=...) 恢复，跑完 finalize ===\n")
    # ⭐ 契约4：用 Command(resume=值) 恢复，同一个 thread_id
    final = graph.invoke(Command(resume=human_decision), config=config)

    print("\n=== 最终结果 ===")
    print(f"批准可发送的岗位: {final.get('approved_job_ids')}")


if __name__ == "__main__":
    main()
