"""Phase 7 · 方式C：agent-as-tool —— supervisor 模型自己决定何时调子agent。

验证点：
1. 契约4：调不调 deep_research_tool 由 supervisor 的模型运行时决定（非结构预定）
2. 契约5：agent 循环必须设 recursion_limit（防失控，第十四节通用知识的实战使用）
3. 对照实验：给一个明显不匹配的岗位（job-003 前端岗），supervisor 应该【不调】工具直接给结论
   —— 这才是"模型决定"的证据：同样的结构，不同的行为

成本：runs x2（值得调研的 job-002 + 不值的 job-003），每轮 supervisor 1-3 次调用 + 子agent 5-8 次。
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage

from job_copilot.mock_data import ensure_mock_data
from job_copilot.multi_agent import build_supervisor, last_ai_text

RESUME_SUMMARY = "6年后端工程师，近一年做LLM客服agent(工具调用+评估体系)，熟悉LangChain/RAG"


def run_one(supervisor, job, recursion_limit: int = 15) -> None:
    print(f"\n{'=' * 56}\nsupervisor 收到岗位: {job.job_id} {job.title} @ {job.company}\n{'=' * 56}")
    task = (
        f"候选人概况: {RESUME_SUMMARY}\n"
        f"岗位: {job.job_id} | {job.title} @ {job.company} | {job.city} | {job.salary}\n"
        f"（如需调用 deep_research_tool，job_id/title/company/city/salary 用以上值，"
        f"resume_summary 用候选人概况。）"
    )
    result = supervisor.invoke(
        {"messages": [HumanMessage(content=task)]},
        config={"recursion_limit": recursion_limit},  # ⭐ 契约5
    )
    print("\n--- supervisor 最终建议 ---")
    print(last_ai_text(result["messages"])[:600])


def main() -> None:
    jobs = {j.job_id: j for j in ensure_mock_data()}
    supervisor = build_supervisor()

    # 对照组1：强匹配岗位 → 预期 supervisor 会调 deep_research_tool
    run_one(supervisor, jobs["job-002"])
    # 对照组2：明显不匹配（前端岗 vs 后端候选人）→ 预期 supervisor 不调工具直接结论
    run_one(supervisor, jobs["job-003"])


if __name__ == "__main__":
    main()
