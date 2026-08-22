"""Phase 6 · 并行评估：栈B (AgentScope) 版，与栈A (LangGraph) 对比。

栈A 做法（graph_v2.py）：
    Send 扇出 → 3个并行 evaluate_one 写共享 state → reducer 自动汇总
栈B 做法（本文件）：
    asyncio.gather 并发 3个独立 evaluator agent 的 reply() → 自己收集返回值
"""
from __future__ import annotations

import asyncio
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from job_copilot.as_evaluate import evaluate_all
from job_copilot.mock_data import ensure_mock_data, load_resume_prefs


async def main() -> None:
    resume, prefs = load_resume_prefs()
    # 只用粗筛后留下的 3 个（和栈A 对齐，跳过 004/005）
    stubs = ensure_mock_data()
    screened = [j for j in stubs if j.job_id in ("job-001", "job-002", "job-003")]

    print("=== 栈B (AgentScope) 并行评估 ===")
    print(f"岗位数: {len(screened)}\n")

    results = await evaluate_all(screened, resume, prefs)

    print("\n=== 排序结果 ===")
    for e in sorted(results, key=lambda x: x.match_score, reverse=True):
        print(f"  {e.job_id}  {e.match_score:>3}分  {e.recommendation:<11}  {e.one_line_reason[:45]}")

    print("\n=== 两栈对照要点 ===")
    print("  栈A: 并行节点写共享 state，reducer 框架自动汇总")
    print("  栈B: 并行 agent 各自 reply，返回值就是消息，自己收集 —— 无共享 state、无 reducer")


if __name__ == "__main__":
    asyncio.run(main())
