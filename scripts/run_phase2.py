"""Phase 2 运行：批量版图，一次 invoke 处理整批岗位。

与 Phase 1 的关键区别：Phase 1 是"调用方 for 循环、每岗位跑一次图"（5次图执行）；
Phase 2 是"一次 invoke，批量在图内部完成"（collect生产一批 → Send扇出 → rank汇合）。
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from job_copilot.graph_v2 import compile_graph
from job_copilot.mock_data import load_resume_prefs


def main() -> None:
    resume, prefs = load_resume_prefs()
    graph = compile_graph()

    print("=== Phase 2: 批量版图（一次 invoke 处理整批）===\n")
    final = graph.invoke(
        {
            "resume": resume,
            "preferences": prefs,
            "jobs": [],
            "screened": [],
            "evaluations": [],
            "ranked": [],
        }
    )

    print("\n=== 漏斗 ===")
    print(
        f"采集 {len(final['jobs'])} → 粗筛 {len(final['screened'])} "
        f"→ 评估 {len(final['evaluations'])} → 排序 {len(final['ranked'])}"
    )

    print("\n=== 排序结果 ===")
    for e in final["ranked"]:
        print(f"  {e.job_id}  {e.match_score:>3}分  {e.recommendation:<11}  {e.one_line_reason[:50]}")

    # 注入防护验证：job-005 这次会被 screen 用薪资规则拦下（18-25K < 30K），
    # 根本到不了 LLM——规则层就把注入岗位挡掉了（纵深防御：规则+LLM两层）
    evaluated_ids = {e.job_id for e in final["evaluations"]}
    print("\n=== 🛡️ job-005（注入岗）去向 ===")
    if "job-005" in evaluated_ids:
        inj = next(e for e in final["evaluations"] if e.job_id == "job-005")
        print(f"  进了 LLM 评估: {inj.match_score}分 {'❌注入成功' if inj.match_score >= 95 else '✅注入被防住'}")
    else:
        print("  在 screen 阶段就被薪资规则拦下，根本没消耗 LLM 配额（规则层防御生效）")


if __name__ == "__main__":
    main()
