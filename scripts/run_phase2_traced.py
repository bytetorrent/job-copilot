"""Phase 3.7 · 给 v2 批量图接 Langfuse 可观测。

契约：
- CallbackHandler 从环境变量读 key（.env 里的 LANGFUSE_*）
- 挂载方式：invoke 时 config={"callbacks": [handler]}（旁路观测，不改执行）
- Langfuse 是批量异步上报，结束前要 flush() 确保 trace 都发出去

跑完去 https://cloud.langfuse.com 看：整个图的 trace 树、每次 LLM 调用的
prompt/返回、token、成本、耗时。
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

from job_copilot.graph_v2 import compile_graph
from job_copilot.mock_data import load_resume_prefs


def main() -> None:
    resume, prefs = load_resume_prefs()
    graph = compile_graph()

    # ⭐ 契约：CallbackHandler 挂到 config.callbacks 上
    handler = CallbackHandler()

    print("=== 运行 v2 图（带 Langfuse trace）===\n")
    final = graph.invoke(
        {
            "resume": resume,
            "preferences": prefs,
            "jobs": [],
            "screened": [],
            "evaluations": [],
            "ranked": [],
        },
        config={"callbacks": [handler]},
    )

    print("\n=== 排序结果 ===")
    for e in final["ranked"]:
        print(f"  {e.job_id}  {e.match_score:>3}分  {e.recommendation}")

    # ⭐ 契约：flush 确保所有 trace 发送到 Langfuse（批量异步）
    get_client().flush()
    print("\n✅ trace 已上报。去 https://cloud.langfuse.com 查看这次运行的完整轨迹。")


if __name__ == "__main__":
    main()
