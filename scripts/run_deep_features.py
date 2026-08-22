"""Phase 3.8b：深挖 deepagents 的内置特性——规划(todo) / 虚拟文件系统 / 子agent(task)。

这次给它一个"足够复杂、必须规划"的任务，逼它用上三件套：
  ① write_todos   内置规划工具：先立计划（第5轮：计划外部化）
  ② write_file    虚拟文件系统：把调研笔记写到"文件"，不占上下文（第3轮：offload）
  ③ task          子agent工具：派子agent深挖单个岗位（第6轮：上下文隔离）

观察点：轨迹里会出现 write_todos / write_file / task 三类调用，
且 state 里会多出 files / todos 等字段。
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from deepagents import create_deep_agent

from job_copilot.llm import get_llm
from job_copilot.tools import get_salary_benchmark, search_company

TASK = """你是资深求职顾问。请完成下面这个多步调研任务：

背景：候选人 = 6年后端工程师（Python/Java/微服务/Kafka），最近一年做 LLM 客服 agent（工具调用+评估体系+RAG）。
候选岗位有三个：
  1. job-001 高级后端工程师（Java）@ 某电商公司（北京，30-50K）
  2. job-002 AI Agent 开发工程师 @ 某 AI 创业公司（北京，35-55K）
  3. job-003 前端工程师（React）@ 某 SaaS 公司（上海，25-40K）

要求：
1. 先制定一个调研计划（用 todo 工具拆解步骤）。
2. 对岗位1和岗位2，分别派一个子agent去做深度调研（查公司背景+查薪资基准+结合简历给结论）。
   岗位3明显不匹配，不用深挖。
3. 把每个岗位的调研笔记写到文件系统（每岗一个 md 文件）。
4. 最后读回这些笔记文件，汇总输出一份对比报告，给出最终投递建议排序。
"""


def main() -> None:
    agent = create_deep_agent(
        model=get_llm(max_tokens=4096),
        tools=[search_company, get_salary_benchmark],
        name="job_research_agent",
    )

    print("=== 启动（观察：todo规划 / 文件写入 / task子agent）===\n")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": TASK}]},
        config={"recursion_limit": 60},
    )

    print("=== 轨迹：工具调用序列 ===\n")
    for msg in result["messages"]:
        for tc in getattr(msg, "tool_calls", None) or []:
            args_preview = str(tc["args"])[:120]
            print(f"🔧 {tc['name']}({args_preview})")

    # ⭐ deepagents 的 state 里除了 messages，还有 middleware 注入的字段
    print("\n=== state 里的额外字段（规划/文件系统的证据）===")
    for key in result:
        if key != "messages":
            print(f"\n[{key}]")
            val = result[key]
            print(str(val)[:1500])


if __name__ == "__main__":
    main()
