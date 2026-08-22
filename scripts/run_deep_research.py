"""Phase 3.8：跑深度调研 agent，观察它【自主多步】工作的轨迹。

看点：不像 evaluate_one 一步出结果，深度 agent 会：
  规划 → 调 search_company → 看结果 → 调 get_salary_benchmark → 看结果 → 综合
你能在打印的消息流里看到它一步步"想 → 调工具 → 看返回 → 再想"（第2轮 agent loop 的活样子）。
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from job_copilot.deep_agent import build_deep_research_agent
from job_copilot.mock_data import load_resume_prefs


def main() -> None:
    resume, _ = load_resume_prefs()
    agent = build_deep_research_agent()

    # 选 job-002（AI Agent 岗，最值得深挖）做深度调研
    task = f"""请对以下岗位做深度尽调：
岗位：AI Agent 开发工程师 @ 某 AI 创业公司（北京，35-55K·14薪）
岗位方向关键词：AI Agent

候选人简历：
- {resume.current_role}，{resume.years_experience}年经验
- 技能：{', '.join(resume.skills)}
- 亮点：{'; '.join(resume.highlights)}
"""

    print("=== 深度调研 agent 启动（观察它的多步轨迹）===\n")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": task}]},
        config={"recursion_limit": 30},  # 防止自主 agent 无限循环（第2轮：max iterations）
    )

    # 打印完整消息流：能看到 每一次"AI思考/调工具"和"工具返回"
    print("=== 完整轨迹（消息流）===\n")
    for msg in result["messages"]:
        role = type(msg).__name__
        # 工具调用
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            for tc in tool_calls:
                print(f"🔧 [调用工具] {tc['name']}({tc['args']})")
        content = msg.content
        if isinstance(content, list):
            content = " ".join(str(c.get("text", c)) for c in content if isinstance(c, dict))
        if content and str(content).strip():
            tag = {"HumanMessage": "👤用户", "AiMessage": "🤖AI", "AIMessage": "🤖AI",
                   "ToolMessage": "📊工具返回"}.get(role, role)
            print(f"{tag}: {str(content)[:400]}")
        print()


if __name__ == "__main__":
    main()
