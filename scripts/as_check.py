"""Phase 6 · 第一步：验证 AgentScope 接通 Kimi + 结构化输出。

对比栈A：
- 栈A: llm.with_structured_output(JobEval).invoke(prompt)
- 栈B: agent.reply(msg, structured_schema=JobEval)  ← 原生支持 pydantic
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

from agentscope.agent import Agent
from agentscope.message import TextBlock, UserMsg

from job_copilot.as_llm import get_as_model, text_of


async def main() -> None:
    print("=== ① 基础对话（thinking 已关）===")
    agent = Agent(
        name="tester",
        system_prompt="你是一个简洁的助手，回答不超过20个字。",
        model=get_as_model(max_tokens=256),
    )
    reply = await agent.reply(
        UserMsg(name="user", content=[TextBlock(type="text", text="用一句话说你是谁")])
    )
    print("回复:", text_of(reply))
    print("usage:", reply.usage)
    print("block 类型:", [getattr(b, "type", "?") for b in reply.content])
    print()

    print("=== ② 结构化输出（原生 pydantic schema）===")
    from job_copilot.models import JobEval

    agent2 = Agent(
        name="scorer",
        system_prompt="你是求职匹配评估师，客观打分。",
        model=get_as_model(max_tokens=1024),
    )
    reply2 = await agent2.reply(
        UserMsg(
            name="user",
            content=[TextBlock(type="text", text="候选人会Python和LangChain，岗位要AI Agent工程师要求Python+LangChain。job_id填test-1")],
        ),
        structured_schema=JobEval,  # ⭐ 栈B 的结构化输出方式
    )
    print("structured_output:", reply2.structured_output)


if __name__ == "__main__":
    asyncio.run(main())
