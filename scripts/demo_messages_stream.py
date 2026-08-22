"""messages 模式：token 级流式（打字机效果）。真实 LLM。

契约：
1. 吐的是 (token, metadata) 元组，不是 dict
2. 节点内部必须用 llm.astream()（流式调用），LangGraph 才能捕获 token
3. 它是单次 LLM 调用内部的 token 流，和并行无关

对比 CoreCoder：那里手写流式要自己处理 chunk 拼接 + on_token 回调；
这里是 LangGraph 的 messages 模式，一个参数搞定。
"""
from __future__ import annotations

import asyncio
import sys
from typing import TypedDict

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from langgraph.graph import END, START, StateGraph

from job_copilot.llm import get_llm


class State(TypedDict):
    answer: str


async def say(state: State) -> dict:
    """节点内部【流式】调用 LLM，把 token 拼成完整答案。"""
    llm = get_llm(max_tokens=100)
    full = ""
    # ⭐ 关键：这里必须用 astream（流式），messages 模式才能捕获 token
    async for chunk in llm.astream("用30字介绍你自己，不要思考，直接答"):
        full += chunk.content
    return {"answer": full}


async def main() -> None:
    g = StateGraph(State)
    g.add_node("say", say)
    g.add_edge(START, "say")
    g.add_edge("say", END)
    graph = g.compile()

    print("=== stream_mode='messages'：token 逐个流出来 ===\n")
    async for token, meta in graph.astream({"answer": ""}, stream_mode="messages"):
        # token 是 AIMessageChunk，meta 是 LangGraph 的元信息
        text = token.content
        if text:
            print(f"  {text!r}", end="", flush=True)  # 不换行，模拟打字机
    print("\n\n=== 流式结束 ===\n")

    # 对比：最后完整的 answer
    final = await graph.ainvoke({"answer": ""})
    print(f"最终 answer: {final['answer']}")


if __name__ == "__main__":
    asyncio.run(main())
