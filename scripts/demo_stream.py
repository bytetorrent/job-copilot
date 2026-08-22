"""流式 + 异步演示：把评估图改成 async，用 astream 边跑边看。

不烧配额：用假模型（FakeMessagesListChatModel）演示 stream_mode 的三种模式。
（真实模型跑，配额恢复后把 get_llm() 换成真模型即可。）

对比 CoreCoder 手写的流式：那边要自己处理 chunk 拼接、tool_call 跨 chunk 组装；
LangGraph 的 astream 是框架帮你处理好了，你只需选 stream_mode。
"""
from __future__ import annotations

import asyncio
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.graph import END, START, StateGraph


# ---------- 异步版的状态和节点 ----------

class State(TypedDict):
    items: list[str]
    results: Annotated[list[str], operator.add]  # reducer 汇总并行结果


async def node_a(state: State) -> dict:
    await asyncio.sleep(0.1)  # 模拟耗时
    return {"results": [f"a处理了{len(state['items'])}项"]}


async def node_b(state: State) -> dict:
    await asyncio.sleep(0.15)
    return {"results": ["b也跑了"]}


async def finalize(state: State) -> dict:
    return {"results": [f"总计{len(state['results'])}条结果"]}


def build() -> StateGraph:
    g = StateGraph(State)
    g.add_node("a", node_a)
    g.add_node("b", node_b)
    g.add_node("finalize", finalize)
    g.add_edge(START, "a")
    g.add_edge(START, "b")   # a、b 并行
    g.add_edge("a", "finalize")
    g.add_edge("b", "finalize")
    g.add_edge("finalize", END)
    return g


async def demo_mode(graph, mode: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"stream_mode = {mode!r}")
    print("=" * 60)
    async for chunk in graph.astream({"items": ["x", "y"], "results": []}, stream_mode=mode):
        print(f"  chunk: {chunk}")


async def main() -> None:
    graph = build().compile()
    print("=== 异步图：a、b 并行，然后 finalize ===")

    # 三种模式对比
    await demo_mode(graph, "updates")
    await demo_mode(graph, "values")
    await demo_mode(graph, "debug")


if __name__ == "__main__":
    asyncio.run(main())
