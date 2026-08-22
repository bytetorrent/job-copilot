"""RetryPolicy 演示：节点失败自动重试（不烧配额，用会失败几次的假节点）。

对应 CoreCoder 学过的"重试要分类"（第3篇 llm-and-cost）：
- 瞬时错误(429/超时/连接) → 该重试
- 确定性错误(4xx/参数错) → 不该重试，重试无意义

RetryPolicy.retry_on 就是这个分类逻辑的框架化实现。
"""
from __future__ import annotations

import sys
from typing import TypedDict

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy


class State(TypedDict):
    attempts: int
    result: str


class TransientError(Exception):
    """模拟"瞬时错误"（比如网络超时）—— 该重试。"""


class FatalError(Exception):
    """模拟"确定性错误"（比如参数错）—— 不该重试。"""


_call_count = {"n": 0}


def flaky_node(state: State) -> dict:
    """前 2 次失败，第 3 次成功（模拟真实网络的间歇性问题）。"""
    _call_count["n"] += 1
    n = _call_count["n"]
    print(f"  [flaky_node] 第 {n} 次尝试...")
    if n < 3:
        raise TransientError(f"模拟第{n}次失败（瞬时错误）")
    return {"attempts": n, "result": "成功"}


def build() -> StateGraph:
    g = StateGraph(State)
    g.add_node(
        "flaky",
        flaky_node,
        retry_policy=RetryPolicy(
            max_attempts=5,
            initial_interval=0.1,   # 首次间隔 0.1s（演示用，生产会更长）
            backoff_factor=2.0,     # 指数退避：0.1 → 0.2 → 0.4 ...
            retry_on=TransientError,  # ⭐ 只重试这个异常类型，FatalError 不重试
        ),
    )
    g.add_edge(START, "flaky")
    g.add_edge("flaky", END)
    return g


def main() -> None:
    graph = build().compile()
    print("=== 节点会失败 2 次，第 3 次成功，观察是否自动重试 ===\n")
    result = graph.invoke({"attempts": 0, "result": ""})
    print(f"\n最终结果: {result}")
    print(f"（如果看到 3 次 [flaky_node] 尝试 + 最终成功，说明重试生效）")


if __name__ == "__main__":
    main()
