"""P1 补漏验证实验：durability 模式 / CachePolicy 节点缓存 / schema 演进 / input-output schema。

不写进正式文档前，先用这个脚本验证四个 API 的真实行为（全部零 LLM 调用）。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import TypedDict

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt


def section(t: str) -> None:
    print(f"\n{'=' * 56}\n{t}\n{'=' * 56}")


# ---------- 实验1：durability 三种模式 ----------

def exp_durability() -> None:
    section("实验1：durability='sync'/'async'/'exit' 的差异")

    class S(TypedDict):
        x: int

    def step1(state: S) -> dict:
        return {"x": state["x"] + 1}

    def step2(state: S) -> dict:
        return {"x": state["x"] + 10}

    g = StateGraph(S)
    g.add_node("step1", step1)
    g.add_node("step2", step2)
    g.add_edge(START, "step1")
    g.add_edge("step1", "step2")
    g.add_edge("step2", END)

    for mode in ("sync", "async", "exit"):
        cp = InMemorySaver()
        graph = g.compile(checkpointer=cp)
        cfg = {"configurable": {"thread_id": f"t-{mode}"}}
        result = graph.invoke({"x": 0}, config=cfg, durability=mode)
        # 数一下这次运行写了几个 checkpoint（观察持久化频率差异）
        n = len(list(cp.list(cfg)))
        print(f"  durability={mode!r:8} → result={result}  checkpoint数={n}")

    print("  观察：sync=每步都等写完；async=写了但不等(性能);exit=只在结束时写(最少持久化)")


# ---------- 实验2：CachePolicy 节点级缓存 ----------

def exp_cache_policy() -> None:
    section("实验2：CachePolicy —— 同样的输入第二次跑，节点还执行吗")

    from langgraph.cache.memory import InMemoryCache
    from langgraph.types import CachePolicy

    calls = {"n": 0}

    class S(TypedDict):
        q: str
        ans: str

    def expensive(state: S) -> dict:
        calls["n"] += 1
        print(f"    [expensive] 真的执行了（第{calls['n']}次） q={state['q']!r}")
        return {"ans": f"answer-to-{state['q']}"}

    g = StateGraph(S)
    # ⭐ 契约：add_node 挂 cache_policy + compile 传 cache 实例，两个缺一不可
    g.add_node("expensive", expensive, cache_policy=CachePolicy())
    g.add_edge(START, "expensive")
    g.add_edge("expensive", END)

    graph = g.compile(cache=InMemoryCache())

    print("  第1次 invoke(q='A'):")
    graph.invoke({"q": "A", "ans": ""})
    print("  第2次 invoke(q='A') 同样输入:")
    r = graph.invoke({"q": "A", "ans": ""})
    print(f"    → 结果={r}  节点实际执行次数={calls['n']}  (应为1=第二次走了缓存)")
    print("  第3次 invoke(q='B') 换输入:")
    graph.invoke({"q": "B", "ans": ""})
    print(f"    → 节点实际执行次数={calls['n']}  (应为2=输入变了缓存失效)")


# ---------- 实验3：state schema 演进 ----------

def exp_schema_evolution() -> None:
    section("实验3：老 checkpoint + 新 schema（加了字段），还能恢复吗")

    cp = InMemorySaver()

    class S1(TypedDict):
        x: int

    def node_v1(state: S1) -> dict:
        d = interrupt({"msg": "v1 暂停"})
        return {"x": state["x"] + 100}

    g1 = StateGraph(S1)
    g1.add_node("n", node_v1)
    g1.add_edge(START, "n")
    g1.add_edge("n", END)

    graph1 = g1.compile(checkpointer=cp)
    cfg = {"configurable": {"thread_id": "evo-1"}}
    graph1.invoke({"x": 1}, config=cfg)
    print("  v1 图跑到 interrupt，checkpoint 已落（state 只有字段 x）")

    # v2：加了字段 y，编译新图，用同一个 thread_id 恢复
    class S2(TypedDict):
        x: int
        y: str

    def node_v2(state: S2) -> dict:
        d = interrupt({"msg": "v2 暂停"})
        return {"x": state["x"] + 100, "y": "new-field"}

    g2 = StateGraph(S2)
    g2.add_node("n", node_v2)
    g2.add_edge(START, "n")
    g2.add_edge("n", END)

    graph2 = g2.compile(checkpointer=cp)
    state = graph2.get_state(cfg)
    print(f"  v2 图读老 checkpoint：values={state.values}  next={state.next}")
    r = graph2.invoke(Command(resume="ok"), config=cfg)
    print(f"  v2 resume 结果: {r}")
    print("  观察：加字段=向后兼容（老checkpoint没有y，恢复后节点自己写y）")
    print("  真正危险的是【删字段/改字段类型】——老checkpoint里有、新schema不要的数据")


# ---------- 实验4：input/output schema 分离 ----------

def exp_input_output_schema() -> None:
    section("实验4：input_schema / output_schema —— 内外 state 分离")

    class FullState(TypedDict):
        question: str      # 外部给
        secret_scratch: str  # 内部中间态，不想让外部看到
        answer: str        # 外部要

    class InputSchema(TypedDict):
        question: str

    class OutputSchema(TypedDict):
        answer: str

    def think(state: FullState) -> dict:
        return {"secret_scratch": f"内部推理:{state['question']}的中间步骤",
                "answer": f"答案是42(针对:{state['question']})"}

    g = StateGraph(FullState, input_schema=InputSchema, output_schema=OutputSchema)
    g.add_node("think", think)
    g.add_edge(START, "think")
    g.add_edge("think", END)

    r = g.compile().invoke({"question": "生命宇宙?", "secret_scratch": "外部想注入?", "answer": ""})
    print(f"  invoke 返回值: {r}")
    print("  观察：① 外部多传的 secret_scratch 被 input_schema 过滤")
    print("        ② 返回值只有 answer，内部 secret_scratch 不外泄")


exp_durability()
exp_cache_policy()
exp_schema_evolution()
exp_input_output_schema()

print("\n✅ 四个实验跑完")
