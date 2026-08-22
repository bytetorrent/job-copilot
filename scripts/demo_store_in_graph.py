"""Store 接进图：跨会话长期记忆（第12轮落地）。

场景（贴近 JobCopilot）：
- 用户第一次求职时，agent 学到"用户拒绝过外包岗"、"偏好杭州"，
  把这些写进 Store（长期记忆）。
- 第二次求职（新会话、新 thread_id），agent 从 Store 读出这些偏好，
  直接用于初筛，不用用户再讲一遍。

关键契约：
1. compile(store=store) 传入
2. 节点签名 (state, config, *, store) —— store 由框架自动注入
3. checkpointer 管"这次跑到哪"(thread_id)，Store 管"用户的事实"(namespace)——
   两者正交，可以同时用
"""
from __future__ import annotations

import sys
from typing import TypedDict

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore


class State(TypedDict):
    user_id: str
    city_pref: str      # 当前使用的城市偏好
    exclude: str        # 当前使用的排除项
    learned: str        # 本次会话学到的新事实


NAMESPACE = ("memories",)  # 第一层 namespace，具体用户作为第二层


def load_memory(state: State, config, *, store) -> dict:
    # ⚠️ 坑：store 参数【不能加类型注解】！加了 `store: InMemoryStore` 会导致
    # LangGraph 不注入它（框架把带注解的参数当成你自己的普通参数），报缺参。
    # 运行时依赖注入(state/config/store/writer)的参数，一律不加注解。
    """会话开始：从 Store 读出这个用户的历史偏好（长期记忆）。"""
    user = state["user_id"]
    ns = NAMESPACE + (user,)

    city = store.get(ns, "pref_city")
    exclude = store.get(ns, "exclude")

    if city is None:
        print(f"[load] {user} 是第一次来，无历史记忆，用默认偏好")
        return {"city_pref": "北京", "exclude": ""}
    else:
        print(f"[load] {user} 的历史记忆：城市={city.value['value']}，排除={exclude.value['value']}")
        return {"city_pref": city.value["value"], "exclude": exclude.value["value"]}


def simulate_learn(state: State) -> dict:
    """模拟本次会话中学到的新事实（真实场景是 draft/finalize 的产出）。"""
    print(f"[learn] 本次会话：用户偏好从 {state['city_pref']} 改为杭州，并拒绝外包")
    return {"learned": "城市改为杭州，拒绝外包"}


def save_memory(state: State, config, *, store) -> dict:
    """会话结束：把新学到的偏好写回 Store（长期记忆，下次会话可用）。"""
    user = state["user_id"]
    ns = NAMESPACE + (user,)

    # ⭐ 覆盖写：同 key 再 put 会更新，不是追加（第12轮"协调更新而非追加"）
    store.put(ns, "pref_city", {"value": "杭州"})
    store.put(ns, "exclude", {"value": "外包"})
    print(f"[save] 已把 {user} 的新偏好写进 Store（跨会话可读）\n")
    return {}


def build() -> StateGraph:
    g = StateGraph(State)
    g.add_node("load", load_memory)
    g.add_node("learn", simulate_learn)
    g.add_node("save", save_memory)
    g.add_edge(START, "load")
    g.add_edge("load", "learn")
    g.add_edge("learn", "save")
    g.add_edge("save", END)
    return g


def main() -> None:
    store = InMemoryStore()  # ⭐ 同一个 store 跨两次"会话"共享
    graph = build().compile(store=store)

    print("=== 第 1 次会话（thread_id=session-1）===")
    graph.invoke({"user_id": "user-001"}, config={"configurable": {"thread_id": "session-1"}})

    print("=== 第 2 次会话（thread_id=session-2，全新会话）===")
    graph.invoke({"user_id": "user-001"}, config={"configurable": {"thread_id": "session-2"}})

    print("=== 对照：不同用户（user-002）第 1 次 ===")
    graph.invoke({"user_id": "user-002"}, config={"configurable": {"thread_id": "session-3"}})

    print("\n结论：")
    print("  第1次会话把偏好写进 Store → 第2次会话（新thread_id）读到了 → 跨会话记忆生效")
    print("  checkpointer 区分'会话'，Store 区分'用户'——两者正交，各管一维")


if __name__ == "__main__":
    main()
