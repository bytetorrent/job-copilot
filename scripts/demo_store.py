"""Store 长期记忆演示（不接图，先纯手动操作看清 put/get/search 行为）。

对比 checkpointer（Phase 3/3.5 学过）：
- checkpointer：thread_id 维度，框架自动每步存，管"这次跑到哪"
- Store：namespace+key 维度，你手动 put/get，管"关于这个用户的事实"（跨会话）

namespace 是 tuple（层级组织），value 是 dict。
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from langgraph.store.memory import InMemoryStore


def main() -> None:
    store = InMemoryStore()

    print("=== ① put：存记忆（namespace 层级 + key + dict 值）===")
    # 用 namespace 表示"哪个用户的哪类记忆"
    store.put(("memories", "user-001"), "preference_city", {"value": "杭州"})
    store.put(("memories", "user-001"), "preference_salary", {"value": 30})
    store.put(("memories", "user-001"), "rejected_company", {"value": "某外包公司"})
    store.put(("memories", "user-002"), "preference_city", {"value": "北京"})  # 另一个用户
    print("   存了 4 条\n")

    print("=== ② get：按 (namespace, key) 精确取 ===")
    item = store.get(("memories", "user-001"), "preference_city")
    print(f"   get((memories, user-001), preference_city) → {item.value}\n")

    print("=== ③ search：按 namespace 前缀取一组 ===")
    results = store.search(("memories", "user-001"))
    print(f"   search((memories, user-001)) 共 {len(results)} 条：")
    for r in results:
        print(f"     key={r.key!r}  value={r.value}\n")

    print("=== ④ list_namespaces：看有哪些命名空间 ===")
    nss = store.list_namespaces()
    print(f"   {nss}\n")

    print("=== ⑤ 覆盖写：同 key 再 put 会更新（对应第12轮'协调更新而非追加'）===")
    store.put(("memories", "user-001"), "preference_city", {"value": "上海"})  # 换城市
    item = store.get(("memories", "user-001"), "preference_city")
    print(f"   再 get → {item.value}（旧值被覆盖，不是并存）")


if __name__ == "__main__":
    main()
