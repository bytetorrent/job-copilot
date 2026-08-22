"""Store 高级能力：filter 结构化过滤 + TTL 遗忘（纯本地，不烧配额）。

对应第12轮"长期记忆"的完整落地：
- filter = 精确检索（结构化过滤，按 value 里的字段匹配）
- query  = 语义检索（需要 embedding，见文末说明，这里不真跑）
- TTL    = 遗忘（过期记忆自动清理，第12轮"遗忘是特性"）
"""
from __future__ import annotations

import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from langgraph.store.memory import InMemoryStore
from langgraph.store.base import TTLConfig


def demo_filter() -> None:
    """① filter：结构化精确过滤（不需要 embedding，不烧钱）。"""
    print("=== ① filter 结构化过滤 ===\n")
    store = InMemoryStore()

    # 存不同"类型"的记忆，用 value 里的字段做分类
    store.put(("memories", "u1"), "m1", {"type": "preference", "text": "喜欢杭州", "priority": "high"})
    store.put(("memories", "u1"), "m2", {"type": "preference", "text": "拒绝外包", "priority": "low"})
    store.put(("memories", "u1"), "m3", {"type": "event", "text": "投递过某电商公司", "priority": "low"})
    store.put(("memories", "u1"), "m4", {"type": "event", "text": "面试过某AI公司", "priority": "high"})

    # filter 精确匹配 value 里的字段
    prefs = store.search(("memories", "u1"), filter={"type": "preference"})
    print(f"  只取 type=preference 的 → {len(prefs)} 条: {[r.key for r in prefs]}")

    highs = store.search(("memories", "u1"), filter={"priority": "high"})
    print(f"  只取 priority=high 的 → {len(highs)} 条: {[r.key for r in highs]}")
    print()


def demo_ttl() -> None:
    """② TTL：遗忘。⚠️ 实测纠偏：TTL 不是实时失效，靠分钟级 sweep 定时清扫。

    - InMemoryStore【不支持】ttl 参数（只有 index）
    - SqliteStore 支持 ttl，但 get 时不实时检查过期；由 sweep 任务（每
      sweep_interval_minutes 分钟）扫描删除 → "过期"和"被删"之间有时间差
    - 语义是"定期大扫除"(垃圾回收)，不是"到点立即消失"(强一致失效)
    """
    print("=== ② TTL 遗忘（机制说明，不演示实时失效）===\n")
    print("  TTLConfig 三字段：")
    print("    default_ttl          默认存活时间（秒）")
    print("    refresh_on_read      读取时是否刷新存活（像 LRU：常读的保留）")
    print("    sweep_interval_minutes 清理间隔（分钟级，非实时）")
    print()
    print("  真实语义：put 记时间戳+过期时间 → sweep 定时任务扫描删除过期项")
    print("  ⚠️ 所以短 TTL 不会'到点立即消失'，要等下一轮 sweep")
    print()


def demo_refresh_on_read() -> None:
    """③ refresh_on_read：读刷新存活（LRU 思想），让常读的记忆不被清扫。"""
    print("=== ③ refresh_on_read：读刷新存活 ===\n")
    print("  原理：refresh_on_read=True 时，每次 get 都会重置该项的 TTL 计时")
    print("  → 频繁被读取的记忆不会被 sweep 清掉（呼应第12轮'按重要性保留'）")
    print("  → 冷门的记忆超时后会被 sweep 清理（呼应'遗忘是特性'）")
    print()


def main() -> None:
    demo_filter()
    demo_ttl()
    demo_refresh_on_read()
    print("=" * 60)
    print("总结：")
    print("  filter  = 精确检索（结构化字段匹配，不烧钱）")
    print("  query   = 语义检索（需 embedding 模型，对应第9轮 RAG 检索 + 第12轮 JIT 检索）")
    print("  TTL     = 遗忘（过期清理 + 读刷新，对应第12轮'遗忘是特性'）")
    print("=" * 60)


if __name__ == "__main__":
    main()
