"""Phase 6.5 · 异步流式运行 v2 图。

对比 run_phase2.py（同步版）：
- 同步版：graph.invoke() 一次拿最终结果，中间过程靠节点里的 print
- 异步版：graph.astream(stream_mode="updates") 边跑边吐每个节点的增量

看点在【updates 流】：3 个并行 evaluate 完成后，你会在同一个 chunk 里看到
它们的返回（superstep 语义），而不是 3 个分开的 chunk。

════════════════════════════════════════════════════════════════
本文件是"调用端的外表"——底层机制标注见下面 main() 里的行内注释
════════════════════════════════════════════════════════════════
真实跑出来的对照（2026-08-14 实测）：
    ⚡ [intake] (无更新)             ← 第1次 __anext__，chunk={'intake': None}
    ⚡ [collect] 更新了 ['jobs']     ← 第2次 __anext__
    ⚡ [screen] 更新了 ['screened']  ← 第3次 __anext__
    ⚡ [evaluate_one] job-003: 15分  ← 第4次 __anext__ ⭐乱序：谁先返回谁先吐
    ⚡ [evaluate_one] job-002: 90分  ← 第5次 __anext__ ⭐并发的直接证据
    ⚡ [evaluate_one] job-001: 88分  ← 第6次 __anext__
    ⚡ [evaluate_one] job-004: 5分   ← 第7次 __anext__
    ⚡ [rank] 排序完成               ← 第8次 __anext__
════════════════════════════════════════════════════════════════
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

from job_copilot.graph_v2_async import compile_graph
from job_copilot.mock_data import load_resume_prefs


async def main() -> None:
    resume, prefs = load_resume_prefs()
    graph = compile_graph()

    print("=== 异步流式（stream_mode=updates）===\n")

    # ⭐ graph.astream(...) 这一行本身【立即返回】——不执行图、不等任何 yield。
    #   它只创建一个 async generator 对象（惰性）。真正驱动图跑，是下面的 async for。
    astream_gen = graph.astream(
        {
            "resume": resume,
            "preferences": prefs,
            "jobs": [],
            "screened": [],
            "evaluations": [],
            "ranked": [],
        },
        stream_mode="updates",
    )

    # ⭐⭐ async for 是 while + __anext__ + StopAsyncIteration 的语法糖。
    #   每一轮循环 = 一次 await astream_gen.__anext__()：
    #     该调用会推进 LangGraph 内部 while loop.tick() 循环，
    #     可能并发跑这一步的多个节点（我们的 4 个 evaluate_one 协程），
    #     直到内部某处 `yield o` 执行 —— 那一刻，chunk 才被赋值，循环体才开始跑。
    #   本文件（调用端）完全看不到"并行/队列/协程调度"——只看到一个个普通 dict。
    async for chunk in astream_gen:
        # 每个 chunk 是 {节点名: 该节点返回的增量}
        # ⚠️ 契约：节点 return {} 时，updates 里的值是 None，不是 {}
        for node, update in chunk.items():
            if update is None:
                print(f"  ⚡ [{node}] (无更新)")
            elif node == "evaluate_one":
                for ev in update.get("evaluations", []):
                    print(f"  ⚡ [{node}] {ev.job_id}: {ev.match_score}分")
            elif node == "rank":
                top = update.get("ranked", [])
                print(f"  ⚡ [{node}] 排序完成，Top1 = {top[0].job_id if top else '无'}")
            else:
                print(f"  ⚡ [{node}] 更新了 {list(update.keys())}")


if __name__ == "__main__":
    asyncio.run(main())
