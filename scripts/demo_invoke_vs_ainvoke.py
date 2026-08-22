"""invoke vs ainvoke：从调用方视角的真实区别。

单次调用感觉不到区别（都是"等结果"）。
区别在于【等待期间，调用方的线程能不能干别的事】——并发多次调用时才会显现。
"""
from __future__ import annotations

import asyncio
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from job_copilot.llm import get_llm


def demo_sync_串行() -> None:
    """invoke：调用方线程被【阻塞】，只能一个一个等。"""
    print("=== invoke（同步）：3次调用，只能串行等 ===")
    llm = get_llm(max_tokens=20)
    t0 = time.time()
    for i in range(3):
        llm.invoke(f"用3个字回答：{i}+1等于几")  # ← 每次都【阻塞】调用方
    print(f"耗时: {time.time()-t0:.1f}s（约等于3次调用时间之和）\n")


async def demo_async_并发() -> None:
    """ainvoke：调用方线程【不阻塞】，可以同时发起多个、并发等待。"""
    print("=== ainvoke（异步）：3次调用，并发等待 ===")
    llm = get_llm(max_tokens=20)
    t0 = time.time()
    # ⭐ 同时发起3个，一起等，谁先回来不影响别人
    await asyncio.gather(*[
        llm.ainvoke(f"用3个字回答：{i}+1等于几") for i in range(3)
    ])
    print(f"耗时: {time.time()-t0:.1f}s（约等于1次调用时间，因为并发等待）\n")


async def demo_async_但没利用并发() -> None:
    """⭐ 关键对比：ainvoke 如果还是【一个个 await】，效果和 invoke 一样慢！"""
    print("=== ainvoke 但串行 await（常见误用）===")
    llm = get_llm(max_tokens=20)
    t0 = time.time()
    for i in range(3):
        await llm.ainvoke(f"用3个字回答：{i}+1等于几")  # 逐个 await，没并发
    print(f"耗时: {time.time()-t0:.1f}s（和 invoke 一样慢！async 不等于自动并发）\n")


def main() -> None:
    demo_sync_串行()
    asyncio.run(demo_async_并发())
    asyncio.run(demo_async_但没利用并发())
    print("结论：")
    print("  单次调用 invoke/ainvoke 对调用方感觉一样（都是等结果）。")
    print("  区别在于【等待期间线程是否被占住】：")
    print("    invoke  = 阻塞线程，多次调用只能串行")
    print("    ainvoke = 不阻塞事件循环，配合 asyncio.gather 才能真正并发")
    print("  ⚠️ 只把 invoke 换成 ainvoke 不会自动变快，还要用 gather 才有并发收益")


if __name__ == "__main__":
    main()
