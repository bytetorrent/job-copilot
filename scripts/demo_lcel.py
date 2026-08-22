"""LCEL / Runnable 协议演示（纯本地，不调 LLM，不烧配额）。

核心：Runnable = 能接收输入、产出输出的东西，全部统一成 invoke(input)->output。
于是可以用 | （pipe）把任意 Runnable 接成链。

对比你熟的东西：
- llm 是 Runnable（ChatAnthropic）
- with_structured_output(JobEval) 返回的也是 Runnable
- LangGraph 的图 compiled 后也是 Runnable（graph.invoke）
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnableParallel


def demo1_自定义函数也是Runnable() -> None:
    print("=" * 60)
    print("① 普通 Python 函数 → RunnableLambda → 变成 Runnable")
    print("=" * 60)

    def to_upper(s: str) -> str:
        return s.upper()

    runnable = RunnableLambda(to_upper)
    print(f"  类型: {type(runnable).__name__}")
    print(f"  invoke('hello') → {runnable.invoke('hello')!r}")
    print(f"  是 Runnable 吗: {isinstance(runnable, Runnable)}")
    print()


def demo2_pipe管道() -> None:
    print("=" * 60)
    print("② pipe(|) 把 Runnable 接成链")
    print("=" * 60)

    chain = (
        RunnableLambda(lambda s: s.strip())      # 步骤1：去空格
        | RunnableLambda(lambda s: s.lower())    # 步骤2：转小写
        | RunnableLambda(lambda s: s + "!")      # 步骤3：加感叹号
    )
    print(f"  chain.invoke('  Hello World  ') → {chain.invoke('  Hello World  ')!r}")
    print(f"  链的类型: {type(chain).__name__}")
    print()


def demo3_并行() -> None:
    print("=" * 60)
    print("③ RunnableParallel = 并行分支（对应 LangGraph 的并行，但更轻）")
    print("=" * 60)

    parallel = RunnableParallel(
        length=lambda s: len(s),           # 分支1：算长度
        upper=lambda s: s.upper(),         # 分支2：转大写
    )
    result = parallel.invoke("hello")
    print(f"  parallel.invoke('hello') → {result}")
    print()


def demo4_提示词模板() -> None:
    print("=" * 60)
    print("④ ChatPromptTemplate 也是 Runnable")
    print("=" * 60)

    template = ChatPromptTemplate.from_messages([
        ("system", "你是{role}，语气{style}"),
        ("user", "{question}"),
    ])
    # 模板本身是 Runnable：invoke 一个 dict → 得到 messages
    msgs = template.invoke({"role": "老师", "style": "耐心", "question": "什么是LCEL？"})
    print(f"  invoke 后得到 {len(msgs.messages)} 条消息:")
    for m in msgs.messages:
        print(f"    [{m.type}] {m.content}")
    print()


def main() -> None:
    demo1_自定义函数也是Runnable()
    demo2_pipe管道()
    demo3_并行()
    demo4_提示词模板()
    print("=" * 60)
    print("结论：模型、模板、函数、并行器 —— 全是 Runnable，")
    print("      都能 invoke()，都能用 | 组合。这就是 LangChain 的统一抽象。")
    print("=" * 60)


if __name__ == "__main__":
    main()
