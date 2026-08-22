"""Phase 6.5 · v2 的异步 + 流式版（教学：同步图 → 异步图）

对照 graph_v2.py（同步版），改动四处：
1. 节点 def → async def
2. llm.invoke() → await llm.ainvoke()
3. ⭐ threading.Semaphore → asyncio.Semaphore（同步并发原语在 async 里不生效！）
   —— 这是"同步改异步"的经典隐形陷阱，和 CoreCoder 的 threading.local 同源：
   并发原语必须匹配并发模型。
4. with _sem: → async with _sem:（异步信号量要用 async with 获取）

业务逻辑不变：collect → screen → Send 扇出 → 并行 evaluate → rank。

════════════════════════════════════════════════════════════════
底层机制标注（对应本文件里 async def / await 出现的每一处）
════════════════════════════════════════════════════════════════
本文件里所有 `async def` 函数，编译器都做了同一件事：识别到函数体含 `await`，
给这个函数的 code object 打上 COROUTINE 标记（dis.dis 可验证：flags 含 0x80 位）。
调用 intake(state) 不会立刻执行函数体，而是返回一个 <coroutine> 对象（惰性）。

真正的"暂停/恢复"发生在解释器层，不是编译器层——见下面 evaluate_one 里的标注。

而"图跑一步、yield 一步、你的 async for 拉一步"这套流式机制，
不在本文件里，在 langgraph/pregel/main.py 的 astream() 内部：
    while loop.tick():                    ← Pregel superstep 循环（BSP模型）
        async for _ in runner.atick(...): ← 并发执行这一步的节点（本文件的函数就是被并发调的对象）
            推入内部 AsyncQueue（生产者，可能是 StreamMessagesHandler 回调 push 进来的）
        for o in _output(..., queue.get_nowait, ...):
            yield o                        ← 消费者(pull)：每次 yield = 你的 async for 拿到一次 chunk
    loop.after_tick()                      ← apply_writes(reducer合并) + _put_checkpoint(存sqlite)
════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import operator
import re
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from job_copilot.llm import get_llm
from job_copilot.mock_data import ensure_mock_data
from job_copilot.models import JobEval, JobPreferences, JobStub, ResumeProfile

# 复用同步版的 prompt 和节点逻辑（异步版只改并发/IO 部分）
from job_copilot.graph_v2 import EVAL_PROMPT, _salary_max


class HuntState(TypedDict):
    resume: ResumeProfile
    preferences: JobPreferences
    jobs: list[JobStub]
    screened: list[JobStub]
    evaluations: Annotated[list[JobEval], operator.add]
    ranked: list[JobEval]


class EvalInput(TypedDict):
    job: JobStub
    resume: ResumeProfile
    preferences: JobPreferences


# ---------- 异步节点 ----------

async def intake(state: HuntState) -> dict:
    r = state["resume"]
    print(f"[intake] 候选人: {r.current_role}, {r.years_experience}年经验")
    return {}


async def collect(state: HuntState) -> dict:
    stubs = ensure_mock_data()
    print(f"[collect] 采集到 {len(stubs)} 个岗位")
    return {"jobs": stubs}


async def screen(state: HuntState) -> dict:
    prefs = state["preferences"]
    kept: list[JobStub] = []
    for job in state["jobs"]:
        smax = _salary_max(job.salary)
        if smax is not None and smax < prefs.min_salary_k:
            print(f"[screen] ✗ {job.job_id} 薪资不达标")
            continue
        if prefs.cities and job.city not in prefs.cities:
            print(f"[screen] ✗ {job.job_id} 城市不在偏好")
            continue
        kept.append(job)
    print(f"[screen] {len(state['jobs'])} → {len(kept)}")
    return {"screened": kept}


def fan_out(state: HuntState):
    return [
        Send("evaluate_one", {"job": j, "resume": state["resume"], "preferences": state["preferences"]})
        for j in state["screened"]
    ]


# ⭐ asyncio 信号量（同步版是 threading.Semaphore）
# 为什么不能用 threading.Semaphore：LangGraph 的并行节点是【同一个线程内的多个协程】
# 交替执行（协作式调度，见 async generator 底层），不是多线程抢占式并发——
# threading.Semaphore 的加锁/释放逻辑是为"可能被任意时刻抢占的多线程"设计的，
# 用在单线程协程世界里【不会报错但会失效】（不同协程共享同一线程，锁形同虚设），
# 必须用 asyncio.Semaphore（协程感知，acquire 时会正确 yield 控制权给事件循环）。
_sem = asyncio.Semaphore(3)


async def evaluate_one(state: EvalInput) -> dict:
    """★ 并发执行的核心节点：Send 扇出会同时启动多份该协程。

    这是本文件里"编译器标记 → 解释器挂起 → 事件循环调度"三层机制真正汇合的地方：
    1. 编译器：本函数含 await，被打上 COROUTINE 标记，调用它不执行、只建协程对象
    2. Send("evaluate_one", ...) 在 fan_out() 里对每个岗位建一份 —— 多份协程对象
    3. LangGraph 的 runner.atick(tasks) 内部用类似 asyncio.gather 的机制【并发】驱动它们
    4. 下面 `await llm.ainvoke(...)` 那一行，就是这份协程的【挂起点】：
       - 解释器冻结这份协程的栈帧（局部变量 job/resume/prompt 等原样保留）
       - 控制权交还事件循环
       - 事件循环去推进【另一份】evaluate_one 协程（这就是"并发"的真相：
         不是同时运行，是在多个挂起点之间快速交替，I/O 等待期间互相让路）
       - Kimi 返回结果 → asyncio 通过 epoll 得知 socket 可读 → 恢复这份协程
         → 从 await 的下一行继续跑
    """
    job = state["job"]
    resume = state["resume"]
    prefs = state["preferences"]

    jd_text = Path(job.jd_path).read_text(encoding="utf-8")
    prompt = EVAL_PROMPT.format(
        role=resume.current_role, years=resume.years_experience,
        skills=", ".join(resume.skills), highlights="; ".join(resume.highlights),
        cities=", ".join(prefs.cities), min_salary=prefs.min_salary_k,
        excludes=", ".join(prefs.exclude_keywords) or "无",
        title=job.title, company=job.company, city=job.city, salary=job.salary, jd=jd_text,
    )

    # async with _sem：信号量满了(3个在飞)时，第4份协程在这里挂起等待，
    # 不是阻塞线程——只是把自己的执行权交还事件循环，直到有名额被释放才被唤醒
    async with _sem:
        llm = get_llm()
        # ⭐⭐ 这一行就是上面文档字符串说的"挂起点"。await 关键字触发：
        #   把控制权交给事件循环 → 事件循环去跑其它协程/等IO
        #   → Kimi HTTP 响应到达 → 恢复本协程，evaluation 被赋值，继续往下执行
        evaluation = await llm.with_structured_output(JobEval).ainvoke(prompt)

    evaluation.job_id = job.job_id
    print(f"[evaluate] {job.job_id}: {evaluation.match_score}分 → {evaluation.recommendation}")
    # 这个 return，从 LangGraph 内部看，就是这份协程"跑到底"的信号——
    # runner.atick 收集到这份结果后 put 进内部 AsyncQueue，等 tick 循环 yield 出去
    return {"evaluations": [evaluation]}


async def rank(state: HuntState) -> dict:
    ranked = sorted(state["evaluations"], key=lambda e: e.match_score, reverse=True)
    print(f"[rank] {len(ranked)} 个结果已排序")
    return {"ranked": ranked}


def build_graph() -> StateGraph:
    g = StateGraph(HuntState)
    g.add_node("intake", intake)
    g.add_node("collect", collect)
    g.add_node("screen", screen)
    g.add_node("evaluate_one", evaluate_one)
    g.add_node("rank", rank)

    g.add_edge(START, "intake")
    g.add_edge("intake", "collect")
    g.add_edge("collect", "screen")
    g.add_conditional_edges("screen", fan_out, ["evaluate_one"])
    g.add_edge("evaluate_one", "rank")
    g.add_edge("rank", END)
    return g


def compile_graph():
    return build_graph().compile()
