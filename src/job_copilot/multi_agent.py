"""Phase 7：多 agent 协作 —— 把一个现成的自主 agent（deep_research）接进 LangGraph 主图的三种方式。

三种方式对应三种"控制流归属"，是 subgraph vs sub-agent 那节理论的实战版：

  方式A 黑盒调用：节点函数里手动 agent.invoke()
      → 父子 state 翻译全靠你的代码；子的中间态不进父 checkpoint
      → 最灵活、隔离最强，但框架帮得最少

  方式B 子图：add_node("research", compiled_deep_agent)
      → 框架原生集成：父图 checkpointer 自动给子图开 checkpoint_ns 命名空间隔离状态
      → 契约：父子 state 必须有共享 key（deep agent 要 messages，父图必须声明）

  方式C agent-as-tool：把 agent 包成 @tool，交给 supervisor agent 自己决定何时调用
      → 真·multi-agent：调用时机由模型运行时判断（对照 Send 扇出=结构预先决定）
      → 必须设 recursion_limit（agent 循环防失控）

通用成本纪律：deep_research 一次 loop ≈ 5-8 次 LLM 调用（第1轮"agent不是免费的"），
所以每种方式只跑 job-002 一个岗位做验证。
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from job_copilot.deep_agent import build_deep_research_agent
from job_copilot.models import JobStub


# ---------- 公共：构造调研任务文本 ----------

def make_research_request(job: JobStub, resume_summary: str) -> str:
    return (
        f"请对以下岗位做深度尽调：\n"
        f"- 岗位ID: {job.job_id}\n"
        f"- 标题: {job.title} @ {job.company}\n"
        f"- 城市: {job.city} | 薪资: {job.salary}\n"
        f"- 候选人概况: {resume_summary}\n"
        f"请按你的工作方式（查公司→查薪资→综合）产出结构化结论。"
    )


def last_ai_text(messages: list) -> str:
    """从消息列表里取最后一条 AI 消息的文本（子agent的"最终答复"）。"""
    for m in reversed(messages):
        if isinstance(m, AIMessage) and m.content:
            return m.content if isinstance(m.content, str) else str(m.content)
    return "(子agent没有产出文本)"


# ============================================================
# 方式A：黑盒调用 —— 普通节点里手动 invoke 子agent
# ============================================================

class ResearchStateA(TypedDict):
    """方式A 的父图 state：注意【没有】messages 字段——子的消息体系完全不进父 state。"""

    job: JobStub
    resume_summary: str
    research_report: str


def research_node_blackbox(state: ResearchStateA) -> dict:
    """方式A 核心：在节点里手动 invoke 子agent，自己翻译输入输出。"""
    agent = build_deep_research_agent()
    request = make_research_request(state["job"], state["resume_summary"])

    print(f"[方式A] 节点内调用 deep_research，岗位={state['job'].job_id}")
    result = agent.invoke({"messages": [HumanMessage(content=request)]})

    report = last_ai_text(result["messages"])
    print(f"[方式A] 子agent返回 {len(result['messages'])} 条消息（这些中间态父图一概不管）")
    return {"research_report": report}


def build_graph_a() -> StateGraph:
    g = StateGraph(ResearchStateA)
    g.add_node("research", research_node_blackbox)
    g.add_edge(START, "research")
    g.add_edge("research", END)
    return g


# ============================================================
# 方式B：子图 —— add_node 直接传编译好的 deep agent
# ============================================================

class ResearchStateB(TypedDict):
    """方式B 的父图 state：⭐ 契约2——必须声明 messages 并挂 add_messages reducer。

    子图（deep agent）的输入输出都走 messages channel：
    - 父图 write_task 节点往 messages 写 HumanMessage = 给子agent派任务
    - 子图跑完后，它的全部消息（含工具调用往返）经 add_messages 合并回父 state
    - 父图 read_report 节点从 messages 里取最后一条 AI 消息 = 子agent的结论
    """

    messages: Annotated[list, add_messages]
    job: JobStub
    resume_summary: str
    research_report: str


def write_task(state: ResearchStateB) -> dict:
    request = make_research_request(state["job"], state["resume_summary"])
    print(f"[方式B] 往共享 messages 写入任务，岗位={state['job'].job_id}")
    return {"messages": [HumanMessage(content=request)]}


def read_report(state: ResearchStateB) -> dict:
    report = last_ai_text(state["messages"])
    print(f"[方式B] 从共享 messages 读取结论（父图 messages 现共 {len(state['messages'])} 条）")
    return {"research_report": report}


def build_graph_b() -> StateGraph:
    """⭐ 契约2：add_node 的值直接是编译好的 deep agent 图。"""
    deep_agent = build_deep_research_agent()

    g = StateGraph(ResearchStateB)
    g.add_node("write_task", write_task)
    g.add_node("research", deep_agent)   # ← 子图：编译好的图当节点
    g.add_node("read_report", read_report)
    g.add_edge(START, "write_task")
    g.add_edge("write_task", "research")
    g.add_edge("research", "read_report")
    g.add_edge("read_report", END)
    return g


# ============================================================
# 方式C：agent-as-tool —— 包成工具，supervisor 模型自己决定何时调用
# ============================================================

@tool
def deep_research_tool(job_id: str, title: str, company: str, city: str, salary: str,
                       resume_summary: str) -> str:
    """对单个岗位做深度尽调（公司背景+薪资基准+匹配分析），返回结构化的调研报告。

    当你需要比表面信息更深的判断依据时调用。一次只调研一个岗位。
    """
    agent = build_deep_research_agent()
    job = JobStub(job_id=job_id, title=title, company=company, city=city, salary=salary)
    request = make_research_request(job, resume_summary)

    print(f"  [方式C·tool] supervisor 决定调用 deep_research，岗位={job_id}")
    result = agent.invoke({"messages": [HumanMessage(content=request)]})
    return last_ai_text(result["messages"])


SUPERVISOR_PROMPT = """你是一名求职策略顾问（supervisor）。用户会给你一个候选岗位的摘要信息。

你可以使用的工具：
- deep_research_tool：对岗位做深度尽调（公司背景/薪资基准/风险/谈薪建议），每次调用成本较高。

你的工作方式：
1. 先判断这个岗位是否值得深度尽调（明显不合适的直接给结论，不要浪费工具调用）。
2. 值得就调用 deep_research_tool 拿到深度报告。
3. 基于报告给用户一段简明建议（投/不投/谨慎 + 最关键的两三条理由）。
"""


def build_supervisor():
    """⭐ 契约4：supervisor 本身也是个 agent（这里用 deepagents 的 create_deep_agent 做壳，
    但只挂一个工具——它的角色是'决定何时调用子agent'）。"""
    from deepagents import create_deep_agent
    from job_copilot.llm import get_llm

    return create_deep_agent(
        model=get_llm(max_tokens=2048),
        tools=[deep_research_tool],
        system_prompt=SUPERVISOR_PROMPT,
        name="job_supervisor",
    )
