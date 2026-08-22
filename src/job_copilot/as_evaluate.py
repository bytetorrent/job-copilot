"""栈B (AgentScope)：并行评估多个岗位。

【与栈A 的核心差异 —— 本文件的教学重点】

栈A (LangGraph):
    screen --(Send扇出)--> 3个并行 evaluate_one --(reducer)--> state["evaluations"]
    ✏️ 共享 state：并行节点把结果写进同一块黑板的同一字段
    ✏️ 汇总：reducer(operator.add) 框架自动合并

栈B (AgentScope):
    3个独立 evaluator Agent 实例 --(asyncio.gather 并发 reply)--> 3个 Msg
    ✏️ 无共享 state：每个 agent 有自己的内部 state（天然隔离）
    ✏️ 汇总：返回值就是消息，【自己】用列表收集 —— 没有 reducer

这就是第23轮：图+共享状态 vs actor+消息传递。
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from agentscope.agent import Agent
from agentscope.message import TextBlock, UserMsg

from job_copilot.as_llm import get_as_model, text_of
from job_copilot.models import JobEval, JobPreferences, JobStub, ResumeProfile

# 复用栈A 的 prompt（同样的评估纪律 + 防注入）
from job_copilot.graph_v2 import EVAL_PROMPT


def build_evaluator() -> Agent:
    """建一个评估 agent。每个岗位一个实例 → 内部 state 天然隔离（第6轮）。"""
    return Agent(
        name="evaluator",
        system_prompt="你是严格的求职匹配评估师，客观打分，引用具体证据。",
        model=get_as_model(max_tokens=2048),
    )


def _make_prompt(job: JobStub, resume: ResumeProfile, prefs: JobPreferences) -> str:
    jd_text = Path(job.jd_path).read_text(encoding="utf-8")
    return EVAL_PROMPT.format(
        role=resume.current_role,
        years=resume.years_experience,
        skills=", ".join(resume.skills),
        highlights="; ".join(resume.highlights),
        cities=", ".join(prefs.cities),
        min_salary=prefs.min_salary_k,
        excludes=", ".join(prefs.exclude_keywords) or "无",
        title=job.title,
        company=job.company,
        city=job.city,
        salary=job.salary,
        jd=jd_text,
    )


async def evaluate_job(job: JobStub, resume: ResumeProfile, prefs: JobPreferences) -> JobEval:
    """评估单个岗位。每个调用用一个【全新的】agent 实例 → 上下文天然隔离。"""
    agent = build_evaluator()
    prompt = _make_prompt(job, resume, prefs)
    reply = await agent.reply(
        UserMsg(name="user", content=[TextBlock(type="text", text=prompt)]),
        structured_schema=JobEval,  # ⭐ 栈B 的结构化输出
    )
    data = reply.structured_output
    ev = JobEval(**data)
    ev.job_id = job.job_id  # 以我们的 id 为准
    print(f"[evaluate] {job.job_id} {job.title}: {ev.match_score}分 → {ev.recommendation}")
    return ev


async def evaluate_all(
    jobs: list[JobStub], resume: ResumeProfile, prefs: JobPreferences
) -> list[JobEval]:
    """⭐ 并行评估：asyncio.gather 并发调多个 agent 的 reply()，自己收集返回值。"""
    print(f"[并行评估] {len(jobs)} 个岗位，asyncio.gather 并发")
    # 栈A 是 Send 扇出 + reducer 自动汇总
    # 栈B 是 gather 并发 + 自己收集返回值
    results = await asyncio.gather(*[evaluate_job(j, resume, prefs) for j in jobs])
    return list(results)
