"""数据模型：整个 JobCopilot 的类型契约。

为什么所有东西都用 pydantic（回指知识笔记）：
- 第4轮/第26轮：模型输出强制走 schema 校验，坏结构在这里就炸，不会流到下游。
- 第3轮：JobStub 只存摘要+jd_path，JD 全文 offload 到文件，不塞进状态。
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------- 输入 ----------

class ResumeProfile(BaseModel):
    """结构化简历画像（intake 节点的产物）。"""

    years_experience: int = Field(description="工作年限")
    current_role: str = Field(description="当前岗位，如 后端工程师")
    skills: list[str] = Field(description="技能清单")
    highlights: list[str] = Field(description="亮点/成就，用于匹配时举证")
    preferred_titles: list[str] = Field(description="期望岗位方向")


class JobPreferences(BaseModel):
    """求职偏好。"""

    cities: list[str] = Field(default_factory=list)
    min_salary_k: int = 0
    exclude_keywords: list[str] = Field(default_factory=list, description="一票否决词，如 外包")
    required_titles: list[str] = Field(default_factory=list, description="只看这些方向的岗位")


# ---------- 岗位 ----------

class JobStub(BaseModel):
    """岗位摘要（进图状态的只有这个；JD 全文在 jd_path 指向的文件里）。

    第3轮 offload：200 个 JD 全文如果全进 state，上下文会爆/信噪比崩。
    """

    job_id: str
    title: str
    company: str
    city: str
    salary: str = Field(default="", description="原文，如 25-40K·14薪")
    jd_path: str = Field(default="", description="JD 全文文件路径（offload）")


# ---------- 评估（模型输出，强制 schema） ----------

class JobEval(BaseModel):
    """单个岗位的匹配评估。LLM 输出强制校验成这个结构。"""

    job_id: str
    match_score: int = Field(ge=0, le=100, description="匹配度 0-100")
    recommendation: Literal["strong_yes", "yes", "maybe", "no"]
    strengths: list[str] = Field(description="匹配点，要引用简历/岗位要求做证据")
    gaps: list[str] = Field(description="差距点")
    one_line_reason: str = Field(description="一句话结论")


class Draft(BaseModel):
    """打招呼草稿（HITL 审批对象，Phase 3 才用）。"""

    job_id: str
    greeting: str
    resume_talking_points: list[str] = Field(default_factory=list)
