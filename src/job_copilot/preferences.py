"""Phase 5·① 长期记忆：把人工审批决定沉淀成结构化偏好信号，下轮评估时读出来参考。

设计取舍（对应设计决策#7 + 面试笔记里"长期记忆"的落地）：
- **软信号，不是硬过滤**：这里只做"计数 + 拼进 prompt 供模型参考"，不去改 screen() 的规则粗筛。
  理由：如果学到的偏好直接变成硬规则，容易越学越窄（信息茧房）——比如偶然拒绝了一次某公司的岗位，
  以后就再也看不到这家公司，但也许下次它发的是完全不同性质的岗位。软信号让"强模型"自己综合判断。
- **维度选三个**：city / company / salary_band。全部是"能从 JobStub 直接算出来、不需要调 LLM"的
  确定性维度（呼应第13轪"能代码确定的绝不花token"）——避免为了"学偏好"这件事本身又去烧钱调模型提炼语义。

Store 用法契约（已经踩过的坑，这里再遵守一遍）：
- 运行时依赖注入的 `store` 参数【不能加类型注解】。
- namespace 用 tuple 分层：`("preferences", user_id)` / `("eval_cache", user_id)`。
- 同 key 再 put = 更新覆盖，不是追加——所以这里手动做"读旧值→计数器+1→写回"的读改写模式。
- 函数都是 async、只用 aget/aput：图节点是 async 的，api.py 注入的是 AsyncSqliteStore，
  同步的 get/put 会被 LangGraph 拒绝（"Synchronous calls to AsyncSqliteStore detected"）。
- 偏好就存在图自己的 Store 里（和评估缓存同一个），不单独拆 MCP server：调用时机由图结构写死、
  消费方只有这张图，拆出去只会多一跳网络、多一个绕过 api.py 鉴权的入口、多一份要同步的逻辑。
"""
from __future__ import annotations

import re
from typing import Literal

from job_copilot.models import JobStub

DEFAULT_USER_ID = "demo-user"

PREF_NAMESPACE_ROOT = "preferences"
EVAL_CACHE_NAMESPACE_ROOT = "eval_cache"

Verdict = Literal["approve", "reject"]


# ---------- 维度提取：全部零 LLM、纯规则（第13轮） ----------

def _salary_band(salary: str) -> str | None:
    """粗略分桶：45-60K -> "40-50K档"（按最高薪资数字取整十）。"""
    nums = [int(n) for n in re.findall(r"\d+", salary)]
    if not nums:
        return None
    band = (max(nums) // 10) * 10
    return f"{band}-{band + 10}K档"


def dimensions_for_job(job: JobStub) -> list[tuple[str, str]]:
    """一个岗位映射到若干条"可学习维度"，每条会独立计数。"""
    dims: list[tuple[str, str]] = [("city", job.city), ("company", job.company)]
    band = _salary_band(job.salary)
    if band:
        dims.append(("salary_band", band))
    return dims


def _pref_ns(user_id: str) -> tuple[str, str]:
    return (PREF_NAMESPACE_ROOT, user_id)


# ---------- 写侧：finalize 调用，把这轮决定沉淀进 Store ----------

async def record_decisions(store, user_id: str, state: dict) -> list[str]:
    """遍历本轮 drafts 的人工决定，按维度累加 approve/reject 计数，写回 Store。

    返回本次实际写入/更新过的 key 列表（用于日志展示，不是必须消费）。
    """
    jobs_by_id = {j.job_id: j for j in state.get("jobs", [])}
    evaluations_by_id = {e.job_id: e for e in state.get("evaluations", [])}
    decisions: dict = state.get("human_decisions", {})
    drafts = state.get("drafts", [])
    ns = _pref_ns(user_id)

    touched: list[str] = []
    for d in drafts:
        verdict = decisions.get("_all") if "_all" in decisions else decisions.get(d.job_id)
        if verdict not in ("approve", "reject"):
            continue  # "未指定"之类的决定不产生学习信号

        job = jobs_by_id.get(d.job_id)
        if job is None:
            continue
        evaluation = evaluations_by_id.get(d.job_id)

        for dim, value in dimensions_for_job(job):
            key = f"{dim}:{value}"
            existing = await store.aget(ns, key)
            record = dict(existing.value) if existing is not None else {
                "dimension": dim,
                "value": value,
                "approve_count": 0,
                "reject_count": 0,
            }
            if verdict == "approve":
                record["approve_count"] += 1
            else:
                record["reject_count"] += 1
            record["last_job_id"] = d.job_id
            record["last_reason"] = evaluation.one_line_reason if evaluation else ""
            await store.aput(ns, key, record)
            touched.append(key)

    return touched


# ---------- 读侧：evaluate_one 调用，评估前先看看历史怎么说 ----------

async def load_preference_hints(store, user_id: str, job: JobStub) -> str:
    """查这个岗位相关维度的历史信号，拼成一段人类可读文字塞进 prompt。

    只在"approve 和 reject 计数有明显差异"时才提示，持平或全新维度不打扰模型。
    """
    ns = _pref_ns(user_id)
    lines: list[str] = []
    for dim, value in dimensions_for_job(job):
        item = await store.aget(ns, f"{dim}:{value}")
        if item is None:
            continue
        record = item.value
        approve_n = record.get("approve_count", 0)
        reject_n = record.get("reject_count", 0)
        if approve_n == reject_n:
            continue
        dim_label = {"city": "城市", "company": "公司", "salary_band": "薪资档位"}.get(dim, dim)
        if reject_n > approve_n:
            lines.append(
                f"- {dim_label}「{value}」：历史上你拒绝过{reject_n}次、通过过{approve_n}次"
                f"（最近一次理由：{record.get('last_reason', '') or '无记录'}）"
            )
        else:
            lines.append(
                f"- {dim_label}「{value}」：历史上你通过过{approve_n}次、拒绝过{reject_n}次，偏好倾向明显"
            )

    if not lines:
        return "（暂无历史偏好信号，这是关于这几个维度的第一条数据）"
    return "\n".join(lines)
