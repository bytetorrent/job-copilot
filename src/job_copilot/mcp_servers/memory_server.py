"""
MCP Server for user preferences and feedback storage.

复用 preferences.py 的维度语义（city/company/salary_band 计数），
存储用 SqliteStore（文件落盘）。

【为什么必须文件落盘】stdio 版本里 client 每次调用工具都会重启 server 进程 → 内存态清零，
所以必须用 SqliteStore 落盘续命。HTTP 版本虽然是长驻进程（理论上可以只用内存），
但仍然保留 SqliteStore：① 和图主进程共享同一份记忆的语义不该因传输方式而变；
② server 重启（比如手动 Ctrl+C 再启）时数据不丢，这本身就是持久化该有的行为。

【契约】
- 传输 = Streamable HTTP（旁支实验，08-22 由 stdio 切换）：手动启动
  `python -m job_copilot.mcp_servers.memory_server`，监听 127.0.0.1:8102/mcp，从项目根目录启动
  （sqlite 相对路径 data/phase8_store.sqlite 才能解析到正确位置——不再靠 mcp_client 传环境变量指定，
  因为 HTTP 模式下 server 不是 client spawn 的子进程，client 也就不再能注入它的环境变量）。
- 与主图共用同一个 sqlite 文件 = 跨进程共享
- namespace 结构：("preferences", user_id)，key = "维度:值"（与 preferences.py 一致）
- 同 key 再 put = 覆盖 → 读改写模式手动累加计数
"""
import json
import sqlite3
from pathlib import Path

from langgraph.store.sqlite import SqliteStore
from mcp.server.fastmcp import FastMCP

from job_copilot.models import JobStub
from job_copilot.preferences import _pref_ns, dimensions_for_job
from job_copilot.real_data import active_jobs

# Phase 4：和 jobs_server.py 用同一个数据源开关，两个 server 看到的岗位语料库要一致
# （否则 record_feedback 按 job_id 查不到 jobs_server 刚返回过的岗位）。
_JOBS = active_jobs()

DB_PATH = Path("data/phase8_store.sqlite")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# 契约：SqliteStore 吃 sqlite3.Connection 对象，不是路径字符串
# （踩坑实测①：传 str 报 'str' object has no attribute 'create_function'）
# 契约②：必须 isolation_level=None（autocommit），否则 store 内部开事务时报
# "cannot start a transaction within a transaction"——它假设连接由它全权管理
_conn = sqlite3.connect(str(DB_PATH), check_same_thread=False, isolation_level=None)
_store = SqliteStore(_conn)
_store.setup()  # 建表（幂等）

mcp = FastMCP("memory-server", host="127.0.0.1", port=8102)

_VALID_DECISIONS = ("approve", "reject")


@mcp.tool()
def get_preferences(user_id: str) -> str:
    """
    获取用户的历史偏好信号（按 city/company/salary_band 三个维度计数）。

    返回 JSON 字符串，结构：
    {"city": {"北京": {"approve_count": 2, "reject_count": 0, ...}}, ...}
    首次查询返回 "{}"。
    """
    ns = _pref_ns(user_id)
    result: dict = {}
    for item in _store.search(ns):
        record = item.value
        dim = record.get("dimension")
        value = record.get("value")
        if not dim or not value:
            continue  # 跳过非维度记录
        result.setdefault(dim, {})[value] = {
            "approve_count": record.get("approve_count", 0),
            "reject_count": record.get("reject_count", 0),
            "last_job_id": record.get("last_job_id", ""),
            "last_reason": record.get("last_reason", ""),
        }
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def record_feedback(user_id: str, job_id: str, decision: str, reason: str = "") -> bool:
    """
    记录用户对单个岗位的决策，按维度（city/company/salary_band）累加计数。

    decision: 必须是 "approve" 或 "reject"
    返回 True 成功；决策不合法或岗位不存在返回 False。
    """
    if decision not in _VALID_DECISIONS:
        return False

    job_data = next((j for j in _JOBS if j["job_id"] == job_id), None)
    if job_data is None:
        return False

    # 构造 JobStub 以复用 preferences.dimensions_for_job（维度提取逻辑只此一份）
    job = JobStub(
        job_id=job_data["job_id"],
        title=job_data["title"],
        company=job_data["company"],
        city=job_data["city"],
        salary=job_data["salary"],
        jd_path="",  # 本工具不需要 JD 路径
    )

    ns = _pref_ns(user_id)
    for dim, value in dimensions_for_job(job):
        key = f"{dim}:{value}"
        existing = _store.get(ns, key)
        record = dict(existing.value) if existing is not None else {
            "dimension": dim,
            "value": value,
            "approve_count": 0,
            "reject_count": 0,
        }
        if decision == "approve":
            record["approve_count"] += 1
        else:
            record["reject_count"] += 1
        record["last_job_id"] = job_id
        record["last_reason"] = reason
        _store.put(ns, key, record)

    return True


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
