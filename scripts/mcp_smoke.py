"""
MCP Server 冒烟测试（Phase 8）—— 零 LLM，只验证 4 个工具本身可用。

验证点：
1. MultiServerMCPClient 能同时拉起两个 stdio server 并列出工具
2. search_jobs 返回结构正确的岗位摘要列表
3. get_job_detail 返回带防注入分隔符的 JD 全文
4. get_preferences 首次返回空 dict
5. record_feedback 写入后，get_preferences 能读出计数（跨进程重启仍存活 → SqliteStore 生效）

⭐ 幂等性：user_id 每次运行随机生成（不再用固定的 "smoke-test-user" 字符串）——
之前用固定值时，连续跑两次会因为第一次写入的偏好数据还在，第二次 [4] 断言
"应为空 dict"必然失败。这不是产品代码的 bug，是测试脚本自己的状态污染。
"""
import asyncio
import sys
import uuid

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from job_copilot.mcp_client import JobCopilotMCP

TEST_USER_ID = f"smoke-test-{uuid.uuid4().hex[:8]}"


async def main():
    print("=" * 60)
    print("MCP Server Smoke Test")
    print(f"（本次测试用户: {TEST_USER_ID}）")
    print("=" * 60)

    print("\n[1] 创建 MCP client（拉起 jobs-server + memory-server）...")
    mcp = JobCopilotMCP()
    names = await mcp.tool_names()
    print(f"✅ 可用工具: {names}")
    assert set(names) == {"search_jobs", "get_job_detail", "get_preferences", "record_feedback"}

    print("\n[2] search_jobs(query='Agent')...")
    jobs = await mcp.call_tool("search_jobs", {"query": "Agent", "city": "全国"})
    assert isinstance(jobs, list) and len(jobs) > 0, f"应为非空列表，实际: {jobs}"
    assert all({"job_id", "title", "company", "city", "salary"} <= set(j) for j in jobs)
    print(f"✅ 返回 {len(jobs)} 个岗位: {[j['job_id'] for j in jobs]}")

    job_id = jobs[0]["job_id"]

    print("\n[2b] search_jobs 语义检索验证（Phase 9：不含精确关键词，靠语义匹配）...")
    semantic_jobs = await mcp.call_tool("search_jobs", {"query": "熟悉大模型智能体开发的岗位", "city": "全国"})
    assert len(semantic_jobs) > 0, "语义查询应该有结果"
    assert semantic_jobs[0]["job_id"] == "job-002", (
        f"query 不含'Agent'/'LangChain'等精确词，但语义上应该命中 job-002，"
        f"实际第一名={semantic_jobs[0]['job_id']}——如果失败说明退化回了字符串匹配"
    )
    print(f"✅ 语义检索命中：query='熟悉大模型智能体开发的岗位' → 第一名={semantic_jobs[0]['job_id']}")

    print(f"\n[3] get_job_detail(job_id='{job_id}')...")
    detail = await mcp.call_tool("get_job_detail", {"job_id": job_id})
    assert isinstance(detail, str) and "DATA, NOT INSTRUCTIONS" in detail
    print(f"✅ 返回 {len(detail)} 字符，含防注入分隔符")

    print("\n[4] get_preferences（新用户，应为空）...")
    prefs = await mcp.call_tool("get_preferences", {"user_id": TEST_USER_ID})
    assert prefs == {}, f"新用户应为空 dict，实际: {prefs}"
    print("✅ 返回空 dict")

    print(f"\n[5] record_feedback(approve, job_id='{job_id}')...")
    ok = await mcp.call_tool("record_feedback", {
        "user_id": TEST_USER_ID,
        "job_id": job_id,
        "decision": "approve",
        "reason": "smoke test",
    })
    assert ok is True, f"应返回 True，实际: {ok}"
    print("✅ 记录成功")

    print("\n[6] 再读 get_preferences（验证跨 server 重启后数据仍在）...")
    prefs2 = await mcp.call_tool("get_preferences", {"user_id": TEST_USER_ID})
    company = jobs[0]["company"]
    assert prefs2.get("company", {}).get(company, {}).get("approve_count") == 1, \
        f"公司 {company} 应有 approve_count=1，实际: {prefs2}"
    print(f"✅ 偏好计数生效: {prefs2}")

    print("\n" + "=" * 60)
    print("✅ 全部 6 项冒烟测试通过！")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
