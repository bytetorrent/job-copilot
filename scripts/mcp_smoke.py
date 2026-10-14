"""
MCP Server 冒烟测试（Phase 8）—— 零 LLM，只验证 jobs-server 的工具本身可用。

验证点：
1. MultiServerMCPClient 能连上 jobs-server 并列出工具
2. search_jobs 返回结构正确的岗位摘要列表（含语义检索）
3. get_job_detail 返回带防注入分隔符的 JD 全文
"""
import asyncio
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from job_copilot.mcp_client import JobCopilotMCP


async def main():
    print("=" * 60)
    print("MCP Server Smoke Test")
    print("=" * 60)

    print("\n[1] 创建 MCP client（连接 jobs-server）...")
    mcp = JobCopilotMCP()
    names = await mcp.tool_names()
    print(f"✅ 可用工具: {names}")
    assert set(names) == {"search_jobs", "get_job_detail"}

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

    print("\n" + "=" * 60)
    print("✅ 全部冒烟测试通过！")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
