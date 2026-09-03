"""
MCP Client for JobCopilot.

聚合两个 MCP server（jobs-server / memory-server）的工具，供 graph_v5 节点调用。

【传输方式：Streamable HTTP（08-22 由 stdio 切换，旁支实验）】
⭐ 本次切换只改了这个文件里的 CONNECTIONS 字典（stdio→HTTP 的 command/args 换成 url），
   JobCopilotMCP 类本身、graph_v5.py、mcp_smoke.py、run_phase8.py 全部零改动——
   实证"MCP 协议本体（JSON-RPC + tools/list + tools/call）与传输方式（stdio/HTTP/SSE）
   是分层解耦的"：上层只认 call_tool() 这个接口，底下换汽车换火车对它不可见。

⚠️ HTTP 模式下 server 不再由 client 拉起/回收，是**长驻进程**，需要你手动开两个终端：
   uv run python -m job_copilot.mcp_servers.jobs_server     # 监听 127.0.0.1:8101
   uv run python -m job_copilot.mcp_servers.memory_server   # 监听 127.0.0.1:8102
   跑 mcp_smoke.py / run_phase8.py 前，两个 server 必须已经在跑。

对照 stdio 版本（旧注释保留作对比记录）：
- stdio：client 每次 ainvoke 工具时临时 spawn 子进程、用完即退——天然单 client 独占，
  server 状态必须落盘（SqliteStore）才能跨调用存活。
- HTTP：server 长驻，可被多个 client 同时连接共享同一实例；我们仍然用 SqliteStore，
  因为"记忆要持久化"这件事的语义不该随传输方式变化（详见 memory_server.py 顶部说明）。

【langchain-mcp-adapters v0.3.2 API 契约，两种传输通用】
- 类在 `langchain_mcp_adapters.client`(不是包根)
- 构造参数叫 `connections`(不是 servers)
- 没有 .connect() / .close():session 按需建立——get_tools() 连一次列工具,
  每次 ainvoke 工具时再开新连接
- 工具名默认不带 server 前缀(tool_name_prefix=False),我们的 4 个工具名天然不冲突

【Phase 11 新增:网关模式】
- 设环境变量 MCP_GATEWAY_URL(如 http://127.0.0.1:4000/mcp)后,连接收敛到网关单端点,
  不再直连两个 server
- ⭐ 网关会给工具名加 server 前缀(实测格式 `jobs-search_jobs`,连字符分隔)。
  本类在查工具时做前缀剥离:对外仍然只认裸名,graph_v5.py 零改动——
  "图只依赖裸工具名契约"这条依赖倒置原则,在网关时代继续成立
"""
from __future__ import annotations

import json
import os
from typing import Any

from langchain_mcp_adapters.client import MultiServerMCPClient

GATEWAY_URL = os.getenv("MCP_GATEWAY_URL", "")


def _build_connections() -> dict:
    """延迟到第一次用才读环境变量——不能模块级读死:mcp_smoke.py 等脚本的 load_dotenv()
    发生在 import 本模块之后(模块级读会拿到空字符串,Authorization 头发出去是 'Bearer ' 直接报错,
    实测踩过)。"""
    gateway_url = os.getenv("MCP_GATEWAY_URL", "")
    master_key = os.getenv("LITELLM_MASTER_KEY", "")
    if gateway_url:
        if not master_key:
            raise RuntimeError("MCP_GATEWAY_URL 已设置但 LITELLM_MASTER_KEY 为空")
        return {
            "gateway": {
                "transport": "streamable_http",
                "url": gateway_url,
                "headers": {"Authorization": f"Bearer {master_key}"},
            }
        }
    return {
        "jobs": {
            "transport": "streamable_http",
            "url": "http://127.0.0.1:8101/mcp",
        },
        "memory": {
            "transport": "streamable_http",
            "url": "http://127.0.0.1:8102/mcp",
        },
    }


class JobCopilotMCP:
    """聚合 MCP client:一次性加载工具清单,之后按名调用。

    网关模式下自动剥离 server 前缀:网关暴露 `jobs-search_jobs`,
    本类建立 `search_jobs → jobs-search_jobs` 的映射,调用方永远用裸名。
    """

    def __init__(self) -> None:
        self._client = MultiServerMCPClient(_build_connections())
        self._tools: dict[str, Any] | None = None  # bare_name → tool

    @staticmethod
    def _bare_name(name: str) -> str:
        """`jobs-search_jobs` → `search_jobs`(网关前缀是 `server-` 连字符格式,实测确认)。"""
        if os.getenv("MCP_GATEWAY_URL") and "-" in name:
            return name.split("-", 1)[1]
        return name

    async def _ensure_tools(self) -> dict[str, Any]:
        if self._tools is None:
            tool_list = await self._client.get_tools()
            self._tools = {}
            for t in tool_list:
                bare = self._bare_name(t.name)
                if bare in self._tools:
                    raise ValueError(f"裸名冲突: {t.name} 与已有工具映射到同一裸名 {bare}")
                self._tools[bare] = t
        return self._tools

    async def tool_names(self) -> list[str]:
        return sorted((await self._ensure_tools()).keys())

    async def call_tool(self, tool_name: str, args: dict) -> Any:
        """按名调用工具,并把返回值解析成 Python 对象(str → 尝试 JSON 解析)。"""
        tools = await self._ensure_tools()
        if tool_name not in tools:
            raise KeyError(f"未知工具 {tool_name},可用:{list(tools)}")
        result = await tools[tool_name].ainvoke(args)
        return _parse_result(result)


def _parse_result(result: Any) -> Any:
    """MCP 工具返回值统一解析。

    实测契约：FastMCP server 的返回值会被包成 TextContent 块列表
    [{'type': 'text', 'text': '...'}, ...]，langchain-mcp-adapters 原样透传。
    我们的 server 约定"结构化数据一律 json.dumps 成单个字符串返回"，
    所以这里：解包 text → 尝试 json.loads → 失败则原样返回字符串。
    """
    text: Any = result
    if (isinstance(result, list) and result
            and all(isinstance(b, dict) and b.get("type") == "text" for b in result)):
        texts = [b["text"] for b in result]
        text = texts[0] if len(texts) == 1 else "".join(texts)
    if isinstance(text, str):
        try:
            return json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return text
    return text
