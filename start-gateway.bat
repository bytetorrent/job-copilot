@echo off
chcp 65001 >nul
title JobCopilot 一键启动

echo ============================================
echo   JobCopilot 启动 (MCP x2 + Web)
echo   注:LiteLLM/Postgres 已从一键启动移除,
echo      llm.py/mcp_client.py 走直连模式(不设 *_GATEWAY_URL 即可)。
echo      想用网关模式,手动另起 LiteLLM 并设对应环境变量。
echo ============================================
echo.

REM 1-2. 两个 MCP server(各自独立窗口,方便看日志)
echo [1/3] 启动 jobs-server (:8101)...
start "MCP jobs-server" cmd /k "cd /d D:\project\job-copilot && set "PYTHONUTF8=1" && uv run python -m job_copilot.mcp_servers.jobs_server"

echo [2/3] 启动 memory-server (:8102)...
start "MCP memory-server" cmd /k "cd /d D:\project\job-copilot && set "PYTHONUTF8=1" && uv run python -m job_copilot.mcp_servers.memory_server"

echo       等待 MCP server 就绪...
timeout /t 8 /nobreak >nul

REM 3. JobCopilot Web/API(直连 Kimi + 直连两个 MCP server)
echo [3/3] 启动 JobCopilot Web (:8785)...
start "JobCopilot Web" cmd /k "cd /d D:\project\job-copilot && set "PYTHONUTF8=1" && set "API_KEYS=test-key-123" && uv run uvicorn job_copilot.api:app --port 8785"

echo.
echo ============================================
echo   全部启动中,稍等 ~5 秒后打开:
echo   JobCopilot 前端: http://127.0.0.1:8785/  (API Key: test-key-123)
echo ============================================
pause