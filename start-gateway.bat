@echo off
chcp 65001 >nul
title JobCopilot 网关栈一键启动

echo ============================================
echo   JobCopilot 网关栈启动 (Postgres + MCP x2 + LiteLLM)
echo ============================================
echo.

REM 1. PostgreSQL (便携版,已在跑则跳过)
echo [1/4] 启动 PostgreSQL...
D:\project\pgsql\pgsql\bin\pg_ctl.exe -D D:\project\pgsql\data -l D:\project\pgsql\log.txt status >nul 2>&1
if %errorlevel%==0 (
    echo       已在运行,跳过
) else (
    D:\project\pgsql\pgsql\bin\pg_ctl.exe -D D:\project\pgsql\data -l D:\project\pgsql\log.txt start
)

REM 2-3. 两个 MCP server(各自独立窗口,方便看日志)
echo [2/4] 启动 jobs-server (:8101)...
start "MCP jobs-server" cmd /k "cd /d D:\project\job-copilot && set PYTHONUTF8=1 && uv run python -m job_copilot.mcp_servers.jobs_server"

echo [3/4] 启动 memory-server (:8102)...
start "MCP memory-server" cmd /k "cd /d D:\project\job-copilot && set PYTHONUTF8=1 && uv run python -m job_copilot.mcp_servers.memory_server"

REM 等 server 就绪再启网关(避免网关启动时聚合工具失败)
echo       等待 MCP server 就绪...
timeout /t 8 /nobreak >nul

REM 4. LiteLLM 网关(独立窗口;PYTHONUTF8=1 必须——配置文件含中文注释,GBK 会炸)
echo [4/4] 启动 LiteLLM 网关 (:4000)...
start "LiteLLM Gateway" cmd /k "cd /d D:\project\job-copilot && set PYTHONUTF8=1 && set DATABASE_URL=postgresql://postgres@127.0.0.1:5432/litellm && uv run litellm --config litellm_config.yaml --port 4000"

echo.
echo ============================================
echo   全部启动中,稍等 ~15 秒后验证:
echo   管理界面: http://127.0.0.1:4000/ui
echo   登录密码: sk-litellm-local-dev-key
echo ============================================
pause
