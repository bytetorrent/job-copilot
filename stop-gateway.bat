@echo off
chcp 65001 >nul
title JobCopilot 网关栈一键停止

echo 停止 LiteLLM / MCP servers(关闭对应窗口的进程)...
taskkill /FI "WINDOWTITLE eq LiteLLM Gateway*" /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq MCP jobs-server*" /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq MCP memory-server*" /F >nul 2>&1

echo 停止 PostgreSQL...
D:\project\pgsql\pgsql\bin\pg_ctl.exe -D D:\project\pgsql\data stop

echo 完成。
pause
