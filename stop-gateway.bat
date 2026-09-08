@echo off
chcp 65001 >nul
title JobCopilot 一键停止

echo 停止 JobCopilot Web / MCP servers(关闭对应窗口的进程)...
taskkill /FI "WINDOWTITLE eq JobCopilot Web*" /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq MCP jobs-server*" /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq MCP memory-server*" /F >nul 2>&1

echo 完成。(LiteLLM/Postgres 已不在一键栈里,若手动开过要自己关)
pause