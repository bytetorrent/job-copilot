# JobCopilot · 求职副驾 Agent

一个基于 LangGraph 的 BOSS直聘找工作 agent：采集岗位、规则粗筛、并行 LLM 评估匹配度、按历史偏好排序、起草打招呼文案，交给人审批。

**核心安全边界：agent 只读岗位信息 + 起草打招呼文案，从不代替人做出投递/发送动作。** 是否联系某家公司，永远由人在审批台上手动点下最后那一步。

## 这个项目在做什么

以一个具体、有真实约束的场景（找工作）为载体，实现一个求职 agent：采集岗位、规则粗筛、并行 LLM 评估、按历史偏好排序、起草打招呼文案、交给人审批。

## 架构一览

```
简历 + 偏好
   ↓
intake ─→ collect ─→ screen(规则粗筛) ─┬→ evaluate_one(job A) ─┐
                                        ├→ evaluate_one(job B) ─┼→ rank ─→ draft ─→ human_review(⏸️ 中断等审批) ─→ finalize
                                        └→ evaluate_one(job N) ─┘
```

- **collect** 节点通过 MCP 协议调用自建的 `jobs-server`（:8101）做岗位检索（BM25 + 向量 + rerank 混合检索）。
- **evaluate_one / finalize** 直接读写图自己的 `Store` 做长期偏好记忆，按 城市/公司/薪资档位 维度累加 approve/reject 计数。偏好是应用私有状态、调用时机由图结构写死，不拆成 MCP server——少一跳网络，也不会多出一个绕过 API 鉴权的入口。
- **human_review** 用 LangGraph 的 `interrupt`/`Command` 机制真正暂停执行，等前端把人的审批决定传回来才继续——不是轮询，是图执行本身挂起。
- 采集侧图只依赖 `search_jobs` / `get_job_detail` 这两个 MCP 工具契约，**采集数据从哪来对图完全透明**（依赖倒置）。岗位语料库放在 `data/real_jobs_*.json`（人工采集，不入库本仓库），加载时按 job_id 去重、归一化字段。

## 工程能力清单

- **HITL 人工审批**：`interrupt` 暂停 → 前端展示打招呼草稿 → 人工 approve/reject → `Command(resume=...)` 续跑。
- **长期记忆**：`Store` 按用户维度持久化偏好信号，下一轮评估会把"你历史上拒绝过这家公司"这类信号拼进 prompt（仅供参考，不做机械否决）；同时用 `Store` 做评估结果缓存（简历+JD 双重哈希做 key，内容不变则跳过重复的 LLM 调用）。
- **RAG 混合检索**：BM25（自定义中英混排分词，修复默认空白分词对"Java/Spring"这类粘连词失效的问题）+ FAISS 向量 + rerank 精排，索引按内容哈希判断新鲜度，命中缓存零 embedding 调用。
- **MCP 检索 server + 可选网关**：检索能力以 MCP server 暴露，默认直连；可选切到 LiteLLM 网关（LLM + MCP 双网关合一），网关模式下的工具名前缀在 client 侧自动剥离，图代码零改动。
- **生产级 API**（`api.py`）：全异步路由、API Key 鉴权 + thread 归属隔离、幂等去重、SSE 断连后台自动续跑、Langfuse 可观测、统一异常处理不泄露内部细节、健康检查端点。
- **前端**（`frontend/`，Vite+React+TS）：发起任务 / 审批台 / 历史与画像 三个页面，SSE 用 `fetch`+`ReadableStream` 手动解析（`EventSource` 不支持 POST）。

## 快速开始

```bash
uv sync                          # 装依赖
cp .env.example .env             # 填好 Kimi / DashScope / (可选)Langfuse 的 key

# 两个服务(按顺序，MCP server 要先起来)
uv run python -m job_copilot.mcp_servers.jobs_server     # :8101
uv run uvicorn job_copilot.api:app --port 8785           # :8785，前端由它托管

# 或者直接双击 start-gateway.bat 一键起两个(Windows)
```

前端单独开发时：

```bash
cd frontend && npm install && npm run dev   # :5173，代理到 :8785
```

运行前需要把人工采集的岗位数据放到 `data/real_jobs_*.json`（这份数据不入库本仓库），jobs-server 才能正常启动；没有语料库时 jobs-server 会直接拒绝启动而不是静默回退。

## 项目结构

```
src/job_copilot/
  graph.py                    # 主图：intake→collect→screen→并行评估→rank→draft→审批→finalize
  mcp_servers/                # jobs-server
  rag/                        # BM25+FAISS 混合检索
  real_data.py, live_scrape.py  # 真实数据源与人工触发的抓取工具
  api.py                      # 生产级 FastAPI 服务
scripts/                      # 回归测试(eval_regression.py)、MCP/网关 smoke test、调试工具
frontend/                     # Vite+React+TS 前端
```

## License

MIT
