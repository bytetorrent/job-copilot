"""JobCopilot 生产级 FastAPI 服务。

设计要点:
  1. 全异步路由 + ainvoke/astream(协程并发,不占 OS 线程池,并发密度比线程池高一个数量级)。
  2. API Key 鉴权 + thread_id 加调用者前缀隔离——防止任何人猜到 thread_id 字符串就能读别人数据。
  3. idempotency_key 去重(单进程内存版,简化实现;生产要做跨进程/跨机器去重,
     得换成 Redis/Postgres 唯一约束+CAS,内存 dict 扛不住多进程/多机器)。
  4. 统一异常处理:500 只回 request_id,详情进日志,不泄露内部 stack trace。
  5. SSE 断连后台自动续跑:客户端断开不代表图该停,finally 里检测非正常结束，
     后台任务兜底把图跑完,不依赖客户端还在不在看。
  6. 挂 Langfuse CallbackHandler 做可观测(.env 里配好 key 即生效,没配就静默跳过)。
  7. 显式设置 recursion_limit 兜底。
  8. /healthz 健康检查端点。
  9. lifespan 里建一次 JobCopilotMCP()，放进每次请求的 config["configurable"]——
     图的 collect/evaluate_one/finalize 节点靠这个连到 jobs-server(:8101)/
     memory-server(:8102)，这两个 MCP server 必须先起来(start-gateway.bat 是这个顺序)。

两个从 demo 阶段就踩出来、一直保留的坑(教训没有过时):
  - _coerce_input(): JSON dict → pydantic 对象强转(TypedDict 不做运行时校验)。
  - load_dotenv() 必须在模块顶层显式调用(FastAPI app 没有"入口脚本"概念)。

⚠️ 明确没做、这台机器没法测的(如实标注,不是漏做而是环境限制):
  - PostgresSaver/PostgresStore —— 多worker/多机器部署的硬性要求,但本机没有 Docker/Postgres 实例,
    写成可通过 CHECKPOINT_BACKEND 环境变量切换、但从未实际跑通验证过
  - 真正的分布式限流 —— 该交给网关层(Kong/Envoy AI Gateway那类),不是应用代码该管的事
  - 多进程/多机器编排(uvicorn --workers/K8s)—— 部署层问题,不是这个文件的职责范围
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

# ⭐ 第三个真实踩到的坑(v2联调才暴露):Windows 控制台默认 GBK 编码，节点代码里的
# print(f"✅可发送") 这类 emoji 输出会导致 UnicodeEncodeError 直接把请求打成 500。
# 所有独立脚本顶部都有这行防御代码，api.py 作为 FastAPI 模块之前从来没加过——
# 又一个"脚本习惯性做了、服务化时被漏掉"的例子，和 load_dotenv() 是同一类问题。
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from langfuse import get_client
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite.aio import AsyncSqliteStore
from langgraph.types import Command

from job_copilot.graph import build_graph
from job_copilot.mcp_client import JobCopilotMCP
from job_copilot.models import JobPreferences, ResumeProfile

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("job_copilot.api")

# ---------- 配置(环境变量驱动，不写死) ----------

CHECKPOINT_BACKEND = os.getenv("CHECKPOINT_BACKEND", "sqlite")  # sqlite | postgres(⚠️未实测)
CHECKPOINT_DB = os.getenv("CHECKPOINT_DB", "data/api_v2_checkpoints.sqlite")
STORE_DB = os.getenv("STORE_DB", "data/api_v2_store.sqlite")
API_KEYS = {k for k in os.getenv("API_KEYS", "").split(",") if k}  # 空 = 鉴权关闭(本地开发模式)
DEFAULT_RECURSION_LIMIT = int(os.getenv("RECURSION_LIMIT", "50"))

_state: dict[str, Any] = {}
_seen_idempotency_keys: dict[str, float] = {}  # 简化版幂等去重(单进程内存,生产要换共享存储)
_IDEMPOTENCY_TTL = 600  # 10分钟内同 key 视为重复


# ---------- 生命周期:异步 checkpointer + store ----------

@asynccontextmanager
async def lifespan(app: FastAPI):
    if CHECKPOINT_BACKEND == "postgres":
        # ⚠️ 这条分支写了但从没跑通过 —— 本机没有 Docker/Postgres,没法验证。
        # 需要额外装 langgraph-checkpoint-postgres + psycopg[binary,pool]。
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from langgraph.store.postgres.aio import AsyncPostgresStore

        cp_ctx = AsyncPostgresSaver.from_conn_string(CHECKPOINT_DB)
        store_ctx = AsyncPostgresStore.from_conn_string(STORE_DB)
    else:
        cp_ctx = AsyncSqliteSaver.from_conn_string(CHECKPOINT_DB)
        store_ctx = AsyncSqliteStore.from_conn_string(STORE_DB)

    cp = await cp_ctx.__aenter__()
    store = await store_ctx.__aenter__()
    await store.setup()

    _state["graph"] = build_graph().compile(checkpointer=cp, store=store)
    _state["store"] = store   # 供 /api/preferences 直接读(偏好画像页)
    _state["cp_ctx"] = cp_ctx
    _state["store_ctx"] = store_ctx
    # 图的 collect/evaluate_one/finalize 节点从 config["configurable"]["mcp_client"]
    # 读这个对象——构造本身不联网(见 mcp_client.py 注释:session 按需建立)，可以放心在
    # lifespan 里建一次全局复用。真正建连接发生在第一次 call_tool 时，届时 jobs-server(:8101)/
    # memory-server(:8102) 必须已经在跑(start-gateway.bat 本来就是这个启动顺序)。
    _state["mcp_client"] = JobCopilotMCP()
    # 挂上 Langfuse CallbackHandler(旁路观测,不改执行)。
    # handler 无状态可复用，全局一个实例即可，每次请求靠 config.metadata 里的 session_id/tags 区分。
    _state["langfuse_handler"] = LangfuseCallbackHandler()

    if not API_KEYS:
        logger.warning("[api] API_KEYS 未设置 —— 鉴权处于关闭状态(仅限本地开发!)")
    logger.info(f"[api] 就绪: backend={CHECKPOINT_BACKEND} checkpoint={CHECKPOINT_DB}")

    yield

    await cp_ctx.__aexit__(None, None, None)
    await store_ctx.__aexit__(None, None, None)
    get_client().flush()  # 批量异步上报的 Langfuse 客户端，退出前必须 flush，否则最后一批 trace 会丢
    logger.info("[api] 已优雅关闭")


app = FastAPI(title="JobCopilot Agent Server (production-grade FastAPI, no license)", lifespan=lifespan)

# Phase 12:开发期前端(Vite dev server :5173)跨域访问;生产模式前端 dist 由本服务托管,同源无需跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- 鉴权 + thread 归属隔离 ----------

def verify_api_key(x_api_key: str | None = Header(default=None)) -> str:
    """⭐ 补上一次发现的安全缺口:没有这层，任何人猜到 thread_id 字符串就能读别人的数据。"""
    if not API_KEYS:
        return "anonymous"  # 本地开发模式，鉴权关闭
    if x_api_key not in API_KEYS:
        raise HTTPException(401, "invalid or missing X-API-Key header")
    return x_api_key


def scoped_thread_id(raw_thread_id: str, api_key: str) -> str:
    """把调用者身份编进 thread_id 前缀——不是"美化",是实际的多租户隔离边界。"""
    return f"{api_key}:{raw_thread_id}"


def _traced_config(tid: str) -> dict:
    """统一构造带 Langfuse 观测的 config——thread_id(执行层) 和 langfuse_session_id(观测层)
    刻意用同一个值，方便在 Langfuse UI 里按 tid 直接搜到这次运行的完整 trace(两者语义不同,
    但这里让它们数值相同只是为了排查方便，不是说它们是一回事)。"""
    return {
        "callbacks": [_state["langfuse_handler"]],
        "configurable": {"thread_id": tid, "mcp_client": _state["mcp_client"]},
        "recursion_limit": DEFAULT_RECURSION_LIMIT,
        "metadata": {"langfuse_session_id": tid, "langfuse_tags": ["api-v2"]},
    }


# ---------- 统一错误处理:不泄露内部细节 ----------

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    request_id = str(uuid.uuid4())
    logger.exception(f"[{request_id}] 未捕获异常: {request.method} {request.url.path}")
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "request_id": request_id},
    )


# ---------- 健康检查 ----------

@app.get("/healthz")
async def healthz():
    return {"status": "healthy", "backend": CHECKPOINT_BACKEND}


# ---------- Phase 12 新增:前端需要的读接口 ----------

@app.get("/api/threads")
async def list_threads(api_key: str = Depends(verify_api_key)):
    """列出当前调用者名下的所有 thread(历史记录页用)。

    契约:checkpointer 没有官方的"列出所有 thread"接口——直接查 sqlite 的 checkpoints 表
    拿 DISTINCT thread_id,再逐个 aget_state 补状态(规模小,演示级做法;
    生产应该建一张自己的 run 登记表,不该扫 checkpoint 存储)。
    归属隔离:只返回带当前 api_key 前缀的 thread,返回时剥掉前缀。
    """
    import aiosqlite  # langgraph-checkpoint-sqlite 的既有依赖,直接复用

    prefix = f"{api_key}:"
    threads = []
    async with aiosqlite.connect(f"file:{CHECKPOINT_DB}?mode=ro", uri=True) as db:
        rows = await db.execute_fetchall(
            "SELECT DISTINCT thread_id FROM checkpoints ORDER BY thread_id"
        )
    for (raw_tid,) in rows:
        if not raw_tid.startswith(prefix):
            continue  # 别人的 thread,不可见
        snap = await _state["graph"].aget_state({"configurable": {"thread_id": raw_tid}})
        threads.append({
            "thread_id": raw_tid[len(prefix):],
            "next": list(snap.next),
            "has_pending_interrupt": bool(snap.tasks) and any(t.interrupts for t in snap.tasks),
            "approved_job_ids": snap.values.get("approved_job_ids", []),
            "drafts_count": len(snap.values.get("drafts", [])),
            "evals_count": len(snap.values.get("evaluations", [])),
        })
    return {"threads": threads}


@app.get("/api/preferences")
async def get_preferences(user_id: str = "demo-user", api_key: str = Depends(verify_api_key)):
    """从 Store 读偏好画像(历史页用)。"""
    store = _state["store"]
    items = await store.asearch(("preferences", user_id))
    return {
        "user_id": user_id,
        "signals": [
            {
                "key": item.key,
                **item.value,
            }
            for item in items
        ],
    }


class LiveRefreshRequest(BaseModel):
    query: str
    city_code: str = "100010000"  # 全国，见 BOSS 直聘 city 参数编码


@app.post("/api/live-refresh")
def live_refresh(req: LiveRefreshRequest, api_key: str = Depends(verify_api_key)):
    """⚠️ 人工触发的语料库刷新——会真的连一次 BOSS 直聘(通过用户手动登录、开着调试端口的
    Chrome)，不是查本地缓存。跟其余接口的定位完全不同，别在自动化流程里调用它。

    契约（跟用户明确讨论过、写进 live_scrape.py 模块文档的三条约束）：
    1. 只由人在前端点按钮触发，不挂在任何定时任务/隐式路径上；
    2. 节流(live_scrape.MIN_INTERVAL_SECONDS)——代码层面卡住频率，不靠自觉；
    3. 不做登录相关操作，调试端口的 Chrome 必须已经是人工登录好的状态。

    ⭐ 这里特意用同步 def 而不是 async def：函数体全是阻塞的 CDP/websocket 调用
    （单次 8-40+ 秒，取决于新岗位数量），FastAPI 对同步路由会自动扔进线程池执行，
    不会卡住服务事件循环里其他并发请求(比如别人的 SSE 流)。这是 Phase 10 那次
    "sync vs async 路由"结论的直接应用：I/O 密集且不可控时长的调用，别硬塞进 async def。
    """
    from job_copilot.live_scrape import LiveRefreshError, refresh_from_live

    try:
        return refresh_from_live(req.query, req.city_code)
    except LiveRefreshError as e:
        raise HTTPException(429, str(e)) from e


# ---------- 请求模型 ----------

class RunRequest(BaseModel):
    input: dict | None = None
    resume: Any = None
    idempotency_key: str | None = None  # 恢复类请求建议带上，防并发重复处理


def _coerce_input(data: dict) -> dict:
    """⭐ 契约坑:HTTP JSON body 是普通 dict，
    但节点代码期待 ResumeProfile/JobPreferences 这两个 pydantic 类型——TypedDict 不做运行时强转。
    """
    data = dict(data)
    if isinstance(data.get("resume"), dict):
        data["resume"] = ResumeProfile(**data["resume"])
    if isinstance(data.get("preferences"), dict):
        data["preferences"] = JobPreferences(**data["preferences"])
    return data


def _payload(req: RunRequest):
    if req.resume is not None:
        return Command(resume=req.resume)
    if req.input is not None:
        return _coerce_input(req.input)
    raise HTTPException(400, "必须提供 input(首次) 或 resume(恢复) 之一")


def _check_idempotency(req: RunRequest, tid: str) -> None:
    """简化版幂等去重（单进程内存，仅供演示这个机制怎么生效——生产要换 Redis SETNX 或
    Postgres 唯一约束 + CAS，内存 dict 扛不住多进程/多机器）。"""
    if req.resume is None or req.idempotency_key is None:
        return
    key = f"{tid}:{req.idempotency_key}"
    now = time.time()
    # 顺手清理过期条目，防止内存无限增长
    for k in [k for k, ts in _seen_idempotency_keys.items() if now - ts > _IDEMPOTENCY_TTL]:
        _seen_idempotency_keys.pop(k, None)
    if key in _seen_idempotency_keys:
        raise HTTPException(409, "duplicate request (idempotency_key already processed)")
    _seen_idempotency_keys[key] = now


# ---------- Runs ----------

@app.post("/threads/{thread_id}/runs")
async def create_run(
    thread_id: str, req: RunRequest, api_key: str = Depends(verify_api_key)
):
    tid = scoped_thread_id(thread_id, api_key)
    _check_idempotency(req, tid)

    graph = _state["graph"]
    config = _traced_config(tid)
    result = await graph.ainvoke(_payload(req), config=config)

    if "__interrupt__" in result:
        return {"status": "interrupted", "interrupt": result["__interrupt__"][0].value}
    return {"status": "completed", "output": result}


@app.get("/threads/{thread_id}/state")
async def get_thread_state(thread_id: str, api_key: str = Depends(verify_api_key)):
    tid = scoped_thread_id(thread_id, api_key)
    graph = _state["graph"]
    snap = await graph.aget_state({"configurable": {"thread_id": tid}})

    has_interrupt = bool(snap.tasks) and any(t.interrupts for t in snap.tasks)
    return {
        "values": snap.values,
        "next": snap.next,
        "has_pending_interrupt": has_interrupt,
    }


async def _finish_in_background(tid: str, config: dict) -> None:
    """SSE 客户端断连后的兜底:不管有没有人在看，把图跑完，不留永久卡住的孤儿执行。"""
    graph = _state["graph"]
    try:
        logger.info(f"[stream-recover] thread={tid} 后台续跑中...")
        await graph.ainvoke(None, config=config)
        logger.info(f"[stream-recover] thread={tid} 已跑完")
    except Exception:
        logger.exception(f"[stream-recover] thread={tid} 后台续跑失败")


@app.post("/threads/{thread_id}/stream")
async def stream_run(
    thread_id: str, req: RunRequest, api_key: str = Depends(verify_api_key)
):
    tid = scoped_thread_id(thread_id, api_key)
    _check_idempotency(req, tid)

    graph = _state["graph"]
    config = _traced_config(tid)
    payload = _payload(req)

    async def event_gen():
        completed_normally = False
        try:
            async for chunk in graph.astream(payload, config=config, stream_mode="updates"):
                yield f"data: {json.dumps(chunk, default=str, ensure_ascii=False)}\n\n"
            completed_normally = True
            yield "event: done\ndata: {}\n\n"
        finally:
            # ⭐ SSE 断连实测过的教训:同步版会"多跑一步就永久卡住"。
            # 这里不管是正常走完、还是被提前 GeneratorExit(客户端断连)打断，
            # 只要不是正常完成，就丢一个后台任务保证图执行不会孤儿悬空。
            if not completed_normally:
                logger.warning(f"[stream] thread={tid} 流被提前中断，安排后台续跑")
                asyncio.create_task(_finish_in_background(tid, config))

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# ---------- Phase 12:生产模式托管前端构建产物 ----------
# 契约:必须挂在所有 API 路由之后——Starlette 按注册顺序匹配,先注册的先赢,
# 挂最后表示"只有 /threads/* /healthz /api/* 都没匹配上的请求才落到静态文件"。
# 前端开发期用 Vite dev server(:5173,走 CORS),这个挂载只在 build 之后的生产模式生效。
import pathlib

_frontend_dist = pathlib.Path(__file__).parent.parent.parent / "frontend" / "dist"
if _frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(_frontend_dist), html=True), name="frontend")
    logger.info(f"[api] 前端静态托管已挂载: {_frontend_dist}")
