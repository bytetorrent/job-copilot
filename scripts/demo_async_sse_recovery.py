"""验证 api.py v2 新加的机制:async 版 SSE 断连后，finally 块 + 后台任务是否真的把图跑完。

对照 v1 的同步版实验(那次是"多跑一步就永久卡住")，这次验证 v2 的 async 版本
是否修复了这个问题——client 断连后，graph 应该自己在后台跑完，不需要人工介入。
"""
from __future__ import annotations

import asyncio
import json
import pathlib
import time
from typing import Annotated, TypedDict
import operator

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


class S(TypedDict):
    step: int
    log: Annotated[list, operator.add]


def make_node(i: int):
    async def node(state: S) -> dict:
        print(f"  [服务端] 第{i}步 开始执行...", flush=True)
        await asyncio.sleep(1.0)
        print(f"  [服务端] 第{i}步 完成", flush=True)
        return {"step": i, "log": [f"step-{i}-done"]}
    return node


g = StateGraph(S)
for i in range(1, 6):
    g.add_node(f"n{i}", make_node(i))
g.add_edge(START, "n1")
for i in range(1, 5):
    g.add_edge(f"n{i}", f"n{i + 1}")
g.add_edge("n5", END)

DB = "data/async_recovery_test.sqlite"
pathlib.Path(DB).unlink(missing_ok=True)
for suffix in ("-shm", "-wal"):
    pathlib.Path(DB + suffix).unlink(missing_ok=True)

_state: dict = {}
app = FastAPI()


@app.on_event("startup")
async def startup():
    cp_ctx = AsyncSqliteSaver.from_conn_string(DB)
    cp = await cp_ctx.__aenter__()
    _state["cp_ctx"] = cp_ctx
    _state["graph"] = g.compile(checkpointer=cp)


async def _finish_in_background(tid: str, config: dict):
    print(f"  [后台续跑] thread={tid} 开始接管...", flush=True)
    await _state["graph"].ainvoke(None, config=config)
    print(f"  [后台续跑] thread={tid} 已跑完", flush=True)


@app.post("/threads/{thread_id}/stream")
async def stream_run(thread_id: str):
    graph = _state["graph"]
    config = {"configurable": {"thread_id": thread_id}}

    async def event_gen():
        completed_normally = False
        try:
            async for chunk in graph.astream({"step": 0, "log": []}, config=config, stream_mode="updates"):
                yield f"data: {json.dumps(chunk, default=str)}\n\n"
            completed_normally = True
            yield "event: done\ndata: {}\n\n"
        finally:
            if not completed_normally:
                print(f"  [服务端] 检测到流被提前中断(GeneratorExit/异常)，安排后台续跑", flush=True)
                asyncio.create_task(_finish_in_background(thread_id, config))

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/threads/{thread_id}/state")
async def get_state(thread_id: str):
    snap = await _state["graph"].aget_state({"configurable": {"thread_id": thread_id}})
    return {"values": snap.values, "next": snap.next}
