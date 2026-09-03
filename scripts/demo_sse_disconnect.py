"""验证 SSE 连接中途断开，服务端的图执行会怎样(零 LLM 调用)。

要验证的核心问题:
1. 客户端断开后，服务端 graph.stream() 是继续往下跑，还是被 Starlette 中断?
2. 不管流还在不在，checkpoint 是不是照样落盘(能不能靠 GET /state 找回真相)?
3. 我们的 /stream 实现有没有支持"断线重连接着看"(SSE 标准的 Last-Event-ID 机制)?

用法: uv run uvicorn demo_sse_disconnect:app --app-dir scripts --port 8771
"""
from __future__ import annotations

import json
import pathlib
import time
from typing import TypedDict

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver


class S(TypedDict):
    step: int
    log: list


def make_node(i: int):
    def node(state: S) -> dict:
        # 服务端打印,不依赖客户端能不能收到——这是观察"执行有没有继续"的唯一真相来源
        print(f"  [服务端] 第{i}步 开始执行... (真实场景这里是一次LLM调用)")
        time.sleep(1.0)
        print(f"  [服务端] 第{i}步 完成，已落 checkpoint")
        return {"step": i, "log": [f"step-{i}-done"]}
    return node


import operator
from typing import Annotated


class S2(TypedDict):
    step: int
    log: Annotated[list, operator.add]


g = StateGraph(S2)
for i in range(1, 6):  # 5步,每步1秒,总共5秒——足够我们在中途断开
    g.add_node(f"n{i}", make_node(i))
g.add_edge(START, "n1")
for i in range(1, 5):
    g.add_edge(f"n{i}", f"n{i+1}")
g.add_edge("n5", END)

DB = "data/sse_disconnect_test.sqlite"
pathlib.Path(DB).unlink(missing_ok=True)
for suffix in ("-shm", "-wal"):
    pathlib.Path(DB + suffix).unlink(missing_ok=True)

_cp_ctx = SqliteSaver.from_conn_string(DB)
_cp = _cp_ctx.__enter__()
graph = g.compile(checkpointer=_cp)

app = FastAPI()


@app.post("/threads/{thread_id}/stream")
def stream_run(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}

    def event_gen():
        for chunk in graph.stream({"step": 0, "log": []}, config=config, stream_mode="updates"):
            print(f"  [服务端] 准备通过SSE推送: {list(chunk.keys())}")
            yield f"data: {json.dumps(chunk, default=str)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/threads/{thread_id}/state")
def get_state(thread_id: str):
    snap = graph.get_state({"configurable": {"thread_id": thread_id}})
    return {"values": snap.values, "next": snap.next}
