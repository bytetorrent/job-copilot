"""验证 FastAPI+SqliteSaver 这套自建壳的并发行为(零 LLM 调用,用人工 sleep 模拟"慢节点")。

用法: uv run uvicorn job_copilot.demo_api_concurrency:app --port 8770
     (另开终端) uv run python scripts/demo_api_concurrency_client.py

要验证的三件事:
1. FastAPI 的同步(def)路由是不是真的丢进线程池了(不阻塞事件循环)?
2. 并发请求打【不同】thread_id,是完全并行,还是被 SqliteSaver 的 threading.Lock 顶到串行?
3. 并发请求打【同一个】thread_id 会发生什么?
"""
from __future__ import annotations

import pathlib
import time
from typing import TypedDict

from fastapi import FastAPI
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver


class S(TypedDict):
    x: int


def slow_node(state: S) -> dict:
    """模拟耗时节点(真实场景是LLM调用)——关键验证点:sleep 期间不该占着 SqliteSaver 的锁。"""
    time.sleep(1.0)
    return {"x": state["x"] + 1}


g = StateGraph(S)
g.add_node("slow", slow_node)
g.add_edge(START, "slow")
g.add_edge("slow", END)

DB = "data/concurrency_test.sqlite"
pathlib.Path(DB).unlink(missing_ok=True)
for suffix in ("-shm", "-wal"):
    pathlib.Path(DB + suffix).unlink(missing_ok=True)

_cp_ctx = SqliteSaver.from_conn_string(DB)
_cp = _cp_ctx.__enter__()
graph = g.compile(checkpointer=_cp)

app = FastAPI()


@app.post("/threads/{thread_id}/runs")
def run(thread_id: str):
    """特意写成同步 def(和 api.py 的写法一致)，验证 FastAPI 会不会丢进线程池。"""
    result = graph.invoke({"x": 0}, config={"configurable": {"thread_id": thread_id}})
    return {"x": result["x"]}


@app.get("/threads/{thread_id}/state")
def get_state(thread_id: str):
    snap = graph.get_state({"configurable": {"thread_id": thread_id}})
    return {"values": snap.values}
