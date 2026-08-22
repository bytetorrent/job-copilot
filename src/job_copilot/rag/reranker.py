"""Rerank 工厂：阿里云百炼 DashScope qwen3-rerank。

⭐⭐ 实测踩坑（库本身的 bug，见 spec 2.2 节）：langchain_community 这个版本的
DashScopeRerank，其 pydantic validator（validate_environment）在 client 参数为空时，
【无条件把 model 覆盖成过时的 gte_rerank】（该模型 2026-05-30 停售），完全忽略调用方
传入的 model 参数。解法：显式传 client=dashscope.TextReRank，跳过这段覆盖逻辑。

Rerank endpoint 是 DashScope 原生格式（/api/v1/services/rerank/text-rerank/text-rerank），
不是 OpenAI 兼容路径（后者实测 404）——但这是 dashscope SDK 内部处理的，本文件不用管 URL。
"""
from __future__ import annotations

import os

import dashscope
from langchain_community.document_compressors import DashScopeRerank


def get_reranker(top_n: int = 5) -> DashScopeRerank:
    """构造一个指向 DashScope qwen3-rerank 的 DashScopeRerank。"""
    return DashScopeRerank(
        client=dashscope.TextReRank,  # ⭐ 必须显式传，否则 model 被强制覆盖成 gte_rerank
        model=os.getenv("DASHSCOPE_RERANK_MODEL", "qwen3-rerank"),
        dashscope_api_key=os.environ["DASHSCOPE_API_KEY"],
        top_n=top_n,
    )
