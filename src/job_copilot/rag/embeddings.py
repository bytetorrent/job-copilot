"""Embedding 工厂：阿里云百炼 DashScope，走 OpenAI 兼容端点。

实测踩坑（见 spec 2.1 节）：`OpenAIEmbeddings` 默认用 tiktoken 把文本预分词成
token-id 数组发送（真 OpenAI 端点没问题），但 DashScope 只接受 str/list[str]，
报 "contents is neither str nor list of str"。必须传 check_embedding_ctx_length=False
强制发送原始文本，绕开 tiktoken 预分词路径。

为什么抽一层工厂：仿 llm.py 的模式（第14轮：隔离"调模型"这层）。
"""
from __future__ import annotations

import os

from langchain_openai import OpenAIEmbeddings


def get_embeddings() -> OpenAIEmbeddings:
    """构造一个指向 DashScope qwen3.7-text-embedding 的 OpenAIEmbeddings。"""
    return OpenAIEmbeddings(
        model=os.getenv("DASHSCOPE_EMBEDDING_MODEL", "qwen3.7-text-embedding"),
        base_url=os.environ["DASHSCOPE_EMBEDDING_BASE_URL"],
        api_key=os.environ["DASHSCOPE_API_KEY"],
        dimensions=1024,
        check_embedding_ctx_length=False,
    )
