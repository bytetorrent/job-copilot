"""混合检索组装：EnsembleRetriever(BM25+向量) → ContextualCompressionRetriever(rerank)。

全部复用 LangChain 现成组件，不手写 RRF 融合算法（见 spec 2.3 节）。

⭐ 实测踩坑（导入路径，这版 langchain 的包拆分结果）：
EnsembleRetriever / ContextualCompressionRetriever 不在 langchain.retrievers 里，
在 langchain_classic.retrievers（新版 langchain 1.x 把"大杂烩"内容挪去了 langchain_classic）。
"""
from __future__ import annotations

from pathlib import Path

from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_core.documents import Document

from job_copilot.mock_data import MOCK_JOBS
from job_copilot.rag.embeddings import get_embeddings
from job_copilot.rag.index_builder import build_bm25, build_or_load_faiss
from job_copilot.rag.reranker import get_reranker

INDEX_DIR = Path("data/jobs_index")


def build_hybrid_retriever(
    jobs: list[dict] | None = None, top_n: int = 5
) -> ContextualCompressionRetriever:
    """组装完整的混合检索器：两路召回(k=20) → 加权融合 → rerank精排(top_n)。

    构建成本：BM25 免费即时重建；FAISS 命中新鲜度缓存则免费加载，否则要调一次
    embedding API。生产路径应只在进程启动时调用一次（见 jobs_server.py），
    不要每次查询都重新 build。
    """
    jobs = jobs if jobs is not None else MOCK_JOBS
    embeddings = get_embeddings()

    faiss_store = build_or_load_faiss(jobs, INDEX_DIR, embeddings)
    vector_retriever = faiss_store.as_retriever(search_kwargs={"k": 20})

    bm25_retriever = build_bm25(jobs, k=20)

    ensemble = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever], weights=[0.5, 0.5]
    )

    reranker = get_reranker(top_n=top_n)
    return ContextualCompressionRetriever(base_compressor=reranker, base_retriever=ensemble)


def format_results(docs: list[Document]) -> list[dict]:
    """把检索结果的 Document 列表还原成 search_jobs 契约要求的 dict 格式。"""
    return [
        {
            "job_id": d.metadata["job_id"],
            "title": d.metadata["title"],
            "company": d.metadata["company"],
            "city": d.metadata["city"],
            "salary": d.metadata["salary"],
        }
        for d in docs
    ]


def hybrid_search(query: str, top_n: int = 5) -> list[dict]:
    """便捷封装：测试/脚本用，每次调用重新构建检索器（FAISS 部分走缓存不重复计费）。"""
    retriever = build_hybrid_retriever(top_n=top_n)
    docs = retriever.invoke(query)
    return format_results(docs)
