"""Phase 9 RAG 冒烟测试：分层验证 embedding → rerank → 索引 → 混合检索，全程真实 API 调用
（DashScope 计费很便宜，不烧 Kimi 配额）。

用法：uv run python scripts/rag_smoke.py
"""
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from dotenv import load_dotenv
load_dotenv()

import shutil
from pathlib import Path

from job_copilot.mock_data import MOCK_JOBS
from job_copilot.rag.embeddings import get_embeddings
from job_copilot.rag.index_builder import (
    build_bm25,
    build_or_load_faiss,
    content_hash,
    jobs_to_documents,
)
from job_copilot.rag.reranker import get_reranker
from job_copilot.rag.retriever import hybrid_search

_TEST_INDEX_DIR = Path("data/_rag_smoke_index")


def test_embeddings() -> None:
    print("\n=== 测试1：Embedding 工厂 ===")
    emb = get_embeddings()
    vecs = emb.embed_documents(["AI Agent 开发工程师", "前端 React 工程师"])
    assert len(vecs) == 2, f"期望2个向量，实际{len(vecs)}"
    assert len(vecs[0]) == 1024, f"期望1024维，实际{len(vecs[0])}维"
    print(f"✅ 返回 {len(vecs)} 个向量，维度={len(vecs[0])}")


def test_reranker() -> None:
    print("\n=== 测试2：Rerank 工厂（验证 client= 绕过 model 覆盖 bug 生效）===")
    reranker = get_reranker(top_n=2)
    assert reranker.model == "qwen3-rerank", (
        f"model 应为 qwen3-rerank，实际={reranker.model}——"
        f"说明 client= 绕过没生效，被 validator 覆盖成 gte_rerank 了"
    )
    docs = ["AI Agent开发工程师，熟悉LangChain", "前端React工程师"]
    results = reranker.rerank(docs, "找一个Agent开发岗位")
    assert len(results) == 2, f"期望2条结果，实际{len(results)}"
    print(f"✅ model={reranker.model}，rerank返回{len(results)}条，结果={results}")


def test_index_builder() -> None:
    print("\n=== 测试3：索引构建器（jobs_to_documents / content_hash / FAISS / BM25）===")

    docs = jobs_to_documents(MOCK_JOBS)
    assert len(docs) == len(MOCK_JOBS), f"期望{len(MOCK_JOBS)}个Document，实际{len(docs)}"
    assert docs[0].metadata["job_id"] == MOCK_JOBS[0]["job_id"]
    print(f"✅ jobs_to_documents 转出 {len(docs)} 个 Document，metadata 携带 job_id")

    h1 = content_hash(MOCK_JOBS)
    h2 = content_hash(MOCK_JOBS)
    assert h1 == h2, "同样内容的哈希应该相同"
    h3 = content_hash(MOCK_JOBS[:-1])
    assert h1 != h3, "内容变化后哈希应该不同"
    print(f"✅ content_hash 确定性且对内容变化敏感：{h1[:12]}...")

    # 清理旧的测试索引目录，确保第一次是"冷启动构建"
    if _TEST_INDEX_DIR.exists():
        shutil.rmtree(_TEST_INDEX_DIR)

    emb = get_embeddings()
    vs1 = build_or_load_faiss(MOCK_JOBS, _TEST_INDEX_DIR, emb)
    manifest_path = _TEST_INDEX_DIR / "manifest.json"
    assert manifest_path.exists(), "首次构建后应该写出 manifest.json"
    print("✅ 首次构建：FAISS 索引 + manifest.json 已写盘")

    # 第二次调用：内容没变，应该走 load_local，不重新调 embedding API
    # ⭐ pydantic 模型禁止实例级属性赋值（会报 "object has no field"），monkeypatch
    # 必须打在类上，而不是实例上——这是 pydantic BaseModel 和普通 Python 对象的差异
    EmbeddingsClass = type(emb)
    original_embed_documents = EmbeddingsClass.embed_documents

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("内容没变时不应该重新调用 embedding API")

    EmbeddingsClass.embed_documents = _fail_if_called
    try:
        vs2 = build_or_load_faiss(MOCK_JOBS, _TEST_INDEX_DIR, emb)
        print("✅ 二次调用命中新鲜度检查，跳过重新 embedding（没有触发 AssertionError）")
    finally:
        EmbeddingsClass.embed_documents = original_embed_documents

    results = vs1.similarity_search("AI Agent智能体开发", k=2)
    assert len(results) == 2
    print(f"✅ FAISS 相似度检索返回 {len(results)} 条结果")

    bm25 = build_bm25(MOCK_JOBS, k=3)
    bm25_results = bm25.invoke("Java")
    # 断言写法说明：不强求"job-001(资深Java岗)排第一"——BM25 按词频/文档长度归一化打分，
    # job-001 是长文档(Java只占其中一小部分)，job-005 是短文档(几乎全篇讲Java)，
    # 后者天然分数更高，这是算法的合理特性(不是bug)，也正是后面要接rerank语义精排的原因。
    # 这里只验证"分词器修复生效"：返回的 top1 结果原文必须真的含 java，而不是随便返回不相关岗位。
    top1_text = bm25_results[0].page_content.lower()
    assert "java" in top1_text, f"BM25分词修复应生效，top1应含java，实际={bm25_results[0].metadata['job_id']}"
    java_job_ids = {"job-001", "job-005", "job-006"}
    matched = {d.metadata["job_id"] for d in bm25_results} & java_job_ids
    assert matched, f"3条结果里应至少有一个真实含Java的岗位，实际={[d.metadata['job_id'] for d in bm25_results]}"
    print(f"✅ BM25 关键词检索'Java'：top1={bm25_results[0].metadata['job_id']}，含Java的岗位命中={matched}")

    shutil.rmtree(_TEST_INDEX_DIR, ignore_errors=True)


def test_hybrid_search_end_to_end() -> None:
    print("\n=== 测试4：端到端混合检索（BM25+向量+rerank）===")
    results = hybrid_search("想找Agent智能体相关的岗位", top_n=3)
    assert len(results) > 0, "应该返回至少一条结果"
    assert results[0]["job_id"] == "job-002", (
        f"query 明确指向 Agent 岗位，第一名应该是 job-002，实际={results[0]['job_id']}"
    )
    for r in results:
        assert {"job_id", "title", "company", "city", "salary"} <= set(r), f"字段缺失: {r}"
    print(f"✅ 端到端检索：query='想找Agent智能体相关的岗位' → 第一名={results[0]['job_id']}({results[0]['title']})")
    print(f"   完整结果: {[r['job_id'] for r in results]}")


def main() -> None:
    test_embeddings()
    test_reranker()
    test_index_builder()
    test_hybrid_search_end_to_end()
    print("\n" + "=" * 50)
    print("✅ 全部4段通过")


if __name__ == "__main__":
    main()
