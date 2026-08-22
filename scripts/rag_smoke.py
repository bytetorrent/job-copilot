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

from job_copilot.rag.embeddings import get_embeddings
from job_copilot.rag.reranker import get_reranker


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


def main() -> None:
    test_embeddings()
    test_reranker()
    print("\n" + "=" * 50)
    print("✅ 前2段通过")


if __name__ == "__main__":
    main()
