"""手动构建/刷新岗位语料库的 FAISS 索引。

平时不需要手动跑——jobs_server.py 启动时会自动检查新鲜度并按需构建。
这个脚本用于：① 首次部署前预热索引（避免 server 首次请求时才现算，拖慢首个请求）
② 手动确认某次 MOCK_JOBS 改动后索引确实重建了（打印 hash 变化）
③ CI 里可以单独跑这一步，和"启动服务"解耦

用法：uv run python scripts/build_job_index.py
"""
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from dotenv import load_dotenv
load_dotenv()

from job_copilot.mock_data import MOCK_JOBS
from job_copilot.rag.embeddings import get_embeddings
from job_copilot.rag.index_builder import build_or_load_faiss, content_hash

INDEX_DIR = Path("data/jobs_index")


def main() -> None:
    print(f"岗位语料库：{len(MOCK_JOBS)} 条")
    print(f"内容哈希：{content_hash(MOCK_JOBS)[:16]}...")

    embeddings = get_embeddings()
    vs = build_or_load_faiss(MOCK_JOBS, INDEX_DIR, embeddings)
    print(f"✅ FAISS 索引就绪：{INDEX_DIR / 'faiss'}")
    print(f"   （若上面没有新的 embedding API 调用日志，说明命中了新鲜度缓存）")

    # 简单抽查一次检索，确认索引真的可用
    results = vs.similarity_search("AI Agent开发", k=1)
    print(f"✅ 抽查检索：query='AI Agent开发' → {results[0].metadata['job_id']}")


if __name__ == "__main__":
    main()
