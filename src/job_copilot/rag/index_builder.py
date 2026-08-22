"""索引构建器：把 MOCK_JOBS 转成可检索的 FAISS 向量索引 + BM25 关键词索引。

新鲜度策略（见 spec 3.2 节，同 Phase 5 评估缓存的思路）：
- FAISS 需要判断新鲜度——构建它要调 embedding API，有真实成本。用内容哈希对比
  data/jobs_index/manifest.json，一致就 load_local，不一致才重新 embed。
- BM25 不需要——纯本地分词计算，零 API 调用，每次直接重建即可，不用缓存判断。

⭐⭐ 实测踩坑（BM25Retriever 默认分词器对中英混排文本失效）：
langchain 的 BM25Retriever 默认用 `text.split()`（纯空白切分）。中文文本里英文词经常和
中文标点/汉字紧贴无空格，比如"使用 Java/Spring Cloud"会被切成一个词`java/spring`，
"精通 Java、MySQL"会切成`java、mysql`——查询词"Java"永远匹配不上这些粘连 token，
实测过 job-001 用这个默认分词器在纯 BM25 下排到全场倒数第一（比不含 Java 的前端岗还低）。
解法：自定义 `preprocess_func`——正则把连续 ASCII 字母数字当一个 token，中文按单字切分
（轻量级 CJK 处理，不引入 jieba 这类分词库）。
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+|[一-鿿]")


def _tokenize(text: str) -> list[str]:
    """英文/数字按连续串切一个 token，中文按单字切——修复默认空白分词对中英混排失效的问题。"""
    return _TOKEN_PATTERN.findall(text.lower())


def jobs_to_documents(jobs: list[dict]) -> list[Document]:
    """把 MOCK_JOBS 的 dict 列表转成 LangChain Document 列表。

    page_content 拼 title+company+jd 供检索匹配；metadata 携带下游 search_jobs
    需要还原的字段（job_id/title/company/city/salary），检索结果直接从这里取。
    """
    return [
        Document(
            page_content=f"{j['title']} {j['company']} {j['jd']}",
            metadata={
                "job_id": j["job_id"],
                "title": j["title"],
                "company": j["company"],
                "city": j["city"],
                "salary": j["salary"],
            },
        )
        for j in jobs
    ]


def content_hash(jobs: list[dict]) -> str:
    """对岗位语料库内容取确定性哈希，用于判断 FAISS 索引是否需要重建。"""
    raw = "".join(f"{j['job_id']}{j['title']}{j['company']}{j['jd']}" for j in jobs)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def build_or_load_faiss(
    jobs: list[dict], index_dir: Path, embeddings: OpenAIEmbeddings
) -> FAISS:
    """构建或加载 FAISS 索引。内容哈希一致则直接 load_local，跳过重新 embedding。"""
    manifest_path = index_dir / "manifest.json"
    faiss_path = index_dir / "faiss"
    current_hash = content_hash(jobs)

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("content_hash") == current_hash and faiss_path.exists():
            # allow_dangerous_deserialization：新版 langchain 要求显式声明允许反序列化
            # 本地 pickle（第8/28轮"反序列化任意类=攻击面"同一主题，这里索引文件是我们
            # 自己构建的，非外部输入，风险可控）
            return FAISS.load_local(
                str(faiss_path), embeddings, allow_dangerous_deserialization=True
            )

    docs = jobs_to_documents(jobs)
    vs = FAISS.from_documents(docs, embeddings)
    index_dir.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(faiss_path))
    manifest_path.write_text(
        json.dumps({"content_hash": current_hash}, ensure_ascii=False), encoding="utf-8"
    )
    return vs


def build_bm25(jobs: list[dict], k: int = 20) -> BM25Retriever:
    """构建 BM25 关键词检索器。不持久化，每次直接重建（零 API 成本）。

    传自定义 preprocess_func（见模块顶部说明），否则中英混排文本命中率大幅下降。
    """
    docs = jobs_to_documents(jobs)
    bm25 = BM25Retriever.from_documents(docs, preprocess_func=_tokenize)
    bm25.k = k
    return bm25
