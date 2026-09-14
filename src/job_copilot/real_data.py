"""真实岗位数据源：人工辅助采集产出的语料。

【采集方式】人工在已登录的 BOSS 直聘页面上手动浏览，用 raw CDP 脚本（非 Playwright/
agent-browser 这类自动化库，navigator.webdriver 实测为 false）读取当前标签页 DOM，
解析成结构化 JSON 存到 data/real_jobs_*.json。全程零自动导航/自动翻页——每次搜索、
每次翻页都是人工在浏览器里点的，脚本只做"读取当前页面内容"这一件事。

【已知数据质量问题（抓取产物固有限制，不是解析 bug，别在下游"修"它】
1. salary 字段抓到的是乱码：BOSS 对薪资数字做了字体混淆反爬（PUA 私有区 Unicode，
   U+E0xx 一段），网页用自定义字体把这些编码点渲染成看起来像数字的字形，但 innerText
   拿到的是编码点本身，不是真实数字。这里直接丢弃该字段（置空字符串），不传给下游——
   把乱码塞进 LLM prompt 只会污染评估，不会恢复出真实薪资。
2. job_id 有空值/重复：同一岗位可能因"推荐"卡片重复出现在列表里，或者标题里的 <a>
   结构稍有不同导致原始抓取脚本的正则没命中。这里统一从 detail_url 重新提取，
   按 job_id 去重（后出现的丢弃，因为列表页通常置顶的是更相关的那次出现）。

【和下游检索层的关系】
本文件只负责"把人工采集的原始抓取产物归一化成下游要求的 dict 形状"
（job_id/title/company/city/salary/jd），检索逻辑（BM25/向量/rerank）在 rag/ 里，
不依赖本文件的来源细节——这正是 jobs_server.py 的检索层不用动的原因。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

_DATA_DIR = Path(__file__).parent.parent.parent / "data"
_ID_RE = re.compile(r"/job_detail/([a-zA-Z0-9]+)\.html")

# 人工采集产出的文件名，按需增补（每次新采集一批关键词/城市就加一个文件名）。
# real_jobs_live.json 由 live_scrape.refresh_from_live() 追加写入。
REAL_JOB_FILES = ["real_jobs_agent_full.json", "real_jobs_live.json"]


def _extract_job_id(item: dict) -> str:
    """统一从 detail_url 提取 job_id，不信任抓取脚本当时写入的 job_id 字段。"""
    m = _ID_RE.search(item.get("detail_url", ""))
    return m.group(1) if m else (item.get("job_id") or "")


def _extract_city(location: str) -> str:
    """'深圳·南山区·科技园' → '深圳'；location 为空则返回空串（下游 screen() 是 fail-open）。"""
    return location.split("·")[0].strip() if location else ""


def load_real_jobs(files: list[str] | None = None) -> list[dict]:
    """加载一个或多个人工采集文件，按 job_id 去重，归一化成下游要求的 dict 形状。"""
    seen: dict[str, dict] = {}
    for name in files if files is not None else REAL_JOB_FILES:
        path = _DATA_DIR / name
        if not path.exists():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        for item in raw:
            job_id = _extract_job_id(item)
            if not job_id or job_id in seen:
                continue  # 跳过：提取不到 id，或者已经见过（去重）
            seen[job_id] = {
                "job_id": job_id,
                "title": item.get("title", ""),
                "company": item.get("company", ""),
                "city": _extract_city(item.get("location", "")),
                "salary": "",  # ⚠️ 见模块 docstring：字体混淆反爬，原始值不可用
                "jd": item.get("jd", ""),
            }
    return list(seen.values())


def active_jobs() -> list[dict]:
    """运行时数据源入口：只认人工采集的真实岗位，没有就直接报错。

    这个设计取舍是故意的：与其静默回退到一份可能误导结果的假数据（mock 岗位的公司名/
    内容都是编的，但格式上看不出"这是假的"，LLM 照样会认真评估），不如让缺失数据这个
    事实直接暴露出来——jobs-server 启动失败、报清晰的错误，比"安安静静给你一份假结果"好。
    """
    real = load_real_jobs()
    if not real:
        raise RuntimeError(
            f"没有可用的岗位语料库——{_DATA_DIR} 下缺少 real_jobs_*.json 文件。"
            "先用 live_scrape.refresh_from_live() 或手动补一份人工采集的数据再启动。"
        )
    return real
