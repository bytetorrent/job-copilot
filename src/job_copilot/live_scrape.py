"""Phase 4：人工触发的实时语料刷新。

【定位】这不是"search_jobs"的替代品——search_jobs 永远只查本地静态语料库
（见 jobs_server.py / real_data.py），零网络请求。本模块是那份语料库的**离线更新工具**：
人工点一次"刷新"，才会真的连一次 BOSS 直聘，抓一批新数据存下来；不点就永远不联网。

【和之前手动跑的 CDP 脚本的关系】逻辑完全一样（导航搜索页→解析职位卡片→逐个详情页
抓 JD 全文），只是从"临时脚本"收敛成一个可以从 UI 按钮触发的函数，加了两个之前没有的
安全约束：
1. 节流——同一进程内两次刷新间隔 < MIN_INTERVAL_SECONDS 直接拒绝，把"频率很小"从口头
   约定变成代码约束（见和用户的讨论：代码不知道"我保证很少用"，得由代码自己卡住）。
2. 前置检查——目标 Chrome 调试端口必须已经被人工打开并登录，本模块不做任何登录/账号相关
   操作，登录环节永远留给人工。

【已知限制，别踩坑】
- 只读列表页 + 详情页的当前 DOM，不模拟点击/输入，导航用 Page.navigate（这一步本质上仍是
  程序化导航，不是真人点的——诚实记录，别包装成"纯人工"）。
- salary 字段是字体混淆乱码，这里直接丢弃，同 real_data.py 的处理方式。
- 抓到的新数据写文件后，search_jobs 所在的 jobs_server.py 进程要重启才能重建检索索引
  （它的 _retriever 是模块加载时构建一次的常驻单例）——这是故意的设计取舍，不是 bug：
  低频人工刷新配一次性重启完全够用，没必要为这个场景做热更新。
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import websocket

from job_copilot.real_data import _DATA_DIR, _extract_city, _extract_job_id

CDP_PORT = 9223
MIN_INTERVAL_SECONDS = 60
PAGE_LOAD_WAIT_SECONDS = 8
DETAIL_LOAD_WAIT_SECONDS = 4
LIVE_JOBS_FILE = "real_jobs_live.json"

_LIST_ITEM_JS = r"""(() => {
    const jobs = [];
    document.querySelectorAll('li.job-card-box').forEach(card => {
        const titleEl = card.querySelector('a.job-name');
        const companyEl = card.querySelector('span.boss-name');
        const locationEl = card.querySelector('span.company-location');
        if (!titleEl) return;
        jobs.push({
            title: titleEl.innerText.trim(),
            company: companyEl ? companyEl.innerText.trim() : '',
            location: locationEl ? locationEl.innerText.trim() : '',
            detail_url: titleEl.href || ''
        });
    });
    return JSON.stringify(jobs);
})()"""

_DETAIL_JD_JS = r"""(() => {
    const el = document.querySelector('.job-sec-text');
    return JSON.stringify(el ? el.innerText.trim() : '');
})()"""

_last_refresh_ts = 0.0


class LiveRefreshError(Exception):
    """人工可读的失败原因（节流/连不上调试端口/没登录），直接透传给前端展示。"""


def _cdp_send(ws, id_, method, params=None):
    ws.send(json.dumps({"id": id_, "method": method, "params": params or {}}))
    while True:
        msg = json.loads(ws.recv())
        if msg.get("id") == id_:
            return msg



# ⭐ 实测踩坑：这台机器全局设了 HTTP_PROXY/HTTPS_PROXY(给 agent-browser 用的)，
# urllib 会自动读这两个环境变量，把对 127.0.0.1 的请求也转发给代理——代理转发本地端口
# 失败返回 502，报错看起来像"连不上调试端口"，实际是"请求走错路了"。
# 用空 ProxyHandler 强制这次请求绕开代理，不依赖调用者本地会不会恰好没设代理。
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _find_logged_in_tab() -> dict:
    """找一个已经打开的 zhipin.com 标签页(复用其登录态 cookie，不新开无 cookie 的 tab)。"""
    try:
        with _NO_PROXY_OPENER.open(f"http://127.0.0.1:{CDP_PORT}/json/list", timeout=5) as resp:
            pages = json.loads(resp.read())
    except Exception as e:
        raise LiveRefreshError(
            f"连不上调试端口 127.0.0.1:{CDP_PORT}——请先手动打开并登录那个 Chrome 调试实例"
        ) from e

    candidates = [p for p in pages if p.get("type") == "page" and "zhipin.com" in p.get("url", "")]
    if not candidates:
        raise LiveRefreshError("调试实例里没有找到已打开的 zhipin.com 标签页，请先手动登录并打开一个页面")
    return candidates[0]


def _check_throttle() -> None:
    elapsed = time.time() - _last_refresh_ts
    if elapsed < MIN_INTERVAL_SECONDS:
        raise LiveRefreshError(f"刷新太频繁，请等 {MIN_INTERVAL_SECONDS - elapsed:.0f} 秒后再试")


def _merge_and_save(new_jobs: list[dict]) -> int:
    """按 job_id 去重后追加进 LIVE_JOBS_FILE（已存在的 job_id 跳过，不覆盖旧数据）。"""
    path = _DATA_DIR / LIVE_JOBS_FILE
    existing: list[dict] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    existing_ids = {_extract_job_id(j) for j in existing}

    added = 0
    for job in new_jobs:
        if _extract_job_id(job) in existing_ids:
            continue
        existing.append(job)
        existing_ids.add(_extract_job_id(job))
        added += 1

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    return added


def refresh_from_live(query: str, city_code: str = "100010000") -> dict:
    """人工触发的实时刷新入口：搜索页拿列表 → 逐个新岗位的详情页拿 JD → 合并存盘。

    这是本模块唯一的公开动作，只能由人工从前端按钮或脚本显式调用——不挂在任何
    定时任务/请求处理的隐式路径上。
    """
    global _last_refresh_ts
    _check_throttle()

    tab = _find_logged_in_tab()
    ws = websocket.create_connection(tab["webSocketDebuggerUrl"], timeout=10)
    try:
        _cdp_send(ws, 1, "Runtime.enable")
        _cdp_send(ws, 2, "Page.enable")
        search_url = f"https://www.zhipin.com/web/geek/jobs?query={query}&city={city_code}"
        _cdp_send(ws, 3, "Page.navigate", {"url": search_url})
        time.sleep(PAGE_LOAD_WAIT_SECONDS)

        r = _cdp_send(ws, 4, "Runtime.evaluate", {"expression": _LIST_ITEM_JS, "returnByValue": True})
        list_items = json.loads(r["result"]["result"]["value"])
    finally:
        ws.close()

    # 只给"本地还没有"的新岗位再跳一次详情页拿 JD 全文（省时间，也省对 BOSS 的访问次数）
    known_ids = {_extract_job_id(j) for j in _load_all_known_jobs()}
    to_fetch = [j for j in list_items if _extract_job_id(j) and _extract_job_id(j) not in known_ids]

    enriched: list[dict] = [_fetch_jd_for(item) for item in to_fetch]

    added = _merge_and_save(enriched)
    _last_refresh_ts = time.time()
    return {
        "query": query,
        "list_page_jobs": len(list_items),
        "already_known": len(list_items) - len(to_fetch),
        "newly_fetched": len(to_fetch),
        "added_to_corpus": added,
        "file": str(_DATA_DIR / LIVE_JOBS_FILE),
    }


def _load_all_known_jobs() -> list[dict]:
    from job_copilot.real_data import load_real_jobs

    return load_real_jobs()  # 覆盖所有已注册的语料文件，包括之前手动抓的那批


def _fetch_jd_for(item: dict) -> dict:
    """复用同一个已登录 tab，导航到详情页抓 JD 全文，抓完把 item 补全返回。"""
    tab = _find_logged_in_tab()
    ws = websocket.create_connection(tab["webSocketDebuggerUrl"], timeout=10)
    try:
        _cdp_send(ws, 1, "Runtime.enable")
        _cdp_send(ws, 2, "Page.enable")
        _cdp_send(ws, 3, "Page.navigate", {"url": item["detail_url"]})
        time.sleep(DETAIL_LOAD_WAIT_SECONDS)
        r = _cdp_send(ws, 4, "Runtime.evaluate", {"expression": _DETAIL_JD_JS, "returnByValue": True})
        jd = json.loads(r["result"]["result"]["value"])
    finally:
        ws.close()
    return {**item, "jd": jd}
