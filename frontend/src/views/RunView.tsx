import { useState } from "react";
import { api } from "../api";

interface StreamEvent {
  node: string;
  keys: string[];
  at: string;
}

export function RunView() {
  const [threadId, setThreadId] = useState("");
  const [running, setRunning] = useState(false);
  const [events, setEvents] = useState<StreamEvent[]>([]);
  const [status, setStatus] = useState<string>("");
  const [error, setError] = useState<string>("");

  // 简历——用户自己填，不再有写死的演示数据兜底
  const [currentRole, setCurrentRole] = useState("");
  const [yearsExp, setYearsExp] = useState("");
  const [skills, setSkills] = useState("");
  const [highlights, setHighlights] = useState("");
  const [preferredTitles, setPreferredTitles] = useState("");

  // 求职偏好——collect 节点(graph.py)把 required_titles 逐个当 query 传给 MCP search_jobs
  const [keywords, setKeywords] = useState("");
  const [cities, setCities] = useState("");
  const [minSalary, setMinSalary] = useState("");
  const [excludes, setExcludes] = useState("");

  function splitCsv(s: string): string[] {
    return s.split(",").map((x) => x.trim()).filter(Boolean);
  }

  function validate(): string | null {
    if (!currentRole.trim()) return "当前岗位必填";
    if (!yearsExp.trim() || isNaN(Number(yearsExp))) return "工作年限必填，且必须是数字";
    if (!splitCsv(keywords).length) return "搜索关键词至少填一个";
    return null;
  }

  async function start() {
    const err = validate();
    if (err) {
      setError(err);
      return;
    }
    setError("");
    setEvents([]);
    setRunning(true);
    // thread_id 由客户端生成——业务上有语义的 id,方便排查(对应 api 笔记"threadid 谁定"的讨论)
    const tid = `web-${Date.now()}`;
    setThreadId(tid);
    try {
      const input = {
        user_id: "demo-user",
        resume: {
          years_experience: Number(yearsExp),
          current_role: currentRole.trim(),
          skills: splitCsv(skills),
          highlights: splitCsv(highlights),
          preferred_titles: splitCsv(preferredTitles),
        },
        preferences: {
          cities: splitCsv(cities),
          min_salary_k: minSalary.trim() && !isNaN(Number(minSalary)) ? Number(minSalary) : 0,
          exclude_keywords: splitCsv(excludes),
          required_titles: splitCsv(keywords),
        },
        job_ids: [],
        jobs: [], screened: [], evaluations: [], ranked: [],
        drafts: [], human_decisions: {}, approved_job_ids: [],
      };
      setStatus("running");
      await api.streamRun(tid, input, (chunk) => {
        // 每条 SSE data 是一个 {节点名: 增量} 的 dict
        for (const [node, update] of Object.entries(chunk)) {
          setEvents((prev) => [...prev, {
            node,
            keys: update && typeof update === "object" ? Object.keys(update as object) : [],
            at: new Date().toLocaleTimeString(),
          }]);
        }
      });
      setStatus("done(或在中断点暂停——去审批台看看)");
    } catch (e) {
      setError(String(e));
      setStatus("failed");
    } finally {
      setRunning(false);
    }
  }

  // ---------- 实时刷新语料库(独立于上面的"开始一次求职流程"，故意分开) ----------
  const [refreshQuery, setRefreshQuery] = useState("Agent");
  const [refreshCity, setRefreshCity] = useState("100010000");
  const [refreshing, setRefreshing] = useState(false);
  const [refreshResult, setRefreshResult] = useState<string>("");
  const [refreshError, setRefreshError] = useState<string>("");

  async function doLiveRefresh() {
    setRefreshing(true);
    setRefreshError("");
    setRefreshResult("");
    try {
      const r = await api.liveRefresh(refreshQuery, refreshCity);
      setRefreshResult(
        `列表页 ${r.list_page_jobs} 条，已知 ${r.already_known} 条，新抓 ${r.newly_fetched} 条，` +
        `写入语料库 ${r.added_to_corpus} 条 → ${r.file}（jobs-server 需要重启才会用上新数据）`
      );
    } catch (e) {
      setRefreshError(String(e));
    } finally {
      setRefreshing(false);
    }
  }

  return (
    <section>
      <h2>发起任务</h2>
      <p className="hint">
        填自己的简历和求职偏好跑一次完整流程：采集→粗筛→并行评估→起草打招呼→停在这里等你去审批台手动确认。
        关键词会逐个作为 query 调 MCP 的 search_jobs(对应 collect 节点的采集策略:每个方向词搜一轮，按 job_id 去重)。
      </p>

      <h3>简历</h3>
      <label className="field">
        当前岗位 *
        <input type="text" value={currentRole} onChange={(e) => setCurrentRole(e.target.value)} placeholder="后端工程师" disabled={running} />
      </label>
      <label className="field">
        工作年限（年） *
        <input type="number" value={yearsExp} onChange={(e) => setYearsExp(e.target.value)} placeholder="6" disabled={running} />
      </label>
      <label className="field">
        技能（逗号分隔）
        <input type="text" value={skills} onChange={(e) => setSkills(e.target.value)} placeholder="Python, LangChain, MySQL" disabled={running} />
      </label>
      <label className="field">
        亮点/成就（逗号分隔，给评估举证用）
        <input type="text" value={highlights} onChange={(e) => setHighlights(e.target.value)} placeholder="主导过微服务拆分, 最近一年在做LLM agent" disabled={running} />
      </label>
      <label className="field">
        期望岗位方向（逗号分隔）
        <input type="text" value={preferredTitles} onChange={(e) => setPreferredTitles(e.target.value)} placeholder="Agent开发工程师, AI应用工程师" disabled={running} />
      </label>

      <h3>求职偏好</h3>
      <label className="field">
        搜索关键词（逗号分隔） *
        <input type="text" value={keywords} onChange={(e) => setKeywords(e.target.value)} placeholder="Agent, 后端, AI" disabled={running} />
      </label>
      <label className="field">
        城市（逗号分隔，粗筛阶段过滤，留空不限）
        <input type="text" value={cities} onChange={(e) => setCities(e.target.value)} placeholder="北京, 上海, 深圳" disabled={running} />
      </label>
      <label className="field">
        最低月薪（K，粗筛阶段过滤，留空不限）
        <input type="number" value={minSalary} onChange={(e) => setMinSalary(e.target.value)} placeholder="30" disabled={running} />
      </label>
      <label className="field">
        一票否决词（逗号分隔，命中标题/公司即过滤）
        <input type="text" value={excludes} onChange={(e) => setExcludes(e.target.value)} placeholder="外包, 驻场" disabled={running} />
      </label>

      <button onClick={start} disabled={running}>
        {running ? "运行中..." : "开始一次求职流程"}
      </button>
      {threadId && <p className="mono">thread: {threadId} ｜ 状态: {status}</p>}
      {error && <p className="error">❌ {error}</p>}
      <ul className="events">
        {events.map((e, i) => (
          <li key={i}>
            <span className="mono">{e.at}</span>
            <strong> {e.node}</strong>
            {e.keys.length > 0 && <span className="dim"> → {e.keys.join(", ")}</span>}
          </li>
        ))}
      </ul>

      <h3>语料库实时刷新（⚠️ 单独动作，会真的联网访问 BOSS 直聘）</h3>
      <p className="hint">
        上面"开始一次求职流程"永远只查本地缓存的语料库，不会联网。这里是唯一会真的
        去连一次 BOSS 直聘的入口——需要你已经手动打开并登录了调试用的 Chrome
        （remote-debugging-port，见部署说明）。有节流限制，别连续点。
      </p>
      <label className="field">
        搜索关键词
        <input type="text" value={refreshQuery} onChange={(e) => setRefreshQuery(e.target.value)} disabled={refreshing} />
      </label>
      <label className="field">
        城市代码（BOSS 的 city 参数，默认全国）
        <input type="text" value={refreshCity} onChange={(e) => setRefreshCity(e.target.value)} disabled={refreshing} />
      </label>
      <button onClick={doLiveRefresh} disabled={refreshing}>
        {refreshing ? "抓取中(可能要几十秒)..." : "从 BOSS 直聘实时刷新语料库"}
      </button>
      {refreshResult && <p className="info">✅ {refreshResult}</p>}
      {refreshError && <p className="error">❌ {refreshError}</p>}
    </section>
  );
}
