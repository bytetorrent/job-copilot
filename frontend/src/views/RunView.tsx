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

  async function start() {
    setError("");
    setEvents([]);
    setRunning(true);
    // thread_id 由客户端生成——业务上有语义的 id,方便排查(对应 api 笔记"threadid 谁定"的讨论)
    const tid = `web-${Date.now()}`;
    setThreadId(tid);
    try {
      const defaults = await api.mockDefaults();
      const input = {
        user_id: "demo-user",
        resume: defaults.resume,
        preferences: defaults.preferences,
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

  return (
    <section>
      <h2>发起任务</h2>
      <p className="hint">使用演示简历与偏好(mock 数据),跑一次完整的 采集→粗筛→精评→起草→等人审批 流程。</p>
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
    </section>
  );
}
