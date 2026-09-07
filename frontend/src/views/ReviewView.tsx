import { useEffect, useState } from "react";
import { api, type Draft, type ThreadInfo } from "../api";

export function ReviewView() {
  const [pending, setPending] = useState<ThreadInfo[]>([]);
  const [current, setCurrent] = useState<string>("");
  const [drafts, setDrafts] = useState<Draft[]>([]);
  const [decisions, setDecisions] = useState<Record<string, string>>({});
  const [msg, setMsg] = useState("");

  async function refresh() {
    const { threads } = await api.listThreads();
    setPending(threads.filter((t) => t.has_pending_interrupt));
  }

  useEffect(() => { refresh().catch((e) => setMsg(String(e))); }, []);

  async function openThread(tid: string) {
    setCurrent(tid);
    const state = await api.getState(tid);
    const ds: Draft[] = state.values?.drafts ?? [];
    setDrafts(ds);
    setDecisions({});
  }

  async function submit() {
    if (Object.keys(decisions).length === 0) {
      setMsg("先给至少一个岗位做选择");
      return;
    }
    // 幂等键:同一审批提交重复点击/网络重试不会重复处理(对应"并发resume防重")
    const key = `approve-${current}-${Date.now()}`;
    const r = await api.resume(current, decisions, key);
    setMsg(`✅ 已提交,批准: ${JSON.stringify(r.output?.approved_job_ids ?? [])}`);
    setCurrent("");
    setDrafts([]);
    await refresh();
  }

  return (
    <section>
      <h2>审批台</h2>
      <button onClick={refresh}>刷新</button>
      {msg && <p className="info">{msg}</p>}
      {pending.length === 0 && <p className="hint">没有待审批的任务。先去"发起任务"跑一次。</p>}
      {pending.map((t) => (
        <div key={t.thread_id} className={`card ${current === t.thread_id ? "active" : ""}`}
             onClick={() => openThread(t.thread_id)}>
          <span className="mono">{t.thread_id}</span>
          <span className="dim"> 草稿 {t.drafts_count} 份待审</span>
        </div>
      ))}
      {current && drafts.map((d) => (
        <div key={d.job_id} className="draft">
          <h3>{d.job_id}</h3>
          <p>{d.greeting}</p>
          <ul>
            {(d.resume_talking_points ?? []).map((p, i) => <li key={i}>{p}</li>)}
          </ul>
          <div className="actions">
            <button
              className={decisions[d.job_id] === "approve" ? "approve active" : "approve"}
              onClick={() => setDecisions({ ...decisions, [d.job_id]: "approve" })}>
              ✅ 批准
            </button>
            <button
              className={decisions[d.job_id] === "reject" ? "reject active" : "reject"}
              onClick={() => setDecisions({ ...decisions, [d.job_id]: "reject" })}>
              ⏭️ 跳过
            </button>
          </div>
        </div>
      ))}
      {current && drafts.length > 0 && (
        <button className="submit" onClick={submit}>提交审批</button>
      )}
    </section>
  );
}
