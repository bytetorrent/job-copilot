import { useEffect, useState } from "react";
import { api, type ThreadInfo } from "../api";

interface Signal {
  key: string;
  dimension: string;
  value: string;
  approve_count: number;
  reject_count: number;
  last_job_id: string;
  last_reason: string;
}

export function HistoryView() {
  const [threads, setThreads] = useState<ThreadInfo[]>([]);
  const [signals, setSignals] = useState<Signal[]>([]);
  const [msg, setMsg] = useState("");

  useEffect(() => {
    Promise.all([api.listThreads(), api.getPreferences()])
      .then(([t, p]) => {
        setThreads(t.threads);
        setSignals(p.signals);
      })
      .catch((e) => setMsg(String(e)));
  }, []);

  return (
    <section>
      <h2>历史与画像</h2>
      {msg && <p className="error">{msg}</p>}

      <h3>运行记录</h3>
      <table>
        <thead>
          <tr><th>thread</th><th>评估数</th><th>草稿数</th><th>已批准</th><th>状态</th></tr>
        </thead>
        <tbody>
          {threads.map((t) => (
            <tr key={t.thread_id}>
              <td className="mono">{t.thread_id}</td>
              <td>{t.evals_count}</td>
              <td>{t.drafts_count}</td>
              <td>{t.approved_job_ids.join(", ") || "-"}</td>
              <td>{t.has_pending_interrupt ? "⏸ 待审批" : t.next.length ? "运行中" : "✅ 完成"}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <h3>偏好画像(长期记忆,Store)</h3>
      <p className="hint">每次审批/否决沉淀的计数信号,下轮评估会注入 prompt 供模型参考(软信号,非硬过滤)。</p>
      <table>
        <thead>
          <tr><th>维度</th><th>值</th><th>批准</th><th>拒绝</th><th>最近理由</th></tr>
        </thead>
        <tbody>
          {signals.map((s) => (
            <tr key={s.key}>
              <td>{s.dimension}</td>
              <td>{s.value}</td>
              <td>{s.approve_count}</td>
              <td>{s.reject_count}</td>
              <td className="dim">{(s.last_reason ?? "").slice(0, 40)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
