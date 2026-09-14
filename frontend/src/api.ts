/// JobCopilot 前端 API 客户端。
/// 契约:所有请求带 X-API-Key(从 localStorage 读);SSE 用 fetch+ReadableStream
/// (EventSource 只支持 GET,我们的 /stream 是 POST——api 笔记里记过这个坑)。

const API_BASE = import.meta.env.VITE_API_BASE ?? "";

export function getApiKey(): string {
  return localStorage.getItem("jc_api_key") ?? "";
}

export function setApiKey(key: string) {
  localStorage.setItem("jc_api_key", key);
}

async function req(path: string, init?: RequestInit) {
  const r = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      "X-API-Key": getApiKey(),
      ...(init?.headers ?? {}),
    },
  });
  if (!r.ok) {
    const text = await r.text();
    throw new Error(`HTTP ${r.status}: ${text.slice(0, 200)}`);
  }
  return r.json();
}

export interface ThreadInfo {
  thread_id: string;
  next: string[];
  has_pending_interrupt: boolean;
  approved_job_ids: string[];
  drafts_count: number;
  evals_count: number;
}

export interface Draft {
  job_id: string;
  greeting: string;
  resume_talking_points: string[];
}

export const api = {
  healthz: () => req("/healthz"),
  listThreads: (): Promise<{ threads: ThreadInfo[] }> => req("/api/threads"),
  getState: (tid: string) => req(`/threads/${encodeURIComponent(tid)}/state`),
  getPreferences: (userId = "demo-user") =>
    req(`/api/preferences?user_id=${encodeURIComponent(userId)}`),
  /// ⚠️ 会真的连一次 BOSS 直聘(通过手动登录、开着调试端口的 Chrome)，不是查本地缓存。
  /// 只应该由用户主动点按钮触发，别接到任何自动/定时的地方。
  liveRefresh: (query: string, cityCode = "100010000") =>
    req("/api/live-refresh", {
      method: "POST",
      body: JSON.stringify({ query, city_code: cityCode }),
    }),
  resume: (tid: string, decisions: Record<string, string>, idempotencyKey: string) =>
    req(`/threads/${encodeURIComponent(tid)}/runs`, {
      method: "POST",
      body: JSON.stringify({ resume: decisions, idempotency_key: idempotencyKey }),
    }),

  /// SSE 流式发起任务:逐事件回调。返回 "done" | "interrupted"
  async streamRun(
    tid: string,
    input: Record<string, unknown>,
    onEvent: (chunk: Record<string, unknown>) => void,
  ): Promise<void> {
    const r = await fetch(`${API_BASE}/threads/${encodeURIComponent(tid)}/stream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-API-Key": getApiKey(),
      },
      body: JSON.stringify({ input }),
    });
    if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      // SSE 帧以空行分隔
      const frames = buf.split("\n\n");
      buf = frames.pop() ?? "";
      for (const frame of frames) {
        const dataLine = frame.split("\n").find((l) => l.startsWith("data: "));
        if (!dataLine) continue;
        try {
          onEvent(JSON.parse(dataLine.slice(6)));
        } catch {
          /* 结束哨兵的 data: {} 之类忽略解析失败 */
        }
      }
    }
  },
};
