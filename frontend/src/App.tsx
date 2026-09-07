import { useState } from "react";
import { RunView } from "./views/RunView";
import { ReviewView } from "./views/ReviewView";
import { HistoryView } from "./views/HistoryView";
import { getApiKey, setApiKey } from "./api";

type Tab = "run" | "review" | "history";

export default function App() {
  const [tab, setTab] = useState<Tab>("run");
  const [key, setKey] = useState(getApiKey());

  return (
    <div className="app">
      <header>
        <h1>🧭 JobCopilot</h1>
        <nav>
          <button className={tab === "run" ? "active" : ""} onClick={() => setTab("run")}>发起任务</button>
          <button className={tab === "review" ? "active" : ""} onClick={() => setTab("review")}>审批台</button>
          <button className={tab === "history" ? "active" : ""} onClick={() => setTab("history")}>历史与画像</button>
        </nav>
        <label className="apikey">
          API Key
          <input
            type="password"
            value={key}
            placeholder="sk-..."
            onChange={(e) => { setKey(e.target.value); setApiKey(e.target.value); }}
          />
        </label>
      </header>
      <main>
        {tab === "run" && <RunView />}
        {tab === "review" && <ReviewView />}
        {tab === "history" && <HistoryView />}
      </main>
    </div>
  );
}
