"""Phase 11 · 验证①:LLM 流量经 LiteLLM 网关。

验证点(对应契约#3,最大未知):
1. 基础调用:POST /v1/chat/completions 经网关到 Kimi 是否通
2. thinking={'type':'disabled'} 能否透传(决定 with_structured_output 是否还可用)
3. 结构化输出经网关是否仍然工作
"""
from __future__ import annotations

import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from langchain_anthropic import ChatAnthropic

GATEWAY = "http://127.0.0.1:4000"
MASTER_KEY = os.getenv("LITELLM_MASTER_KEY", "sk-litellm-local-dev-key")


def main() -> None:
    print("=== ① 基础调用经网关 ===")
    llm = ChatAnthropic(
        model="k3-256k",
        base_url=GATEWAY,          # ⭐ 唯一的切换点:从直连 Kimi 改成走网关
        api_key=MASTER_KEY,        # 对网关出示网关的 key,网关自己持有真实 Kimi key
        max_tokens=64,
        thinking={"type": "disabled"},
    )
    r = llm.invoke("用一个字回答:1+1等于几")
    print(f"  响应: {r.content}")

    print()
    print("=== ② 结构化输出经网关(thinking disabled 透传验证) ===")
    from job_copilot.models import JobEval

    structured = llm.with_structured_output(JobEval)
    result = structured.invoke(
        "评估: 岗位ID=job-x, 岗位=Python后端工程师, 候选人=6年Python经验,技能完全匹配。"
        "match_score 给 90, recommendation 给 strong_yes, strengths 写一条, gaps 写无, one_line_reason 写完全匹配。"
    )
    print(f"  match_score={result.match_score} recommendation={result.recommendation}")
    print(f"  (拿到结构化对象 = thinking 参数透传成功,网关没把它吃掉)")


if __name__ == "__main__":
    main()
