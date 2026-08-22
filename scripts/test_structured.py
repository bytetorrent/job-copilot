"""实验：测 with_structured_output 在 Kimi(Anthropic兼容) 端点上是否可用。
结果决定 Phase 1 评分节点用哪种结构化输出方式（第26轮：约束解码 vs 生成后解析）。
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from pydantic import BaseModel, Field

from job_copilot.llm import get_llm


class SimpleEval(BaseModel):
    score: int = Field(ge=0, le=100)
    reason: str


def main() -> None:
    llm = get_llm()
    # 方式1：with_structured_output（LangChain 结构化输出）
    try:
        structured = llm.with_structured_output(SimpleEval)
        r = structured.invoke("给这个匹配打分：候选人会Python，岗位要求Python。score 0-100。")
        print("✅ with_structured_output 可用:", r)
    except Exception as e:  # noqa: BLE001
        print("❌ with_structured_output 失败:", type(e).__name__, str(e)[:300])

    # 方式2：普通 JSON 提示 + 手动解析（兜底）
    import json

    try:
        resp = llm.invoke(
            '只输出JSON（不要任何其他文字）：{"score": 95, "reason": "技能完全匹配"}'
        )
        content = resp.content
        if isinstance(content, list):  # K3 thinking blocks：取 text 块
            text = "".join(b.get("text", "") for b in content if b.get("type") == "text")
        else:
            text = content
        parsed = SimpleEval(**json.loads(text.strip()))
        print("✅ JSON提示+解析 可用:", parsed)
    except Exception as e:  # noqa: BLE001
        print("❌ JSON提示+解析 失败:", type(e).__name__, str(e)[:300])


if __name__ == "__main__":
    main()
