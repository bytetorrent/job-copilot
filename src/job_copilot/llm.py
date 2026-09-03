"""LLM 工厂：Kimi for Coding 走 **Anthropic 兼容端点**，用 LangChain 的 ChatAnthropic 接入。

实测结论（Phase 1 探出来的，见 job-copilot-design.md 进展日志）：
- K3 是推理模型，thinking 默认开启 → `with_structured_output`(强制 tool_choice) 会 400 报错；
- 传 `thinking={'type': 'disabled'}` 关掉后：① 省配额（评 200 岗位是刚需，第13轮）② 结构化输出恢复可用。
- 这正是"兼容≠等价"的活案例：约束解码不是所有 provider 都默认可用（第26轮）。

为什么抽一层工厂：
- 第14轮：隔离"调模型"这层，业务不直接依赖某家 API，方便换模型/换端点。
- 第13轮：不同节点用不同档位(粗筛省/精评强)，在这里统一构造。
"""
from __future__ import annotations

import os

from langchain_anthropic import ChatAnthropic


def get_llm(
    model: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 2048,
    thinking: bool = False,
    **kwargs,
) -> ChatAnthropic:
    """构造一个指向 Kimi(Anthropic 兼容端点) 的 ChatAnthropic。

    model=None 时用 .env 的 KIMI_MODEL（默认 k3-256k）。
    thinking=False 时显式关闭 K3 的推理过程：省配额 + 解锁 with_structured_output。

    Phase 11 网关模式:设了 LLM_GATEWAY_URL 就走 LiteLLM 网关(统一管理/预算/审计),
    api_key 换成对网关出示的 master key,网关自己持有真实 Kimi key。
    实测契约:thinking={'type':'disabled'} 参数经 LiteLLM 透传正常,结构化输出不受影响
    (scripts/test_gateway_llm.py 验证过)。
    """
    gateway = os.getenv("LLM_GATEWAY_URL", "")
    return ChatAnthropic(
        model=model or os.getenv("KIMI_MODEL", "k3-256k"),
        base_url=gateway or os.getenv("KIMI_BASE_URL", "https://api.kimi.com/coding/"),
        api_key=os.getenv("LITELLM_MASTER_KEY") if gateway else os.getenv("MOONSHOT_API_KEY"),
        temperature=temperature,
        max_tokens=max_tokens,
        thinking={"type": "disabled"} if not thinking else {"type": "enabled", "budget_tokens": 4096},
        **kwargs,
    )
