"""栈B (AgentScope) 的模型工厂 —— 与栈A 的 llm.py 对等实现。

两栈对照（同一个 Kimi 端点，不同框架的接法）：

  栈A LangGraph:
      ChatAnthropic(model=..., base_url=..., api_key=..., thinking={"type":"disabled"})

  栈B AgentScope:
      AnthropicChatModel(
          credential=AnthropicCredential(api_key=..., base_url=...),   ← 多一层 credential
          model=...,
          parameters=Parameters(thinking_enable=False),                ← 参数对象而非字典
      )

差异点（第一批对比发现）：
1. 凭证要先包成 credential 对象（栈A 直接传 api_key）
2. 关 thinking 用 `thinking_enable=False`（栈A 用 thinking={"type":"disabled"}）
3. 返回的 content 是 ContentBlock 列表，要自己挑 TextBlock（栈A 直接是字符串）
"""
from __future__ import annotations

import os

from agentscope.credential import AnthropicCredential
from agentscope.message import Msg
from agentscope.model import AnthropicChatModel


def get_as_model(
    model: str | None = None,
    max_tokens: int = 2048,
    thinking: bool = False,
) -> AnthropicChatModel:
    """构造指向 Kimi 的 AgentScope 模型（对应栈A 的 get_llm()）。"""
    cred = AnthropicCredential(
        api_key=os.environ["MOONSHOT_API_KEY"],
        base_url=os.getenv("KIMI_BASE_URL", "https://api.kimi.com/coding/"),
    )
    return AnthropicChatModel(
        credential=cred,
        model=model or os.getenv("KIMI_MODEL", "k3-256k"),
        parameters=AnthropicChatModel.Parameters(
            max_tokens=max_tokens,
            # ⚠️ 实测坑：`thinking_enable=False` 【不起作用】（仍返回 ThinkingBlock），
            #    真正生效的是 `thinking_mode='disabled'`。同一问题 out_tok 41 → 8，差 5 倍。
            thinking_mode="enabled" if thinking else "disabled",
        ),
        stream=False,
    )


def text_of(msg: Msg) -> str:
    """从 Msg 的 ContentBlock 列表里提取纯文本。

    栈A: resp.content 直接是 str
    栈B: msg.content 是 [ThinkingBlock, TextBlock, ToolCallBlock, ...]，要自己挑
    """
    content = msg.content
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        # block 可能是 pydantic 对象或 dict
        btype = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
        if btype == "text":
            text = getattr(block, "text", None) or (block.get("text") if isinstance(block, dict) else "")
            parts.append(text)
    return "".join(parts)
