"""Phase 0：验证 Kimi for Coding key 能用（Anthropic 兼容端点）。

用法：
    1. 复制 .env.example 为 .env，填入 MOONSHOT_API_KEY
    2. uv run python scripts/check_kimi.py

脚本会用我们真实的 get_llm() 路径发一次最小对话，验证 key + 端点 + 模型都通。
"""
from __future__ import annotations

import os
import sys

# Windows 控制台默认 GBK，打不出 emoji；强制 stdout 用 UTF-8
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

from dotenv import load_dotenv

load_dotenv()

from job_copilot.llm import get_llm


def main() -> int:
    key = os.getenv("MOONSHOT_API_KEY")
    base = os.getenv("KIMI_BASE_URL", "https://api.kimi.com/coding/")
    model = os.getenv("KIMI_MODEL", "k3-256k")

    if not key or key.startswith("sk-在这里"):
        print("❌ 没找到有效的 MOONSHOT_API_KEY。请在 .env 里填入真实 key。")
        return 1

    print(f"base_url = {base}")
    print(f"model    = {model}")
    print("\n=== 测试对话（走真实 get_llm 路径）===")

    try:
        llm = get_llm()
        resp = llm.invoke("用一句话介绍你是谁。")
        print("✅ 回复:", resp.content)
        usage = getattr(resp, "usage_metadata", None) or resp.response_metadata.get("usage")
        print("   用量:", usage)
        print("\n🎉 Kimi for Coding 连接正常，Phase 0 通过。")
        return 0
    except Exception as e:  # noqa: BLE001
        print("❌ 对话失败:", repr(e))
        print("\n排查提示：")
        print("  • base_url 应为 https://api.kimi.com/coding/ (注意结尾斜杠)")
        print("  • model 应为 k3-256k 或 kimi-for-coding")
        print("  • 若报 401/403：key 无效或该 key 不允许此端点调用")
        print("  • 若报 404：base_url 的路径拼接可能有问题，把报错贴给我")
        print("  • 若报配额相关：7天配额可能已用完")
        return 1


if __name__ == "__main__":
    sys.exit(main())
