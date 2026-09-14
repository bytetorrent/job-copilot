"""看清 checkpoint 里存了什么：用 LangGraph 自己的 serializer 本地反序列化。

对应 sqlite 的 checkpoints 表：
- snap.values  = 最新快照的完整 state（把 checkpoint BLOB 反序列化还原）
- snap.next    = 图停在哪个节点（待执行）
- get_state_history() = 整条 checkpoint 链（对应表里的 parent_checkpoint_id 链）

数据不出本机，不用往在线工具贴（隐私，第8/12轮）。
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from langgraph.checkpoint.sqlite import SqliteSaver

from job_copilot.graph import build_graph

DB = str(Path(__file__).parent.parent / "data" / "api_v2_checkpoints.sqlite")
# api.py 用 f"{api_key}:{原始thread_id}" 做归属隔离，这里要传完整的、带前缀的 thread_id
THREAD_ID = "test-key-123:web-<替换成你实际用过的 thread id>"


def main() -> None:
    if not Path(DB).exists():
        print(f"❌ 找不到 {DB}，请先启动 api.py 并跑过至少一次 /threads/{{id}}/stream")
        return

    with SqliteSaver.from_conn_string(DB) as cp:
        graph = build_graph().compile(checkpointer=cp)
        config = {"configurable": {"thread_id": THREAD_ID}}

        # ---- ① 最新快照：完整 state ----
        snap = graph.get_state(config)
        print("=" * 60)
        print("① 最新 checkpoint 的完整 state（黑板快照）")
        print("=" * 60)
        print(f"下一步待执行节点 (snap.next): {snap.next}")
        print(f"checkpoint_id: {snap.config['configurable'].get('checkpoint_id')}")
        print()

        v = snap.values
        print(f"简历: {v['resume'].current_role}, {v['resume'].years_experience}年")
        print(f"采集岗位数 jobs: {len(v.get('jobs', []))}")
        print(f"粗筛后 screened: {len(v.get('screened', []))}")
        print(f"评估结果 evaluations: {len(v.get('evaluations', []))}")
        for e in v.get("evaluations", []):
            print(f"   - {e.job_id}: {e.match_score}分 {e.recommendation}")
        print(f"草稿 drafts: {len(v.get('drafts', []))}")
        for d in v.get("drafts", []):
            print(f"   - {d.job_id}: {d.greeting[:35]}...")
        print(f"人工决定 human_decisions: {v.get('human_decisions')}")
        print(f"已批准 approved_job_ids: {v.get('approved_job_ids')}")

        # ---- ② checkpoint 历史链（对应表里的 parent 链）----
        print()
        print("=" * 60)
        print("② checkpoint 历史链（每步一个快照，最新在最上）")
        print("=" * 60)
        for i, s in enumerate(graph.get_state_history(config)):
            step = s.metadata.get("step")
            v = s.values
            print(f"\n{'─' * 60}")
            print(f"[{i}] step={step}  下一步={s.next}")
            print(f"{'─' * 60}")
            # ⭐ 打印这一步 state 的每个字段的完整内容
            for key, val in v.items():
                if isinstance(val, list):
                    print(f"  {key}: (共{len(val)}个)")
                    for item in val:
                        # pydantic 对象用 model_dump 转成可读 dict；其它直接打
                        if hasattr(item, "model_dump"):
                            print(f"      - {item.model_dump()}")
                        else:
                            print(f"      - {item}")
                elif hasattr(val, "model_dump"):
                    print(f"  {key}: {val.model_dump()}")
                else:
                    print(f"  {key}: {val}")


if __name__ == "__main__":
    main()
