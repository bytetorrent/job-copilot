"""Phase 5·② eval 回归集：跑确定性逻辑，不烧 LLM 配额。

这不是"跑图评分对不对"（那个需要真模型，且每次结果有随机性，不适合当回归基线）。
这里测的是**不依赖 LLM 的确定性部分**——规则粗筛、偏好信号的写入/读出、缓存命中路径——
这些逻辑一旦改坏了（比如改 prompt 时手滑改了 key 格式），表现是"安安静静地失效"，
最容易被忽略，所以最值得有一份能反复跑、零成本的回归测试。

对应之前在 CoreCoder 学到的教训：假模型测不了 with_structured_output，
所以策略是"结构/逻辑测试和真模型测试彻底分开"——这份文件只测前者。

用法：uv run python scripts/eval_regression.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from langgraph.store.memory import InMemoryStore

from job_copilot import graph
from job_copilot.graph import screen
from job_copilot.models import Draft, JobEval, JobPreferences, JobStub, ResumeProfile
from job_copilot.preferences import load_preference_hints, record_decisions

_FAILURES: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"  ✅ {label}")
    else:
        print(f"  ❌ {label}  {detail}")
        _FAILURES.append(label)


# ---------- 测试 1：screen() 规则粗筛（薪资/城市/否决词三层拦截） ----------

def test_screen_filtering() -> None:
    print("\n=== 测试1：screen() 规则粗筛 ===")
    prefs = JobPreferences(cities=["北京", "上海"], min_salary_k=30, exclude_keywords=["外包"])
    jobs = [
        JobStub(job_id="a", title="后端", company="公司A", city="北京", salary="35-50K"),   # 通过
        JobStub(job_id="b", title="后端", company="公司B", city="深圳", salary="40-60K"),   # 城市不符
        JobStub(job_id="c", title="后端", company="公司C", city="北京", salary="15-25K"),   # 薪资不够
        JobStub(job_id="d", title="外包岗", company="公司D", city="上海", salary="35-50K"),  # 否决词
        JobStub(job_id="e", title="后端", company="公司E", city="上海", salary="薪资面议"),  # 解析不出=fail-open放行
    ]
    result = screen({"jobs": jobs, "preferences": prefs})
    kept_ids = {j.job_id for j in result["screened"]}
    check("城市不符的 b 被过滤", "b" not in kept_ids)
    check("薪资不够的 c 被过滤", "c" not in kept_ids)
    check("命中否决词的 d 被过滤", "d" not in kept_ids)
    check("正常岗位 a 通过", "a" in kept_ids)
    check("薪资解析不出时 fail-open 放行 e", "e" in kept_ids)


# ---------- 测试 2：偏好信号写入 + 读出（Store 读改写模式） ----------

def test_preference_round_trip() -> None:
    asyncio.run(_test_preference_round_trip_async())


async def _test_preference_round_trip_async() -> None:
    print("\n=== 测试2：偏好信号 record_decisions → load_preference_hints 往返 ===")
    store = InMemoryStore()
    user_id = "test-user"

    job_a = JobStub(job_id="job-a", title="后端", company="拒绝公司", city="北京", salary="40-50K")
    job_b = JobStub(job_id="job-b", title="后端", company="喜欢公司", city="杭州", salary="25-35K")

    state = {
        "jobs": [job_a, job_b],
        "evaluations": [
            JobEval(job_id="job-a", match_score=70, recommendation="yes", strengths=[], gaps=[], one_line_reason="尚可"),
            JobEval(job_id="job-b", match_score=90, recommendation="strong_yes", strengths=[], gaps=[], one_line_reason="很好"),
        ],
        "drafts": [
            Draft(job_id="job-a", greeting="hi-a"),
            Draft(job_id="job-b", greeting="hi-b"),
        ],
        "human_decisions": {"job-a": "reject", "job-b": "approve"},
    }

    touched = await record_decisions(store, user_id, state)
    check("写入了 company/city/salary_band 共 6 条信号（2岗位×3维度）", len(touched) == 6, f"实际: {touched}")

    hint_a = await load_preference_hints(store, user_id, job_a)
    check("job-a 的公司信号提示里出现'拒绝'字样", "拒绝" in hint_a, hint_a)

    hint_b = await load_preference_hints(store, user_id, job_b)
    check("job-b 的公司信号提示里出现'通过'字样", "通过" in hint_b, hint_b)

    # 再来一次：同一岗位又被拒绝一次，计数应该累加而不是覆盖
    state2 = dict(state)
    state2["human_decisions"] = {"job-a": "reject", "job-b": "approve"}
    await record_decisions(store, user_id, state2)
    item = await store.aget(("preferences", user_id), "company:拒绝公司")
    check("计数是累加不是覆盖（第二次拒绝后 reject_count==2）", item.value["reject_count"] == 2, item.value)

    # finalize 节点把同一份决定写进图的 Store（第三次拒绝 → reject_count==3），
    # 且 salary_band 维度也会进入下一轮 evaluate 的 prompt
    state3 = dict(state)
    state3["user_id"] = user_id
    result = await graph.finalize(state3, store=store)
    check("finalize 返回批准列表", result["approved_job_ids"] == ["job-b"], result)
    item = await store.aget(("preferences", user_id), "company:拒绝公司")
    check("finalize 写入了偏好 Store（reject_count==3）", item.value["reject_count"] == 3, item.value)
    hint_a = await load_preference_hints(store, user_id, job_a)
    check("薪资档位信号也会出现在提示里", "薪资档位" in hint_a, hint_a)


# ---------- 测试 3：evaluate_one 缓存命中时【绝不能】调 LLM ----------

def test_eval_cache_hit_skips_llm() -> None:
    print("\n=== 测试3：evaluate_one 缓存命中路径不调用 LLM ===")
    asyncio.run(_test_eval_cache_hit_skips_llm_async())


async def _test_eval_cache_hit_skips_llm_async() -> None:
    # evaluate_one 是 async def，用 aget/aput（真实 Store 是 AsyncSqliteStore，
    # 同步的 get/put 会被拒绝——见 graph.py 里 evaluate_one 的注释）。
    store = InMemoryStore()
    resume = ResumeProfile(
        years_experience=6, current_role="后端工程师",
        skills=["Python"], highlights=["亮点"], preferred_titles=["后端"],
    )
    prefs = JobPreferences(cities=["北京"], min_salary_k=30)
    job = JobStub(job_id="job-x", title="后端", company="某公司", city="北京", salary="35-50K",
                  jd_path=_write_temp_jd("职责：写代码。要求：会写代码。"))

    cached_eval = JobEval(job_id="job-x", match_score=88, recommendation="yes",
                           strengths=["技能匹配"], gaps=[], one_line_reason="缓存的旧结论")
    jd_text = Path(job.jd_path).read_text(encoding="utf-8")
    key = graph._cache_key(resume, job, jd_text)
    await store.aput((graph.EVAL_CACHE_NAMESPACE_ROOT, "test-user"), key, cached_eval.model_dump())

    def _boom(*args, **kwargs):
        raise AssertionError("不该调用 get_llm —— 缓存命中时必须直接返回，不烧配额")

    original_get_llm = graph.get_llm
    graph.get_llm = _boom
    try:
        result = await graph.evaluate_one(
            {"job": job, "resume": resume, "preferences": prefs, "user_id": "test-user"},
            store=store,
        )
        check("缓存命中：返回值就是缓存里的评估", result["evaluations"][0].match_score == 88)
        check("缓存命中：没有触发 get_llm（没抛 AssertionError 说明确实没调用）", True)
    except AssertionError as e:
        check("缓存命中：不应调用 get_llm", False, str(e))
    finally:
        graph.get_llm = original_get_llm


def _write_temp_jd(text: str) -> str:
    p = Path(__file__).parent.parent / "data" / "jd_store" / "_regression_test.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return str(p)


def main() -> None:
    test_screen_filtering()
    test_preference_round_trip()
    test_eval_cache_hit_skips_llm()

    print("\n" + "=" * 50)
    if _FAILURES:
        print(f"❌ {len(_FAILURES)} 项失败: {_FAILURES}")
        sys.exit(1)
    print("✅ 全部通过，且全程零 LLM 调用（不烧配额）")


if __name__ == "__main__":
    main()
