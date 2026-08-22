"""给深度调研 agent 用的工具（mock 实现，不真联网——安全 + 可重复）。

工具设计（第4轮）：
- 任务级工具（不是万能 run_sql），职责单一
- 只读、无副作用（调研 agent 不需要写操作）
- 返回结构化的、模型能用的文本；查不到给明确提示（错误即反馈）
"""
from __future__ import annotations

from langchain_core.tools import tool

# ---- mock 知识库 ----

_COMPANY_DB = {
    "某电商公司": "成立8年，员工规模2000+，已上市。交易系统日活百万级，技术栈成熟稳定。"
                  "口碑：加班中等(965)，技术氛围务实，晋升看资历。近期在做交易系统云原生改造。",
    "某 AI 创业公司": "成立2年，员工60人，A轮融资(去年完成，投资方一线基金)。"
                    "核心做企业级 AI Agent 产品。口碑：技术前沿、成长快，但加班偏多(大小周)，"
                    "现金薪资中等但有期权。团队多来自大厂 AI 团队。",
    "某 SaaS 公司": "成立5年，员工300人，B轮。做管理软件。口碑：稳定、WLB好(双休不加班)，"
                  "技术偏业务、挑战性一般。",
}

_SALARY_DB = {
    ("后端工程师", "北京"): "北京后端工程师(5-8年)市场薪资：P25=28K, P50=38K, P75=52K（月薪）。",
    ("ai agent", "北京"): "北京 AI/Agent 方向(稀缺)市场薪资：P25=35K, P50=48K, P75=65K。供不应求，议价空间大。",
    ("java", "北京"): "北京 Java 后端(5-8年)：P25=27K, P50=36K, P75=50K。",
}


@tool
def search_company(company: str) -> str:
    """查询公司的背景信息：成立时间、规模、融资阶段、口碑、加班情况、技术方向。

    参数 company: 公司名称。
    """
    info = _COMPANY_DB.get(company)
    if info:
        return f"【{company}】{info}"
    return f"未查询到「{company}」的详细信息（可能是小公司或信息缺失）。建议在评估中标注此风险。"


@tool
def get_salary_benchmark(role: str, city: str) -> str:
    """查询某岗位方向在某城市的市场薪资分位水平（P25/P50/P75），用于判断岗位开价是否有竞争力。

    参数 role: 岗位方向关键词（如 后端工程师 / AI Agent / Java）。
    参数 city: 城市（如 北京）。
    """
    key = (role.lower().strip(), city.strip())
    # 宽松匹配：role 关键词命中即可
    for (r, c), v in _SALARY_DB.items():
        if c == city.strip() and (r in role.lower() or role.lower() in r):
            return v
    return f"未查询到「{role} @ {city}」的薪资基准数据。可参考同城同级别岗位横向估算。"
