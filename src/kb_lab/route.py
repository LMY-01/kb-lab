"""题型路由：单跳走一次检索，多跳才走迭代检索。

为什么要路由，而不是「全都上迭代检索」：
迭代检索的代价是实打实的——每次自检多一次 LLM 调用，每轮检索多一次 embedding，
端到端延迟按轮数线性涨。而语料里大多数问题是单跳的（"RAG 解决什么问题"），
多跑两轮只是白烧钱。

路由本身必须便宜：用规则判，一次不用模型。规则判错的方向也要选对——
把单跳误判成多跳，成本涨一点点；把多跳误判成单跳，答案直接错。
所以规则宁宽不严。
"""
from __future__ import annotations

from . import plan as planning

# 明确的多跳信号：出现任一就走迭代检索（统一用小写匹配）
MULTI_CUES = (
    "分别", "各自", "对比", "区别", "差异", "相比", "优劣", "哪个", "谁更",
    "以及", "另外", "和", "与", "跟", "vs",
)


def _classify_from_plan(question: str, planned: planning.Plan) -> tuple[str, str]:
    """根据规划结果和线索词一次判定单跳/多跳，避免重复调用 planner。"""
    if planned.is_multi:
        return "multi", "拆出多条查询"
    lowered = question.lower()
    if any(cue in lowered for cue in MULTI_CUES):
        return "multi", "命中多跳线索词"
    return "single", "无多跳信号"


def classify(question: str, planner: str = "rule", model: str | None = None) -> str:
    """返回 'single' 或 'multi'。

    判断顺序：先看规划能不能拆出多条查询（最可靠的结构信号），
    再退回线索词匹配（兜住"X 和 Y 的差别"这种拆不干净的句式）。
    """
    return route(question, planner=planner, model=model)["kind"]


def route(question: str, planner: str = "rule", model: str | None = None) -> dict:
    """带解释的路由结果——评测报告里要能看出"为什么走了这条路"。"""
    planned = planning.plan(question, planner=planner, model=model)
    kind, reason = _classify_from_plan(question, planned)
    return {
        "kind": kind,
        "subqueries": planned.subqueries,
        "reason": reason,
        "plan": planned,
    }


class RoutedSearch:
    """按题型分流：单跳走一次性检索，多跳才走迭代检索。

    这是整个 P2 的落点——不是「上不上 Agentic」，而是「什么时候上」。
    路由错了要能看出来：结果里带 route 字段，评测会按路由分组统计。
    """

    def __init__(self, searcher, planner: str = "rule") -> None:
        self.searcher = searcher
        self.planner = planner

    def run(self, question: str, generate_answer: bool = True):
        model = getattr(self.searcher, "model", None)
        decision = route(question, planner=self.planner, model=model)
        if decision["kind"] == "single":
            out = self.searcher.search_once(question, generate_answer=generate_answer)
        else:
            out = self.searcher.run(
                question,
                generate_answer=generate_answer,
                planned=decision["plan"],
            )
        out.route = decision["kind"]
        return out
