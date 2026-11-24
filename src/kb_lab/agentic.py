"""迭代检索：一次不够就再检一次，但要知道「什么时候够」。

kb-lab 原来是一发制人：一个问题检索一次 top-k，直接生成。这在单跳题上够用，
在多跳题上必然漏——第二篇文档只是因为第一次查询里没提到它就不进上下文。

这一层补三件事：
1. **拆**：把问题拆成多条查询（plan.py），各自去检索；
2. **检**：检索完让模型自己判断「这些资料够不够回答问题」，不够就说缺什么；
3. **停**：够了就停、轮数用完就停、没有新资料就停。

三条停条件缺一不可：
- 只有「够了就停」→ 模型永远说不够，成本失控；
- 只有「轮数用完」→ 简单题也要跑满轮数，延迟白涨；
- 没有「没新资料就停」→ 同一批块被反复检索，token 空转。

**评测里绝不能用参考答案做覆盖判定**。用 gold 判「够不够」会让指标虚高，
线上没有 gold。所以自检一律走 LLM；`oracle_cover()` 只用于离线分析上限，
报告里必须标明它不是可上线策略。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from . import generate
from . import plan as planning
from .ingest import Chunk
from .store import KBStore

CHECK_SYSTEM = """你在判断「已检索到的资料够不够回答用户的问题」。

判断标准：
- 资料里出现回答所需的**事实或证据**就算够，不要求资料直接写出结论；
- 提问的各个部分都有对应资料覆盖，即使措辞和问题不同也算够；
- 只有当某个必备方面**完全没有**出现在资料里时，才算不够——这时给出补充检索词；
- {stance}

补充查询必须是可以直接拿去检索的关键词，不要写成问句。

只输出 JSON：
{"enough": true|false, "missing": "还缺什么（够了就填空字符串）", "queries": ["补充检索词1", "补充检索词2"]}"""

# 自检门槛为什么做成参数：它直接决定「多跑一轮」还是「早停」，
# 而这两个方向的代价（延迟 vs 答错）谁更贵必须用数据回答，不能拍脑袋。
STANCE = {
    "lenient": "拿不准时倾向「够」：多检索一轮的延迟是实打实的，而多数题的资料已经够用。",
    "strict": "拿不准时倾向「不够」：多检索一轮的成本，远低于答错的成本。",
}


@dataclass
class Round:
    """一轮检索的现场。评测要按轮看，不能只看总数。"""

    index: int
    query: str
    hits: int = 0
    new_chunks: int = 0
    check: str = "skipped"        # enough / need_more / skipped / failed
    missing: str = ""
    followups: list[str] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)
    latency_ms: int = 0
    tokens: int = 0


@dataclass
class AgenticResult:
    question: str
    plan: planning.Plan
    rounds: list[Round] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    pool: dict[str, Chunk] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    result: generate.GenerationResult | None = None
    citations: list[dict] = field(default_factory=list)
    tokens: int = 0
    latency_ms: int = 0
    stop_reason: str = ""
    route: str = ""   # single / multi，由 RoutedSearch 填

    @property
    def search_calls(self) -> int:
        return len(self.rounds)

    @property
    def total_tokens(self) -> int:
        """自检消耗 + 生成消耗。检索本身不花 token，本地 embedding 是免费的。"""
        return self.tokens + (self.result.tokens if self.result else 0)


def _preview(chunk: Chunk, limit: int = 110) -> str:
    text = " ".join(chunk.text.split())
    return text[:limit] + ("…" if len(text) > limit else "")


def self_check(question: str, pool: list[Chunk], model: str | None = None,
               stance: str = "lenient", timeout: int = 60,
               base_url: str | None = None) -> tuple[dict, int]:
    """让模型看摘要判断够不够。返回 (判定, 消耗 token)。

    只看摘要不看全文是刻意的：把全文喂进去，自检本身就变成了一次昂贵的生成，
    而且它会顺着上下文「脑补」出答案然后说够——摘要更能逼它判断覆盖度。
    """
    if not pool:
        return {"enough": False, "missing": "第一次检索没有命中任何内容", "queries": []}, 0

    lines = [
        f"[{i}] 来源 {c.source} 第{c.idx}块：{_preview(c)}"
        for i, c in enumerate(pool, 1)
    ]
    messages = [
        # 用 replace 不用 format：prompt 里有 JSON 示例的 {}，format 会把它们当占位符报 KeyError
        {"role": "system", "content": CHECK_SYSTEM.replace("{stance}", STANCE.get(stance, STANCE["lenient"]))},
        {"role": "user", "content": f"【问题】\n{question}\n\n【已检索到的资料】\n" + "\n".join(lines)},
    ]
    try:
        raw, usage = generate.chat_meta(
            messages,
            base_url=base_url,
            model=model,
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001 - 自检失败降级成「继续检索」，不能整条挂掉
        return {"enough": False, "missing": f"自检失败: {exc}", "queries": [], "failed": True}, 0

    tokens = usage.get("total_tokens", 0)
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        return {"enough": False, "missing": "自检输出没有 JSON", "queries": [], "failed": True}, tokens
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return {"enough": False, "missing": "自检 JSON 解析失败", "queries": [], "failed": True}, tokens

    queries = [str(q).strip() for q in (data.get("queries") or []) if str(q).strip()]
    return {
        "enough": bool(data.get("enough")),
        "missing": str(data.get("missing") or ""),
        "queries": queries[:2],
    }, tokens


class AgenticSearch:
    """迭代检索器。参数全部显式暴露，方便评测里做消融。"""

    def __init__(
        self,
        store: KBStore,
        k: int = 5,
        mode: str = "hybrid",
        planner: str = "rule",
        max_rounds: int = 3,
        check: bool = True,
        max_context_chunks: int = 8,
        model: str | None = None,
        budget_tokens: int = 80_000,
        stance: str = "lenient",
        max_docs_cap: int = 3,
        base_url: str | None = None,
    ) -> None:
        self.store = store
        self.k = k
        self.mode = mode
        self.planner = planner
        self.max_rounds = max_rounds
        self.check = check
        self.max_context_chunks = max_context_chunks
        self.model = model
        self.budget_tokens = budget_tokens
        self.stance = stance
        self.max_docs_cap = max_docs_cap
        self.base_url = base_url

    def search_once(self, question: str, generate_answer: bool = True) -> AgenticResult:
        """对照组：一次性检索（等同 kb-lab 原有行为）。"""
        started = time.time()
        hits = self.store.search(question, k=self.k, mode=self.mode)
        chunks = [c for c, _ in hits]
        scores = {c.id: s for c, s in hits}
        result = None
        if generate_answer:
            result = generate.answer(question, chunks, base_url=self.base_url, model=self.model)
        return AgenticResult(
            question=question,
            plan=planning.Plan(original=question, subqueries=[question], method="none"),
            rounds=[Round(index=1, query=question, hits=len(hits), new_chunks=len(hits),
                          chunk_ids=[c.id for c, _ in hits])],
            chunks=chunks,
            pool={c.id: c for c, _ in hits},
            scores=scores,
            result=result,
            citations=generate.check_citations(result, chunks) if result else [],
            latency_ms=int((time.time() - started) * 1000),
            stop_reason="single_pass",
        )

    def run(self, question: str, generate_answer: bool = True,
            planned: planning.Plan | None = None) -> AgenticResult:
        started = time.time()
        if planned is None:
            planned = planning.plan(question, planner=self.planner, model=self.model)
        queue: list[str] = list(planned.subqueries)
        seen_queries: set[str] = set()

        pool: dict[str, Chunk] = {}
        scores: dict[str, float] = {}
        rounds: list[Round] = []
        total_tokens = 0
        stop_reason = "max_rounds"
        stall = 0

        while queue and len(rounds) < self.max_rounds:
            query = queue.pop(0).strip()
            if not query or query in seen_queries:
                continue
            seen_queries.add(query)

            round_started = time.time()
            hits = self.store.search(query, k=self.k, mode=self.mode)
            new = [c for c, _ in hits if c.id not in pool]
            # 跨轮次的原始分数不可比：不同 query 的 BM25/余弦分布各有量纲，
            # 按分数排序会把「第二轮的低分但相关块」挤掉——实测 mh07 合并后
            # 覆盖反而比首轮低。改用 RRF 按各自轮次里的名次融合，和 kb-lab
            # 已有的混排思路保持一致。
            for rank, (chunk, score) in enumerate(hits, 1):
                pool.setdefault(chunk.id, chunk)
                scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (60 + rank)

            record = Round(
                index=len(rounds) + 1,
                query=query,
                hits=len(hits),
                new_chunks=len(new),
                chunk_ids=[c.id for c, _ in hits],
                latency_ms=int((time.time() - round_started) * 1000),
            )

            exhausted = len(rounds) + 1 >= self.max_rounds
            if self.check and not exhausted and pool:
                verdict, used = self_check(
                    question, list(pool.values()), model=self.model, stance=self.stance,
                    base_url=self.base_url,
                )
                total_tokens += used
                record.tokens = used
                if verdict.get("failed"):
                    record.check = "failed"
                elif verdict["enough"]:
                    record.check = "enough"
                    rounds.append(record)
                    stop_reason = "enough"
                    break
                else:
                    record.check = "need_more"
                    record.missing = verdict["missing"]
                    record.followups = [q for q in verdict["queries"] if q not in seen_queries]
                    queue.extend(record.followups)

            rounds.append(record)

            # 连续两轮一块新资料都没捞到，说明这个方向已经饱和。
            # 只看单轮不够：第一轮没新块可能只是查询词不对，第二轮换个词就命中了。
            stall = stall + 1 if not new else 0
            if stall >= 2:
                stop_reason = "no_new_chunks"
                break
            if not new and not queue:
                stop_reason = "no_new_chunks"
                break
            if total_tokens >= self.budget_tokens:
                stop_reason = "budget"
                break
        else:
            if not queue:
                stop_reason = "queue_empty" if rounds else "no_query"

        # 合并去重后按「首轮保底 + 单文档配额」挑上下文。
        # 直接按分数取 top-N 有两个坑，都实测踩过：
        #   ① 补充轮的块会把首轮命中挤掉——mh07 合并后覆盖从 0.52 掉到 0.44；
        #   ② 一篇长文档能吃满整个预算——mh10 召回了 6 篇，最后一篇占了大半。
        # 先保首轮 top-k（对原问题最直接的检索），再按 RRF 补，且每篇文档最多 3 块。
        ordered = sorted(pool.values(), key=lambda c: scores.get(c.id, 0.0), reverse=True)
        picked: list[Chunk] = []
        taken: set[str] = set()
        per_doc: dict[str, int] = {}
        first_ids = [i for i in (rounds[0].chunk_ids if rounds else []) if i in pool]
        # 首轮保底也要受文档配额约束：否则一篇长文档仍然能靠首轮命中吃满预算，
        # 单测里 10 块全来自同一篇，配额形同虚设——保底保的是「首轮优先」，不是「首轮豁免」。
        for cid in first_ids:
            if len(picked) >= self.max_context_chunks:
                break
            candidate = pool[cid]
            if per_doc.get(candidate.source, 0) >= self.max_docs_cap:
                continue
            picked.append(candidate)
            taken.add(cid)
            per_doc[candidate.source] = per_doc.get(candidate.source, 0) + 1
        for chunk in ordered:
            if len(picked) >= self.max_context_chunks:
                break
            if chunk.id in taken or per_doc.get(chunk.source, 0) >= self.max_docs_cap:
                continue
            picked.append(chunk)
            taken.add(chunk.id)
            per_doc[chunk.source] = per_doc.get(chunk.source, 0) + 1
        chunks = picked

        result = None
        if generate_answer:
            result = generate.answer(question, chunks, base_url=self.base_url, model=self.model)
            citations = generate.check_citations(result, chunks)
        else:
            citations = []

        out = AgenticResult(
            question=question,
            plan=planned,
            rounds=rounds,
            chunks=chunks,
            pool=pool,
            scores=scores,
            result=result,
            citations=citations,
            tokens=total_tokens,
            latency_ms=int((time.time() - started) * 1000),
            stop_reason=stop_reason,
        )
        return out


def oracle_cover(chunks: list[Chunk], reference: str, threshold: float = 0.6) -> float:
    """离线诊断用：用参考答案算「上下文最多能覆盖多少（并集覆盖）」。

    这不是可上线策略——线上没有参考答案。它只回答一个问题：
    「这题的失分是检索没拿到，还是拿到了没答对」。报告里必须标成 oracle。
    """
    from .evaluate import coverage, key_terms

    del threshold  # 保留参数签名兼容调用方
    ref_terms = key_terms(reference)
    if not ref_terms or not chunks:
        return 0.0
    return round(coverage(ref_terms, " ".join(c.text for c in chunks)), 3)