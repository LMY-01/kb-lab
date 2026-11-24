"""Agentic 检索的评测层：同一批题，换检索策略，看质量 / 延迟 / 成本怎么互换。

沿用 P1（AgentCrucible）那套三条硬规矩，一条不改：

1. **准确率不能单独汇报**。准确率 99% 但延迟翻三倍、成本翻倍，线上照样不能用。
   所以每份报告必须同时给出质量分、P50/P95 延迟、每问 token/成本。
2. **过程也要评**，不只看最后答对没答对。检索管线有 8 个可判定的环节
   （拆查询 → 首轮召回 → 自检 → 补检 → 合并 → 引用 → 作答 → 停止），
   哪一环塌了要能一眼看出来，否则只看到「答对率降了」根本不知道该改哪。
3. **单轮数字不可引用**。同一配置跑多轮，报中位数和区间；区间宽度以内的差异是噪声。
   P1 在 13 条题上量到过 0.045 的区间宽度——那就是教训。

一个刻意的限制：**判分归因可以用参考答案，检索过程绝不能**。
参考答案只出现在评测侧（算 gold 覆盖、判对错），系统本身看不到；
自检一律走 LLM 判断「够不够」，与线上一致。
"""
from __future__ import annotations

import hashlib
import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import agentic, evaluate
from .store import KBStore

# 预留配置：每个都能直接跑，方便做消融对比
CONFIGS = {
    "once": {"runner": "once", "planner": "none", "stance": "lenient"},
    "agentic-lenient": {"runner": "agentic", "planner": "rule", "stance": "lenient"},
    "agentic-strict": {"runner": "agentic", "planner": "rule", "stance": "strict"},
    "agentic-llmplan": {"runner": "agentic", "planner": "llm", "stance": "lenient"},
    "routed": {"runner": "routed", "planner": "rule", "stance": "lenient"},
    "routed-llmplan": {"runner": "routed", "planner": "llm", "stance": "lenient"},
}

# 阶段顺序就是执行顺序，报告里的漏斗按这个排
STAGES = [
    ("plan", "拆查询"),
    ("first_recall", "首轮召回"),
    ("coverage", "覆盖自检"),
    ("requery", "补检增益"),
    ("context", "上下文覆盖"),
    ("cite", "引用逐字"),
    ("answer", "作答判定"),
    ("stop", "停止决策"),
]


@dataclass
class Row:
    qid: str
    question: str
    reference: str = ""
    tier: str = "gold"
    negative: bool = False
    route: str = ""
    rounds: int = 0
    stop_reason: str = ""
    new_chunks: int = 0
    context_chunks: int = 0
    context_docs: int = 0
    tokens: int = 0
    latency_ms: int = 0
    recall_cover: float = 0.0        # 合并上下文对参考答案的覆盖（oracle，仅诊断用）
    first_cover: float = 0.0         # 首轮的覆盖
    hit: bool = False
    answer: str | None = None
    verdict: str = "unknown"
    judge_note: str = ""
    cite_total: int = 0
    cite_hit: int = 0
    attribution: str = ""
    subqueries: list[str] = field(default_factory=list)
    stages: list[dict] = field(default_factory=list)
    error: str = ""
    requery_new_chunks: int | None = None


def _stage(name: str, verdict: str, note: str = "") -> dict:
    return {"name": name, "verdict": verdict, "note": note}


def _stage_verdicts(row: Row, planned_multi: bool, round_checks: list[str]) -> list[dict]:
    """把一次检索拆成 8 个可判定的环节。verdict 取 pass / warn / fail / n/a。"""
    stages: list[dict] = []

    # 1. 拆查询：多跳题该拆，单跳题不该被硬拆
    if not planned_multi:
        if row.tier == "multihop" and not row.negative:
            stages.append(_stage("plan", "fail", "多跳题未拆出子查询"))
        else:
            stages.append(_stage("plan", "pass" if row.rounds <= 1 else "warn",
                                 f"单跳题跑了 {row.rounds} 轮"))
    else:
        stages.append(_stage("plan", "pass" if len(row.subqueries) > 1 else "fail",
                             f"拆出 {len(row.subqueries)} 条"))

    # 2. 首轮召回：第一次检索有没有把 gold 内容捞进来
    if row.negative:
        stages.append(_stage("first_recall", "n/a", "拒答题不判召回"))
    else:
        v = "pass" if row.first_cover >= 0.6 else ("warn" if row.first_cover >= 0.3 else "fail")
        stages.append(_stage("first_recall", v, f"覆盖 {row.first_cover:.2f}"))

    # 3. 覆盖自检：自检有没有给出有效判断（失败降级要暴露出来）
    failed = any(c == "failed" for c in round_checks)
    skipped = not round_checks or all(c in ("skipped", "") for c in round_checks)
    stages.append(_stage("coverage", "fail" if failed else ("n/a" if skipped else "pass"),
                         "自检异常" if failed else ("未启用" if skipped else "已判定")))

    # 4. 补检增益：只统计第 2 轮及之后的增量，防止首轮命中掩盖补检无效
    if row.rounds <= 1:
        stages.append(_stage("requery", "n/a", "单轮"))
    else:
        gain = row.new_chunks if row.requery_new_chunks is None else row.requery_new_chunks
        stages.append(_stage("requery", "pass" if gain > 0 else "warn",
                             f"补检新增 {gain} 块"))

    # 5. 上下文覆盖：合并去重后的上下文够不够（不够就是检索的锅，改 prompt 没用）
    if row.negative:
        stages.append(_stage("context", "n/a", "拒答题"))
    else:
        v = "pass" if row.recall_cover >= 0.6 else ("warn" if row.recall_cover >= 0.3 else "fail")
        stages.append(_stage("context", v, f"覆盖 {row.recall_cover:.2f}"))

    # 6. 引用：quote 能否在原文逐字找到
    if row.cite_total == 0:
        stages.append(_stage("cite", "n/a", "未给引用"))
    else:
        stages.append(_stage("cite", "pass" if row.cite_hit == row.cite_total else "fail",
                             f"{row.cite_hit}/{row.cite_total}"))

    # 7. 作答
    v = {"correct": "pass", "partial": "warn", "wrong": "fail",
         "refuse_ok": "pass", "refuse_bad": "fail"}.get(row.verdict, "n/a")
    stages.append(_stage("answer", v, row.verdict))

    # 8. 停止决策：够了就停是最好的；跑满轮数说明自检没收敛
    v = "pass" if row.stop_reason in ("enough", "no_new_chunks", "single_pass", "queue_empty") else "warn"
    stages.append(_stage("stop", v, row.stop_reason))
    return stages


def _cover(texts: list[str], reference: str) -> float:
    """参考答案的要点词被这堆材料覆盖了多少（**并集**）。

    多跳题必须按并集算：答案本来就分散在几篇文档里，单块最大覆盖永远上不去，
    拿它当 hit 判据会让所有跨文档题都判成「没检索到」——第一版就是这么错的，
    结果 recall 全 0，看上去像检索崩了，其实是度量崩了。
    """
    ref_terms = evaluate.key_terms(reference)
    if not ref_terms:
        return 0.0
    return round(evaluate.coverage(ref_terms, " ".join(texts)), 3)


def run_one(store: KBStore, item: dict, cfg: dict, model: str | None = None,
            k: int = 5, mode: str = "hybrid", max_rounds: int = 3,
            max_context_chunks: int = 8, use_llm_judge: bool = True) -> Row:
    question = item["question"]
    reference = item.get("reference") or item.get("answer")
    negative = bool(item.get("negative", item.get("unanswerable", False)))
    qid = item.get("id") or f"q{hashlib.sha256(question.encode('utf-8')).hexdigest()[:6]}"

    searcher = agentic.AgenticSearch(
        store, k=k, mode=mode, planner=cfg.get("planner", "rule"),
        max_rounds=max_rounds, check=cfg.get("runner") != "once",
        max_context_chunks=max_context_chunks, model=model, stance=cfg.get("stance", "lenient"),
    )

    if cfg.get("runner") == "routed":
        from .route import RoutedSearch

        out = RoutedSearch(searcher, planner=cfg.get("planner", "rule")).run(question)
    elif cfg.get("runner") == "once":
        out = searcher.search_once(question)
    else:
        out = searcher.run(question)

    row = Row(
        qid=qid,
        question=question,
        reference=reference or "",
        tier=item.get("tier", "gold"),
        negative=negative,
        route=out.route or ("multi" if out.plan.is_multi else "single"),
        rounds=out.search_calls,
        stop_reason=out.stop_reason,
        new_chunks=sum(r.new_chunks for r in out.rounds),
        requery_new_chunks=sum(r.new_chunks for r in out.rounds[1:]),
        context_chunks=len(out.chunks),
        context_docs=len({c.source for c in out.chunks}),
        tokens=out.total_tokens,
        latency_ms=out.latency_ms,
        subqueries=out.plan.subqueries,
    )

    # 评测侧才用的 gold 覆盖：回答「失分是没检索到，还是检索到了没答对」
    if reference and not negative:
        row.recall_cover = _cover([c.text for c in out.chunks], reference)
        first_ids = out.rounds[0].chunk_ids if out.rounds else []
        first_texts = [out.pool[i].text for i in first_ids if i in out.pool]
        row.first_cover = _cover(first_texts, reference)
        row.hit = row.recall_cover >= 0.6

    res = out.result
    if res is None:
        row.verdict = "error"
        row.error = "没有生成答案"
    elif not res.ok:
        row.verdict = "error"
        row.error = res.error
    else:
        row.answer = res.answer
        if use_llm_judge and reference and not negative and res.answer:
            row.verdict, row.judge_note = evaluate.llm_judge(
                question, reference, str(res.answer), model)
        else:
            row.verdict = evaluate.judge(res, reference, negative)
        row.cite_total = len(out.citations)
        row.cite_hit = sum(1 for c in out.citations if c["quote_hit"])
        row.attribution = evaluate.attribute(
            type("R", (), {"negative": negative, "verdict": row.verdict, "hit": row.hit})(), res)

    # 每轮现场单独传进去：自检有没有失败，只有轮次记录才知道
    row.stages = _stage_verdicts(row, out.plan.is_multi, [r.check for r in out.rounds])
    return row


def summarize(rows: list[Row], cfg_name: str, repeat: int = 1) -> dict:
    pos = [r for r in rows if not r.negative]
    neg = [r for r in rows if r.negative]
    judged = [r for r in rows if r.verdict in ("correct", "partial", "wrong", "refuse_ok", "refuse_bad")]

    def rate(n: int, d: int) -> float | None:
        return round(n / d, 4) if d else None

    quality_rows = [r for r in judged if not r.negative]
    quality = None
    if quality_rows:
        quality = round(sum(1.0 if r.verdict == "correct" else (0.5 if r.verdict == "partial" else 0.0)
                            for r in quality_rows) / len(quality_rows), 4)

    latencies = sorted(r.latency_ms for r in rows)
    tokens = [r.tokens for r in rows]

    def pct(values: list, q: float) -> float:
        if not values:
            return 0.0
        idx = min(len(values) - 1, max(0, round(q * (len(values) - 1))))
        return round(values[idx], 1)

    stages: dict[str, dict] = {}
    for name, label in STAGES:
        counts = {"pass": 0, "warn": 0, "fail": 0, "n/a": 0}
        for r in rows:
            for s in r.stages:
                if s["name"] == name:
                    counts[s["verdict"] if s["verdict"] in counts else "n/a"] += 1
        stages[name] = {"label": label, **counts,
                        "rate": round(counts["pass"] / len(rows), 4) if rows else 0.0}

    def tier_stats(tier: str) -> dict | None:
        subset = [r for r in judged if r.tier == tier and not r.negative]
        if not subset:
            return None
        q = sum(1.0 if r.verdict == "correct" else (0.5 if r.verdict == "partial" else 0.0) for r in subset) / len(subset)
        return {"tasks": len(subset), "quality": round(q, 4),
                "gate": "pass" if q >= 0.75 else "fail"}

    by_route: dict[str, dict] = {}
    for kind in ("single", "multi"):
        subset = [r for r in judged if r.route == kind and not r.negative]
        if subset:
            q = sum(1.0 if r.verdict == "correct" else (0.5 if r.verdict == "partial" else 0.0) for r in subset) / len(subset)
            by_route[kind] = {
                "tasks": len(subset),
                "quality": round(q, 4),
                "rounds": round(statistics.mean([r.rounds for r in subset]), 2),
                "latency_p50": pct(sorted(r.latency_ms for r in subset), 0.5) / 1000,
            }

    return {
        "config": cfg_name,
        "repeat": repeat,
        "items": len(rows),
        "scores": {
            "quality": quality,
            "recall@k": rate(sum(1 for r in pos if r.hit), len(pos)),
            "cite": rate(sum(r.cite_hit for r in rows), sum(r.cite_total for r in rows)),
            "correct": rate(sum(1 for r in judged if r.verdict == "correct"), len(judged)),
            "partial": rate(sum(1 for r in judged if r.verdict == "partial"), len(judged)),
            "wrong": rate(sum(1 for r in judged if r.verdict == "wrong"), len(judged)),
            "refuse_ok": rate(sum(1 for r in neg if r.verdict == "refuse_ok"), len(neg)),
        },
        "ops": {
            "rounds_mean": round(statistics.mean([r.rounds for r in rows]), 2) if rows else 0,
            "rounds_p50": pct(sorted(r.rounds for r in rows), 0.5),
            "latency_p50_s": round(pct(latencies, 0.5) / 1000, 2),
            "latency_p95_s": round(pct(latencies, 0.95) / 1000, 2),
            "tokens_p50": pct(sorted(tokens), 0.5),
            "tokens_mean": round(statistics.mean(tokens), 0) if tokens else 0,
            "docs_mean": round(statistics.mean([r.context_docs for r in rows]), 2) if rows else 0,
            "stop_breakdown": {k: sum(1 for r in rows if r.stop_reason == k)
                               for k in sorted({r.stop_reason for r in rows})},
        },
        "stages": stages,
        "tier_scores": {t: s for t in ("gold", "silver", "multihop") if (s := tier_stats(t))},
        "by_route": by_route,
        "rows": [asdict(r) for r in rows],
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def merge_repeats(reports: list[dict]) -> dict:
    """多轮采样：报中位数 + 区间。单轮数字不能对外引用，这是 P1 踩过的坑。"""
    if not reports:
        return {}
    if len(reports) < 2:
        base = json.loads(json.dumps(reports[0]))
        # 单轮不报区间：区间宽度 0 会被误读成「很稳」，实际是没采样。
        base["repeat"] = 1
        return base

    # 选质量分居中的那一轮作为代表，避免固定取首轮带入极端样本的逐题卡片
    ranked = sorted(
        reports,
        key=lambda r: (r.get("scores", {}).get("quality") is not None, r.get("scores", {}).get("quality") or 0.0),
    )
    base = json.loads(json.dumps(ranked[len(ranked) // 2]))

    interval_keys = ("quality", "recall@k", "correct", "cite")
    all_score_keys = ("quality", "recall@k", "correct", "partial", "wrong", "cite", "refuse_ok")
    intervals: dict[str, dict] = {}
    for key in all_score_keys:
        vals = [r["scores"].get(key) for r in reports if r["scores"].get(key) is not None]
        if vals:
            base["scores"][key] = round(statistics.median(vals), 4)
            if key in interval_keys:
                intervals[key] = {"min": round(min(vals), 4), "max": round(max(vals), 4),
                                  "width": round(max(vals) - min(vals), 4)}
    for key in ("latency_p50_s", "latency_p95_s", "tokens_p50", "tokens_mean", "rounds_mean", "docs_mean"):
        vals = [r["ops"].get(key) for r in reports if r["ops"].get(key) is not None]
        if vals:
            base["ops"][key] = round(statistics.median(vals), 2)
    base["repeat"] = len(reports)
    base["intervals"] = intervals
    base["all_runs"] = [{"scores": r["scores"], "ops": r["ops"]} for r in reports]
    return base


def save(report: dict, out_dir: str | Path, name: str | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path = out_dir / f"{stamp}__{name or report.get('config', 'run')}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def format_table(reports: dict[str, dict]) -> str:
    """命令行和 README 共用的对比表。"""
    cols = ["quality", "recall@k", "correct", "cite"]
    head = "| 配置 | 质量分 | recall | 答对 | 引用 | 轮数 | P50 | P95 | token |"
    lines = [head, "|" + "---|" * 9]
    for name, rep in reports.items():
        s, o = rep["scores"], rep["ops"]
        cells = [("—" if s.get(c) is None else f"{s[c]:.3f}") for c in cols]
        lines.append(
            f"| {name} | " + " | ".join(cells)
            + f" | {o['rounds_mean']} | {o['latency_p50_s']}s | {o['latency_p95_s']}s | {o['tokens_p50']} |"
        )
    return "\n".join(lines)