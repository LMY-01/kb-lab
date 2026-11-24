"""评测层：同一批问题，换检索模式 / 参数就看得见指标涨没涨。

四个指标各管一件事，别混着看：
- recall@k  参考答案的要点词有没有被检索回来  → 检索的锅
- mrr       第一个真正相关的块排第几           → 排序质量的锅
- cite      模型引用的 quote 能否在原文逐字找到 → 防假引用
- verdict   答对 / 答偏 / 答错 / 该拒答没答    → 生成与 prompt 的锅

recall 低 + 答错 = 检索问题，改 prompt 救不了。这是最容易踩的坑。
"""
from __future__ import annotations

import json
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import generate
from .ingest import Chunk
from .store import KBStore, tokenize

# 参考答案里这些词不算要点（问句骨架、虚词）
_STOP = {
    "的", "了", "是", "在", "和", "与", "有", "为", "对", "上", "中", "下",
    "个", "我", "你", "他", "这", "那", "什么", "哪些", "如何", "怎么", "为什么",
    "多少", "是否", "可以", "请", "说明", "简述", "列举", "以及", "或", "及", "等", "之", "其", "该",
}


def key_terms(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in _STOP and len(t) >= 1}


def coverage(ref_terms: set[str], text: str) -> float:
    if not ref_terms:
        return 0.0
    got = ref_terms & key_terms(text)
    return len(got) / len(ref_terms)


def is_hit(chunk: Chunk, ref_terms: set[str], threshold: float = 0.6) -> bool:
    return coverage(ref_terms, chunk.text) >= threshold


@dataclass
class ItemResult:
    question: str
    reference: str | None
    negative: bool
    retrieved: list[dict] = field(default_factory=list)
    hit: bool = False
    first_hit_rank: int | None = None
    recall_cover: float = 0.0
    answer: str | None = None
    verdict: str = "unknown"
    cite_total: int = 0
    cite_hit: int = 0
    latency_ms: int = 0
    error: str = ""
    judge_note: str = ""
    attribution: str = ""   # ok / retrieval_miss / generation / refusal_miss


def precision_recall(reference: str, answer: str) -> tuple[float, float]:
    ref_t, ans_t = key_terms(reference), key_terms(answer)
    if not ref_t or not ans_t:
        return 0.0, 0.0
    inter = len(ref_t & ans_t)
    return inter / len(ans_t), inter / len(ref_t)


def overlap_f1(reference: str, answer: str) -> float:
    """答案与参考答案的要点词 F1。

    单看「参考答案被覆盖多少」会冤枉简答题：问「谁提出的」，答「Wei 等人」全对，
    但参考答案里还有半句解释，覆盖率算下来只有 30%。所以同时看精确率。
    """
    ref_t, ans_t = key_terms(reference), key_terms(answer)
    if not ref_t or not ans_t:
        return 0.0
    inter = len(ref_t & ans_t)
    p = inter / len(ans_t)
    r = inter / len(ref_t)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def judge(result: generate.GenerationResult, reference: str | None, negative: bool) -> str:
    """启发式判分：拒答题看有没有正确拒答；正面题看要点词 F1。"""
    answered = bool(result.answer and str(result.answer).strip())
    if negative:
        return "refuse_bad" if answered else "refuse_ok"
    if not answered:
        return "wrong"          # 该答没答，等同答错
    if not reference:
        return "unjudged"       # 没有参考答案，不参与判分
    p, r = precision_recall(reference, str(result.answer))
    # 精确率管「说的对不对」，召回率管「说全没说全」。
    # 只用召回率会冤枉简答题（问谁提出的，答人名就对），只用精确率会放过漏答。
    if p >= 0.8 and r >= 0.7:
        return "correct"
    if p >= 0.6 or r >= 0.6:
        return "partial"
    return "wrong"


def attribute(row: ItemResult, res: generate.GenerationResult) -> str:
    """错在哪：检索没召回 vs 召回了但答错。这两个的修法完全不同。"""
    if row.verdict == "error":
        return "error"
    if row.verdict == "unjudged":
        return "unjudged"
    if row.negative:
        return "ok" if row.verdict == "refuse_ok" else "refusal_miss"
    if row.verdict == "correct":
        return "ok"
    if not row.hit:
        return "retrieval_miss"      # 正确内容压根没进上下文 → 先修检索
    return "generation"              # 上下文里有，模型没用好 → 修 prompt / 换模型


JUDGE_SYSTEM = """你是严格的阅卷人。判断【模型答案】是否回答了【问题】，与【参考答案】是否一致。

标准：
- correct：核心事实正确，措辞不同、内容更简略都算对；
- partial：方向对但缺关键信息，或只答对一部分；
- wrong：事实错误、答非所问、或该答却拒答。

只输出 JSON：{"verdict":"correct|partial|wrong","why":"一句话理由"}"""


def llm_judge(
    question: str,
    reference: str,
    answer: str,
    model: str | None = None,
    base_url: str | None = None,
) -> tuple[str, str]:
    """用模型判分，替代要点词匹配。简答题、同义改写多的时候必须用它。"""
    try:
        raw = generate.chat(
            [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content":
                    f"【问题】{question}\n\n【参考答案】{reference}\n\n【模型答案】{answer}"},
            ],
            base_url=base_url,
            model=model,
        )
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end == -1:
            return "unjudged", "判分输出没有 JSON"
        data = json.loads(raw[start : end + 1])
        v = str(data.get("verdict", ""))
        return (v if v in ("correct", "partial", "wrong") else "unjudged"), str(data.get("why", ""))
    except Exception as exc:  # noqa: BLE001
        return "unjudged", f"判分失败: {exc}"


def evaluate(
    store: KBStore,
    qa_items: Iterable[dict],
    k: int = 5,
    mode: str = "hybrid",
    model: str | None = None,
    use_llm: bool = True,
    use_llm_judge: bool = False,
    base_url: str | None = None,
) -> dict:
    rows: list[ItemResult] = []
    for item in qa_items:
        q = item["question"]
        ref = item.get("reference") or item.get("answer")
        negative = bool(item.get("negative", item.get("unanswerable", False)))
        started = time.time()
        retrieved = store.search(q, k=k, mode=mode)

        row = ItemResult(question=q, reference=ref, negative=negative)
        row.retrieved = [
            {"id": c.id, "source": c.source, "page": c.page, "score": round(s, 4),
             "preview": c.text[:160]}
            for c, s in retrieved
        ]
        if ref and not negative:
            ref_terms = key_terms(ref)
            row.recall_cover = round(max((coverage(ref_terms, c.text) for c, _ in retrieved), default=0.0), 3)
            row.hit = row.recall_cover >= 0.6
            for rank, (c, _) in enumerate(retrieved, 1):
                if is_hit(c, ref_terms, 0.6):
                    row.first_hit_rank = rank
                    break
        else:
            row.hit = None  # type: ignore[assignment]

        if use_llm:
            res = generate.answer(q, [c for c, _ in retrieved], base_url=base_url, model=model)
            row.answer = res.answer
            row.error = res.error
            if not res.ok:
                row.verdict = "error"
            elif use_llm_judge and ref and not negative and res.answer:
                row.verdict, row.judge_note = llm_judge(q, ref, str(res.answer), model=model, base_url=base_url)
            else:
                row.verdict = judge(res, ref, negative)
            checks = generate.check_citations(res, [c for c, _ in retrieved])
            row.cite_total = len(checks)
            row.cite_hit = sum(1 for c in checks if c["quote_hit"])
            row.attribution = attribute(row, res)
        else:
            row.verdict = "retrieval_only"

        row.latency_ms = int((time.time() - started) * 1000)
        rows.append(row)

    return summarize(rows, k=k, mode=mode)


def summarize(rows: list[ItemResult], k: int, mode: str) -> dict:
    pos = [r for r in rows if not r.negative and r.reference]
    neg = [r for r in rows if r.negative]
    judged = [r for r in rows if r.verdict not in ("retrieval_only", "error", "unjudged")]

    def rate(n, d):
        return round(n / d, 4) if d else None

    scores = {
        "recall@k": rate(sum(1 for r in pos if r.hit), len(pos)),
        "mrr": round(sum(1 / r.first_hit_rank for r in pos if r.first_hit_rank) / len(pos), 4) if pos else None,
        "cite": rate(sum(r.cite_hit for r in rows), sum(r.cite_total for r in rows)),
        "correct": rate(sum(1 for r in judged if r.verdict == "correct"), len(judged)),
        "partial": rate(sum(1 for r in judged if r.verdict == "partial"), len(judged)),
        "wrong": rate(sum(1 for r in judged if r.verdict == "wrong"), len(judged)),
        "refuse_ok": rate(sum(1 for r in neg if r.verdict == "refuse_ok"), len(neg)),
    }
    attribution = {
        "ok": sum(1 for r in rows if r.attribution == "ok"),
        "retrieval_miss": sum(1 for r in rows if r.attribution == "retrieval_miss"),
        "generation": sum(1 for r in rows if r.attribution == "generation"),
        "refusal_miss": sum(1 for r in rows if r.attribution == "refusal_miss"),
        "error": sum(1 for r in rows if r.attribution == "error"),
    }
    return {
        "config": {"k": k, "mode": mode, "items": len(rows), "positive": len(pos), "negative": len(neg)},
        "scores": scores,
        "attribution": attribution,
        "rows": [asdict(r) for r in rows],
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def save_run(report: dict, runs_dir: str | Path) -> Path:
    cfg = report["config"]
    stamp = time.strftime("%Y%m%dT%H%M%S")
    out = Path(runs_dir) / f"{stamp}__{cfg['mode']}__k{cfg['k']}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def compare(reports: dict[str, dict]) -> str:
    """把多次 run 摊成一张 markdown 对比表，直接贴 README / 简历。"""
    cols = ["recall@k", "mrr", "cite", "correct", "partial", "wrong", "refuse_ok"]
    head = "| 配置 | " + " | ".join(cols) + " |"
    sep = "|---" * (len(cols) + 1) + "|"
    lines = [head, sep]
    for name, rep in reports.items():
        s = rep["scores"]
        cells = [("—" if s.get(c) is None else f"{s[c]:.3f}") for c in cols]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)