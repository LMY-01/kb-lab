"""命令行入口：

    kb build data/docs              # 摄入并建索引
    kb ask "混合检索怎么用"          # 智能路由问答（单跳一次/多跳迭代）
    kb docs                         # 查看已索引文档
    kb delete <doc_id_or_source>    # 删除指定文档切片
    kb eval --mode hybrid -k 5      # 跑一遍评测，落 runs/
    kb eval-compare                 # 对比 runs/ 下所有配置
    kb agentic --qa data/qa_mixed.json --configs once,routed --repeat 3
    kb report runs/...json --out report.html
    kb serve --port 5000            # 起 Web 界面
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import agentic, evaluate, ingest, route as routing
from .store import KBStore

DEFAULT_DB = os.environ.get("KB_DB", "data/chroma")
DEFAULT_DOCS = "data/docs"


def _store(db: str, hybrid_weights: tuple[float, float] = (1.0, 1.5)) -> KBStore:
    return KBStore(db, hybrid_weights=hybrid_weights)


def _parse_weights(raw: str | None) -> tuple[float, float]:
    if not raw:
        return (1.0, 1.5)
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"hybrid-weights 必须是两位数，例如 1.0,1.5（收到: {raw!r}）")
    return (float(parts[0]), float(parts[1]))


def cmd_build(args) -> int:
    paths = args.paths or [DEFAULT_DOCS]
    try:
        chunks = ingest.ingest_paths(paths, size=args.size, overlap=args.overlap)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not chunks:
        print(f"没有找到可摄入的文件（支持 .pdf/.docx/.md/.txt）：{paths}", file=sys.stderr)
        return 1
    ingest.save_chunks(chunks, Path(args.db).parent / "chunks.jsonl")
    store = _store(args.db)
    if args.reset:
        store.reset()
    added = store.add_chunks(chunks)
    docs = len({c.doc_id for c in chunks})
    print(f"摄入 {docs} 篇文档 → {len(chunks)} 块，新入库 {added} 块，库内共 {store.count()} 块")
    print(f"切片参数 size={args.size} overlap={args.overlap}")
    return 0


def cmd_ask(args) -> int:
    store = _store(args.db)
    if store.count() == 0:
        print("知识库是空的，先跑 `kb build`", file=sys.stderr)
        return 1

    retrieval_only = args.retrieval_only
    planner = "rule" if retrieval_only and args.planner == "llm" else args.planner
    searcher = agentic.AgenticSearch(
        store,
        k=args.k,
        mode=args.mode,
        planner=planner,
        max_rounds=args.max_rounds,
        check=not retrieval_only,
        model=args.model,
    )
    if args.strategy == "once":
        out = searcher.search_once(args.question, generate_answer=not retrieval_only)
        out.route = "single"
    elif args.strategy == "routed":
        out = routing.RoutedSearch(searcher, planner=planner).run(
            args.question, generate_answer=not retrieval_only
        )
    else:
        out = searcher.run(args.question, generate_answer=not retrieval_only)
        out.route = "multi" if out.plan.is_multi else "single"

    if args.json:
        payload = {
            "question": out.question,
            "strategy": args.strategy,
            "mode": args.mode,
            "k": args.k,
            "route": out.route,
            "subqueries": out.plan.subqueries,
            "rounds": [
                {
                    "index": r.index,
                    "query": r.query,
                    "hits": r.hits,
                    "new_chunks": r.new_chunks,
                    "check": r.check,
                    "missing": r.missing,
                    "latency_ms": r.latency_ms,
                }
                for r in out.rounds
            ],
            "stop_reason": out.stop_reason,
            "tokens": out.total_tokens,
            "latency_ms": out.latency_ms,
            "answer": out.result.answer if out.result else None,
            "reason": (out.result.error or out.result.reason) if out.result else "",
            "ok": True if out.result is None else out.result.ok,
            "chunks": [
                {
                    "id": c.id,
                    "source": c.source,
                    "page": c.page,
                    "idx": c.idx,
                    "score": round(out.scores.get(c.id, 0.0), 4),
                    "text": c.text,
                }
                for c in out.chunks
            ],
            "citations": out.citations,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["ok"] else 1

    print(
        f"\n策略 {args.strategy}（路由 {out.route}） · 模式 {args.mode} · k={args.k} · "
        f"{out.search_calls} 轮 · 上下文 {len(out.chunks)} 块 · 停止 {out.stop_reason}\n"
        + "-" * 60
    )
    if len(out.plan.subqueries) > 1:
        print("拆出查询：" + " ｜ ".join(out.plan.subqueries))
    for rank, c in enumerate(out.chunks, 1):
        score = out.scores.get(c.id, 0.0)
        print(f"[{rank}] {score:.4f}  {c.source}{f' p.{c.page}' if c.page else ''}  #{c.idx}")
        print("    " + c.text[:120].replace("\n", " ") + "...")

    if retrieval_only:
        print(f"耗时 {out.latency_ms}ms")
        return 0

    res = out.result
    print("-" * 60)
    if res is None or not res.ok:
        print(f"生成失败：{res.error if res else '无生成结果'}", file=sys.stderr)
        return 1
    print(f"答案：{res.answer or '（资料中没有答案）'}")
    if res.reason:
        print(f"说明：{res.reason}")
    for ck in out.citations:
        mark = "✓" if ck["quote_hit"] else "✗"
        print(f"  {mark} {ck['chunk_id']}: {ck['quote'][:70]}")
    print(f"耗时 {out.latency_ms}ms · {out.total_tokens} tokens")
    return 0


def cmd_docs(args) -> int:
    store = _store(args.db)
    docs = store.list_documents()
    if not docs:
        print("知识库是空的")
        return 0
    print(f"共 {len(docs)} 篇文档，{store.count()} 个知识块：\n")
    print(f"{'DOC_ID':<32} {'SOURCE':<36} {'CHUNKS':>6} {'PAGES':>5}")
    print("-" * 83)
    for d in docs:
        pages = str(d["pages"]) if d["pages"] else "—"
        print(f"{d['doc_id']:<32} {d['source']:<36} {d['chunks']:>6} {pages:>5}")
    return 0


def cmd_delete(args) -> int:
    store = _store(args.db)
    removed = store.delete_document(args.target)
    if removed == 0:
        print(f"未找到匹配的文档（doc_id 或文件名）：{args.target}", file=sys.stderr)
        return 1
    print(f"已删除 {removed} 块（目标：{args.target}），库内剩余 {store.count()} 块")
    return 0


def cmd_eval(args) -> int:
    try:
        weights = _parse_weights(args.hybrid_weights)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    store = _store(args.db, hybrid_weights=weights)
    if store.count() == 0:
        print("知识库是空的，先跑 `kb build`", file=sys.stderr)
        return 1
    qa_path = Path(args.qa)
    items = json.loads(qa_path.read_text(encoding="utf-8"))
    if args.limit:
        items = items[: args.limit]
    report = evaluate.evaluate(
        store,
        items,
        k=args.k,
        mode=args.mode,
        model=args.model,
        use_llm=not args.retrieval_only,
        use_llm_judge=args.llm_judge,
    )
    out = evaluate.save_run(report, args.runs)
    s = report["scores"]
    print(f"\n{report['config']}")
    for key in ("recall@k", "mrr", "cite", "correct", "partial", "wrong", "refuse_ok"):
        val = s.get(key)
        print(f"  {key:<10} {'—' if val is None else f'{val:.3f}'}")
    att = report.get("attribution", {})
    if att:
        print("  错因归因：" + "  ".join(f"{k}={v}" for k, v in att.items() if v))
    print(f"\n明细：{out/'report.json'}")
    return 0


def cmd_eval_compare(args) -> int:
    runs_dir = Path(args.runs)
    reports = {}
    for d in sorted(runs_dir.glob("*/report.json")):
        rep = json.loads(d.read_text(encoding="utf-8"))
        cfg = rep["config"]
        reports[f"{cfg['mode']}@k{cfg['k']}"] = rep
    if not reports:
        print(f"{runs_dir} 下没有 report.json", file=sys.stderr)
        return 1
    table = evaluate.compare(reports)
    print(table)
    if args.out:
        Path(args.out).write_text(table + "\n", encoding="utf-8")
        print(f"\n已写入 {args.out}")
    return 0


def cmd_agentic(args) -> int:
    """跑检索策略对比：同一批题，换一次检索 / 迭代检索 / 按题型路由。"""
    from . import eval_agentic

    store = _store(args.db)
    if store.count() == 0:
        print("知识库是空的，先跑 `kb build`", file=sys.stderr)
        return 1
    items = json.loads(Path(args.qa).read_text(encoding="utf-8"))
    if args.limit:
        items = items[: args.limit]

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [c for c in configs if c not in eval_agentic.CONFIGS]
    if unknown:
        print(f"未知配置：{unknown}（可选 {list(eval_agentic.CONFIGS)}）", file=sys.stderr)
        return 1

    reports: dict[str, dict] = {}
    for name in configs:
        cfg = eval_agentic.CONFIGS[name]
        runs = []
        for r in range(args.repeat):
            print(f"\n=== {name} 第 {r + 1}/{args.repeat} 轮（{len(items)} 题）===")
            rows = []
            for i, item in enumerate(items, 1):
                row = eval_agentic.run_one(
                    store, item, cfg, model=args.model, k=args.k, mode=args.mode,
                    max_rounds=args.max_rounds, use_llm_judge=not args.no_judge,
                )
                rows.append(row)
                print(f"  [{i}/{len(items)}] {row.verdict:<10} 轮{row.rounds} "
                      f"{row.latency_ms / 1000:5.1f}s {row.tokens:6d}tok  {row.question[:36]}")
            runs.append(eval_agentic.summarize(rows, name, repeat=args.repeat))
        reports[name] = eval_agentic.merge_repeats(runs) if len(runs) > 1 else runs[0]

    table = eval_agentic.format_table(reports)
    print("\n" + table)
    if args.out:
        for name, rep in reports.items():
            path = eval_agentic.save(rep, args.out, name)
            print(f"明细：{path}")
            if args.report_out:
                from . import report_kb

                html_path = Path(args.report_out).with_name(f"{name}.html") if len(reports) > 1 \
                    else Path(args.report_out)
                print(f"报告：{report_kb.write(rep, str(html_path), model=args.model or '', title=f'检索评测 · {name}')}")
        Path(args.out, "compare.md").write_text(table + "\n", encoding="utf-8")
        print(f"对比表：{Path(args.out, 'compare.md')}")
    return 0


def cmd_report(args) -> int:
    from . import report_kb

    src = Path(args.json_path)
    if not src.exists():
        print(f"找不到评测 JSON：{src}", file=sys.stderr)
        return 1
    rep = json.loads(src.read_text(encoding="utf-8"))
    out = args.out or str(src.with_suffix(".html"))
    title = args.title or f"检索评测 · {rep.get('config', src.stem)}"
    written = report_kb.write(rep, out, model=args.model or "", title=title)
    print(f"已生成报告：{written}")
    return 0


def cmd_serve(args) -> int:
    from .web import create_app

    app = create_app(args.db, warmup=not args.no_warmup)
    store = app.extensions["kb_store"]
    print(f"知识库 {args.db}：{store.count()} 块 → http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="kb", description="个人知识库：本地检索 + 带出处的问答")
    ap.add_argument("--db", default=DEFAULT_DB, help=f"Chroma 库路径（默认 {DEFAULT_DB}）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="摄入文档并建索引")
    b.add_argument("paths", nargs="*", help=f"文件或目录（默认 {DEFAULT_DOCS}）")
    b.add_argument("--size", type=int, default=400)
    b.add_argument("--overlap", type=int, default=80)
    b.add_argument("--reset", action="store_true", help="先清空索引")
    b.set_defaults(func=cmd_build)

    a = sub.add_parser("ask", help="问一个问题")
    a.add_argument("question")
    a.add_argument("--mode", default="hybrid", choices=["hybrid", "vector", "bm25"])
    a.add_argument("-k", type=int, default=5)
    a.add_argument("--strategy", default="routed", choices=["routed", "once", "agentic"],
                   help="检索策略：routed（按题型分流）/ once（一次检索）/ agentic（全量迭代）")
    a.add_argument("--planner", default="rule", choices=["rule", "llm"], help="多跳拆查询方式")
    a.add_argument("--max-rounds", type=int, default=3)
    a.add_argument("--model", default=None, help="覆盖默认模型")
    a.add_argument("--retrieval-only", action="store_true", help="只做检索，不调大模型")
    a.add_argument("--json", action="store_true", help="输出结构化 JSON")
    a.set_defaults(func=cmd_ask)

    d = sub.add_parser("docs", help="列出已索引文档")
    d.set_defaults(func=cmd_docs)

    rm = sub.add_parser("delete", help="按 doc_id 或文件名删除文档切片")
    rm.add_argument("target", help="文档 doc_id 或 source 文件名")
    rm.set_defaults(func=cmd_delete)

    e = sub.add_parser("eval", help="跑评测")
    e.add_argument("--qa", default="data/qa.json")
    e.add_argument("--mode", default="hybrid", choices=["hybrid", "vector", "bm25"])
    e.add_argument("-k", type=int, default=5)
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--runs", default="runs")
    e.add_argument("--model", default=None, help="覆盖默认模型")
    e.add_argument("--hybrid-weights", default=None, help="vector,bm25 权重，如 1.0,1.5")
    e.add_argument("--retrieval-only", action="store_true", help="只测检索，不调模型")
    e.add_argument("--llm-judge", action="store_true", help="用模型判分（更准，耗时更久）")
    e.set_defaults(func=cmd_eval)

    c = sub.add_parser("eval-compare", help="汇总所有 run 的对比表")
    c.add_argument("--runs", default="runs")
    c.add_argument("--out", default="")
    c.set_defaults(func=cmd_eval_compare)

    s = sub.add_parser("serve", help="起 Web 界面")
    s.add_argument("--port", type=int, default=5000)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--no-warmup", action="store_true", help="跳过启动时的模型预热")
    s.set_defaults(func=cmd_serve)

    g = sub.add_parser("agentic", help="检索策略对比：一次检索 / 迭代检索 / 路由")
    g.add_argument("--qa", default="data/qa.json")
    g.add_argument("--configs", default="once,routed",
                   help="逗号分隔，可选 " + ", ".join(["once", "agentic-lenient", "agentic-strict",
                                                        "agentic-llmplan", "routed", "routed-llmplan"]))
    g.add_argument("--mode", default="hybrid", choices=["hybrid", "vector", "bm25"])
    g.add_argument("-k", type=int, default=5)
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--repeat", type=int, default=1, help="多轮采样，报中位数和区间")
    g.add_argument("--max-rounds", type=int, default=3)
    g.add_argument("--model", default=None, help="覆盖默认模型")
    g.add_argument("--no-judge", action="store_true", help="不用 LLM 判分（快，但简答题会偏严）")
    g.add_argument("--out", default="runs/agentic")
    g.add_argument("--report-out", default="", help="生成 HTML 报告（每个配置一个文件）")
    g.set_defaults(func=cmd_agentic)

    rp = sub.add_parser("report", help="从已保存的 agentic 评测 JSON 渲染 HTML 报告")
    rp.add_argument("json_path", help="eval_agentic 保存的 JSON 路径")
    rp.add_argument("--out", default="", help="输出 HTML 路径（默认同目录 .html）")
    rp.add_argument("--title", default="", help="报告标题")
    rp.add_argument("--model", default="", help="报告页头显示的模型名")
    rp.set_defaults(func=cmd_report)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
