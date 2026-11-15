"""命令行入口：

    kb build data/docs              # 摄入并建索引
    kb ask "混合检索怎么用" --mode hybrid -k 5
    kb eval --mode hybrid -k 5      # 跑一遍评测，落 runs/
    kb eval-compare                 # 对比 runs/ 下所有配置
    kb serve --port 5000            # 起 Web 界面
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import evaluate, generate, ingest
from .store import KBStore

DEFAULT_DB = os.environ.get("KB_DB", "data/chroma")
DEFAULT_DOCS = "data/docs"


def _store(db: str) -> KBStore:
    return KBStore(db)


def cmd_build(args) -> int:
    paths = args.paths or [DEFAULT_DOCS]
    chunks = ingest.ingest_paths(paths, size=args.size, overlap=args.overlap)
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
    hits = store.search(args.question, k=args.k, mode=args.mode)
    print(f"\n检索模式 {args.mode} · k={args.k} · 命中 {len(hits)} 块\n" + "-" * 60)
    for rank, (c, score) in enumerate(hits, 1):
        print(f"[{rank}] {score:.4f}  {c.source}{f' p.{c.page}' if c.page else ''}  #{c.idx}")
        print("    " + c.text[:120].replace("\n", " ") + "...")
    res = generate.answer(args.question, [c for c, _ in hits])
    print("-" * 60)
    if not res.ok:
        print(f"生成失败：{res.error}", file=sys.stderr)
        return 1
    print(f"答案：{res.answer or '（资料中没有答案）'}")
    if res.reason:
        print(f"说明：{res.reason}")
    checks = generate.check_citations(res, [c for c, _ in hits])
    for ck in checks:
        mark = "✓" if ck["quote_hit"] else "✗"
        print(f"  {mark} {ck['chunk_id']}: {ck['quote'][:70]}")
    print(f"耗时 {res.latency_ms}ms")
    return 0


def cmd_eval(args) -> int:
    store = _store(args.db)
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


def cmd_serve(args) -> int:
    from .web import create_app

    app = create_app(args.db)
    print(f"知识库 {args.db}：{KBStore(args.db).count()} 块 → http://{args.host}:{args.port}")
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
    a.set_defaults(func=cmd_ask)

    e = sub.add_parser("eval", help="跑评测")
    e.add_argument("--qa", default="data/qa.json")
    e.add_argument("--mode", default="hybrid", choices=["hybrid", "vector", "bm25"])
    e.add_argument("-k", type=int, default=5)
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--runs", default="runs")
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
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())