"""检索评测报告：大盘 + 阶段漏斗 + 逐题三栏对照。

为什么不直接调 P1 的 `arlab.report.write`：那份报告的表头是 TTFT / 工具调用 / 端到端，
搬到检索层就是错的数字——非流式的本地检索没有 TTFT，硬塞一个 0.0s 只会让人误读。
宁可重写一百行，也不摆一个「看着熟悉、其实不对」的指标。

样式内嵌自包含，不依赖外部路径，离线打开即用。
"""
from __future__ import annotations

import html
import os

CSS = """
:root{
  --bg:#0f1115; --panel:#161a22; --fg:#e6e8ee; --muted:#8b93a7;
  --border:#252b36; --ok:#3fb950; --warn:#d29922; --fail:#f85149; --accent:#58a6ff;
}
*{box-sizing:border-box}
body{margin:0;padding:28px;background:var(--bg);color:var(--fg);
  font-family:-apple-system,"Segoe UI",system-ui,sans-serif;
  font-size:14px;line-height:1.6}
h1{font-size:20px;margin:0 0 4px}
h2{font-size:15px;margin:28px 0 10px;color:var(--muted);font-weight:600;
  text-transform:uppercase;letter-spacing:.06em}
.muted{color:var(--muted)}
.mono{font-family:"JetBrains Mono","Cascadia Code",Consolas,monospace;font-size:12.5px}
.board{display:flex;flex-wrap:wrap;gap:14px;margin:18px 0 8px}
.kpi{background:var(--panel);border:1px solid var(--border);border-radius:10px;
  padding:14px 18px;min-width:132px}
.kpi .k{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.08em}
.kpi .v{font-size:24px;font-weight:650;margin-top:4px}
.kpi .v.ok{color:var(--ok)} .kpi .v.warn{color:var(--warn)} .kpi .v.fail{color:var(--fail)}
.gate{display:inline-block;padding:2px 10px;border-radius:999px;font-size:12px;font-weight:600}
.gate.pass{background:rgba(63,185,80,.15);color:var(--ok);border:1px solid rgba(63,185,80,.4)}
.gate.fail{background:rgba(248,81,73,.15);color:var(--fail);border:1px solid rgba(248,81,73,.4)}
table{border-collapse:collapse;width:100%;margin-top:6px}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--border);font-size:13px}
th{color:var(--muted);font-weight:500;font-size:12px;text-transform:uppercase}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.bar{height:6px;border-radius:3px;background:var(--border);overflow:hidden;min-width:90px}
.bar>i{display:block;height:100%;background:var(--ok)}
.card{background:var(--panel);border:1px solid var(--border);border-left:3px solid var(--border);
  border-radius:10px;padding:16px 18px;margin-bottom:16px}
.card.ok{border-left-color:var(--ok)} .card.bad{border-left-color:var(--fail)}
.card h3{margin:0 0 2px;font-size:15px}
.tag{font-size:11px;padding:1px 7px;border-radius:4px;margin-left:8px;vertical-align:2px}
.tag.ok{background:rgba(63,185,80,.15);color:var(--ok)}
.tag.bad{background:rgba(248,81,73,.15);color:var(--fail)}
.compare{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;margin-top:12px}
@media(max-width:960px){.compare{grid-template-columns:1fr}}
.col{background:#11151c;border:1px solid var(--border);border-radius:8px;overflow:hidden}
.col>h4{margin:0;padding:7px 11px;font-size:11.5px;color:var(--muted);
  background:#141922;border-bottom:1px solid var(--border);text-transform:uppercase;letter-spacing:.06em}
.card.bad .col.model{border-color:rgba(248,81,73,.35)}
.col pre{margin:0;padding:11px;white-space:pre-wrap;word-break:break-word;
  font-family:"JetBrains Mono","Cascadia Code",Consolas,monospace;font-size:12px;
  max-height:280px;overflow:auto}
.diag{margin-top:10px;padding:8px 12px;border:1px solid rgba(210,153,34,.35);
  background:rgba(210,153,34,.07);border-radius:8px;font-size:12.5px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.chip{font-size:11.5px;padding:2px 9px;border-radius:999px;border:1px solid var(--border);color:var(--muted)}
.chip.pass{color:var(--ok);border-color:rgba(63,185,80,.4);background:rgba(63,185,80,.08)}
.chip.warn{color:var(--warn);border-color:rgba(210,153,34,.4);background:rgba(210,153,34,.08)}
.chip.fail{color:var(--fail);border-color:rgba(248,81,73,.4);background:rgba(248,81,73,.08)}
.chip.na{opacity:.45}
footer{margin-top:32px;color:var(--muted);font-size:12px;border-top:1px solid var(--border);padding-top:14px}
"""

TIER_NAME = {"gold": "黄金集", "silver": "白银集", "multihop": "跨文档多跳"}


def _esc(text) -> str:
    return html.escape(str(text if text is not None else ""), quote=True)


def _kpi(label: str, value: str, note: str = "", cls: str = "") -> str:
    return (
        f"<div class='kpi'><div class='k'>{_esc(label)}</div>"
        f"<div class='v {cls}'>{_esc(value)}</div>"
        f"<div class='muted' style='font-size:11.5px'>{_esc(note)}</div></div>"
    )


def _stage_funnel(stages: dict) -> str:
    rows = []
    for key, s in stages.items():
        applicable = s["pass"] + s["warn"] + s["fail"]
        rate = (s["pass"] / applicable) if applicable else 0.0
        cls = "ok" if rate >= 0.99 else ("warn" if rate >= 0.5 else "fail")
        rows.append(
            f"<tr><td>{_esc(s.get('label') or key)}</td>"
            f"<td class='num'>{s['pass']}</td><td class='num'>{s['warn']}</td>"
            f"<td class='num'>{s['fail']}</td><td class='num'>{s.get('n/a', 0)}</td>"
            f"<td><div class='bar'><i style='width:{rate:.0%}'></i></div></td>"
            f"<td class='num' style='color:var(--{cls})'>{'—' if not applicable else f'{rate:.0%}'}</td></tr>"
        )
    return (
        "<h2>阶段漏斗</h2><table><tr><th>环节</th><th class='num'>PASS</th><th class='num'>WARN</th>"
        "<th class='num'>FAIL</th><th class='num'>N/A</th><th style='width:130px'>分布</th>"
        "<th class='num'>通过率</th></tr>" + "".join(rows) + "</table>"
    )


def _tier_board(tier_scores: dict) -> str:
    if not tier_scores:
        return ""
    rows = []
    for tier, sc in tier_scores.items():
        q = sc["quality"]
        cls = "ok" if q >= 0.75 else ("warn" if q >= 0.6 else "fail")
        gate = "pass" if sc["gate"] == "pass" else "fail"
        rows.append(
            f"<tr><td>{_esc(TIER_NAME.get(tier, tier))}</td>"
            f"<td class='num'>{sc['tasks']}</td>"
            f"<td class='num' style='color:var(--{cls})'>{q:.3f}</td>"
            f"<td><span class='gate {gate}'>{'达标' if gate == 'pass' else '未达线'}</span></td></tr>"
        )
    return ("<h2>分档质量</h2><table><tr><th>题集</th><th class='num'>题数</th>"
            "<th class='num'>质量分</th><th>闸门</th></tr>" + "".join(rows) + "</table>")


def _route_board(by_route: dict) -> str:
    if not by_route:
        return ""
    rows = []
    for kind, st in by_route.items():
        rows.append(
            f"<tr><td>{'单跳（一次检索）' if kind == 'single' else '多跳（迭代检索）'}</td>"
            f"<td class='num'>{st['tasks']}</td><td class='num'>{st['quality']:.3f}</td>"
            f"<td class='num'>{st['rounds']}</td><td class='num'>{st['latency_p50']}s</td></tr>"
        )
    return ("<h2>按题型分流</h2><table><tr><th>分流</th><th class='num'>题数</th>"
            "<th class='num'>质量分</th><th class='num'>平均轮数</th><th class='num'>P50</th></tr>"
            + "".join(rows) + "</table>")


def _card(row: dict) -> str:
    ok = row["verdict"] in ("correct", "refuse_ok")
    cls = "ok" if ok else "bad"
    tag = "<span class='tag ok'>通过</span>" if ok else "<span class='tag bad'>未过</span>"
    answer = row.get("answer") or "(空)"
    chips = "".join(
        f"<span class='chip {s['verdict'] if s['verdict'] != 'n/a' else 'na'}' "
        f"title='{_esc(s.get('note', ''))}'>{_esc(s['name'])}</span>"
        for s in row.get("stages", [])
    )
    meta = (f"<span class='muted mono'>答案 {_esc(row['verdict'])} · 路由 {_esc(row.get('route', ''))} · "
            f"{row.get('rounds', '?')} 轮 · 上下文 {row.get('context_chunks', '?')} 块/"
            f"{row.get('context_docs', '?')} 篇 · {row.get('tokens', '?')} token · "
            f"{row.get('latency_ms', 0) / 1000:.1f}s · 停止 {_esc(row.get('stop_reason', ''))}</span>")
    subs = row.get("subqueries") or []
    sub_line = ("<div class='muted mono' style='margin-top:6px'>拆出查询："
                + " ｜ ".join(_esc(s) for s in subs) + "</div>") if len(subs) > 1 else ""
    note_parts = []
    if row.get("error"):
        note_parts.append(f"错误：{_esc(row['error'])}")
    if row.get("judge_note"):
        note_parts.append(f"判分说明：{_esc(row['judge_note'])}")
    diag = f"<div class='diag'>{' · '.join(note_parts)}</div>" if note_parts else ""
    return f"""
<article class="card {cls}">
  <h3>{_esc(row.get('qid'))}{tag}</h3>
  {meta}
  <div class="compare">
    <div class="col input"><h4>问题</h4><pre>{_esc(row.get('question', ''))}</pre></div>
    <div class="col model"><h4>模型答案</h4><pre>{_esc(answer)}</pre></div>
    <div class="col ref"><h4>参考答案</h4><pre>{_esc(row.get('reference') or '(拒答题，无参考答案)')}</pre></div>
  </div>
  {sub_line}
  {diag}
  <div class="chips">{chips}</div>
</article>"""


def render(report: dict, model: str = "", title: str = "检索评测报告") -> str:
    s = report["scores"]
    o = report["ops"]
    rows = report["rows"]
    quality = s.get("quality")
    q_cls = "ok" if (quality or 0) >= 0.75 else ("warn" if (quality or 0) >= 0.6 else "fail")

    total = len(rows)
    passed = sum(1 for r in rows if r["verdict"] in ("correct", "refuse_ok"))
    interval = (report.get("intervals") or {}).get("quality")
    i_note = (f"区间 [{interval['min']:.3f}, {interval['max']:.3f}] · {report.get('repeat', 1)} 轮"
              if interval else f"通过 {passed}/{total} · 单轮")

    stops = o.get("stop_breakdown") or {}
    stop_note = " ｜ ".join(f"{k}×{v}" for k, v in stops.items()) or "—"
    recall_val = s.get("recall@k") if s.get("recall@k") is not None else s.get("recall")

    board = "".join([
        _kpi("质量分", f"{quality:.3f}" if quality is not None else "—", i_note, q_cls),
        _kpi("答对率", f"{s['correct']:.3f}" if s.get("correct") is not None else "—",
             f"部分对 {s['partial']:.3f} · 错 {s['wrong']:.3f}" if s.get("partial") is not None else ""),
        _kpi("检索召回", f"{recall_val:.3f}" if recall_val is not None else "—",
             "金标要点是否进了上下文"),
        _kpi("端到端延迟", f"{o['latency_p50_s']}s", f"P95 {o['latency_p95_s']}s"),
        _kpi("每问 token", f"{o['tokens_p50']:,.0f}", f"平均 {o['tokens_mean']:,.0f}"),
        _kpi("平均检索轮数", f"{o['rounds_mean']}", f"停止决策：{stop_note}"),
    ])

    cards = "".join(_card(r) for r in sorted(
        rows, key=lambda r: (r["verdict"] in ("correct", "refuse_ok"), r["qid"])))

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>{_esc(title)}</title>
<style>{CSS}</style></head><body>
<h1>{_esc(title)}</h1>
<div class="muted mono">配置 {_esc(report.get('config', ''))} · 模型 {_esc(model or '默认')} ·
{total} 条题 · {_esc(report.get('finished_at', ''))}</div>
<div class="board">{board}</div>
{_tier_board(report.get("tier_scores") or {})}
{_route_board(report.get("by_route") or {})}
{_stage_funnel(report["stages"])}
<h2>逐题对照</h2>
{cards}
<footer>
判分：正向题用模型判分（correct / partial / wrong），拒答题看是否老实拒答，与 P1 同一套判据。<br>
检索过程：拆查询 → 首轮召回 → 覆盖自检 → 补检 → 合并去重 → 引用逐字 → 作答 → 停止，八环独立判定。<br>
<span class="mono">召回覆盖是评测侧用参考答案算的（系统看不到参考答案），只用于归因「没检索到」还是「检索到了没答对」。</span>
</footer>
</body></html>"""


def write(report: dict, path: str, model: str = "", title: str = "检索评测报告") -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(render(report, model=model, title=title))
    return path
