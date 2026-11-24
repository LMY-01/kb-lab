"""Web 界面：提问 → 答案 + 路由/迭代轨迹 + 可点开的原始出处。单文件，无前端构建步骤。

    python -m kb_lab.web            # http://127.0.0.1:5000
    python -m kb_lab.web --port 8080
"""
from __future__ import annotations

import argparse
import os
import time

from flask import Flask, jsonify, render_template_string, request

from . import agentic
from . import route as routing
from .store import KBStore

DB_PATH = os.environ.get("KB_DB", "data/chroma")
VALID_MODES = ("hybrid", "vector", "bm25")
VALID_STRATEGIES = ("routed", "once", "agentic")
VALID_PLANNERS = ("rule", "llm")

PAGE = """<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>个人知识库</title>
<style>
  :root{
    --bg:#0d1117; --card:#161b22; --line:#30363d; --fg:#e6edf3; --dim:#8b949e;
    --accent:#3fb950; --accent2:#58a6ff; --warn:#d29922;
    --mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace;
  }
  @media (prefers-color-scheme:light){
    :root{--bg:#fff;--card:#f6f8fa;--line:#d0d7de;--fg:#1f2328;--dim:#656d76;
          --accent:#1a7f37;--accent2:#0969da;--warn:#9a6700;}
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--fg);
       font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",
       "Hiragino Sans GB","Microsoft YaHei",sans-serif;}
  .wrap{max-width:900px;margin:0 auto;padding:40px 20px 80px}
  .head{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:24px}
  h1{font-size:20px;margin:0 0 4px;letter-spacing:.3px}
  .sub{color:var(--dim);font-size:13px}
  .sub b{color:var(--accent);font-weight:600}
  .ghost{background:var(--card);color:var(--dim);border:1px solid var(--line);border-radius:8px;
         padding:7px 12px;font-size:12.5px;cursor:pointer;white-space:nowrap}
  .ghost:hover{border-color:var(--accent2);color:var(--fg)}
  .docs-box{background:var(--card);border:1px solid var(--line);border-radius:10px;
            padding:12px 16px;margin-bottom:20px;font-size:13px;display:none}
  .docs-box.open{display:block}
  .docs-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:6px 14px;margin-top:8px;max-height:220px;overflow:auto}
  .doc-item{display:flex;justify-content:space-between;gap:8px;font-family:var(--mono);font-size:12px;color:var(--dim);border-bottom:1px dashed var(--line);padding:3px 0}
  .doc-item span:first-child{color:var(--fg);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  form{display:flex;gap:8px;margin-bottom:14px}
  input[type=text]{flex:1;background:var(--card);border:1px solid var(--line);
       color:var(--fg);border-radius:8px;padding:12px 14px;font-size:15px;outline:none}
  input[type=text]:focus{border-color:var(--accent2)}
  button#go{background:var(--accent);color:#fff;border:0;border-radius:8px;
         padding:0 22px;font-size:15px;font-weight:600;cursor:pointer}
  button#go:disabled{opacity:.5;cursor:default}
  .opts{display:flex;flex-wrap:wrap;gap:12px 18px;align-items:center;font-size:13px;color:var(--dim);margin-bottom:24px}
  .grp{display:flex;align-items:center;gap:7px}
  .seg{display:flex;border:1px solid var(--line);border-radius:7px;overflow:hidden}
  .seg label{padding:5px 11px;cursor:pointer;border-right:1px solid var(--line)}
  .seg label:last-child{border-right:0}
  .seg input{display:none}
  .seg input:checked+span{color:var(--accent);font-weight:600}
  .seg label:has(input:checked){background:var(--card)}
  .chk{display:flex;align-items:center;gap:6px;cursor:pointer;user-select:none}
  .ans{background:var(--card);border:1px solid var(--line);border-radius:10px;
       padding:18px 20px;white-space:pre-wrap;word-break:break-word;margin-bottom:18px}
  .ans.null{color:var(--warn)}
  .meta{font:12px/1.5 var(--mono);color:var(--dim);margin-bottom:10px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
  .pill{font:11px/1 var(--mono);padding:3px 8px;border-radius:999px;border:1px solid var(--line);color:var(--dim)}
  .pill.single{color:var(--accent);border-color:var(--accent)}
  .pill.multi{color:var(--accent2);border-color:var(--accent2)}
  .trace{background:var(--card);border:1px solid var(--line);border-radius:9px;padding:10px 14px;margin-bottom:16px;font-size:12.5px}
  .trace summary{cursor:pointer;color:var(--dim);font-family:var(--mono);font-size:12px}
  .trace-row{border-top:1px solid var(--line);padding:7px 0;margin-top:6px;font-family:var(--mono);font-size:12px;color:var(--dim)}
  .src-head{font-size:13px;color:var(--dim);margin:22px 0 10px;text-transform:uppercase;
            letter-spacing:1px;font-weight:600}
  details.chunk{background:var(--card);border:1px solid var(--line);border-radius:9px;
          padding:12px 16px;margin-bottom:9px}
  details.chunk[open]{border-color:var(--accent2)}
  details.chunk summary{cursor:pointer;font-size:13px;color:var(--dim);display:flex;gap:10px;
          align-items:center;list-style:none}
  details.chunk summary::-webkit-details-marker{display:none}
  .badge{font:11px/1 var(--mono);background:var(--bg);border:1px solid var(--line);
         border-radius:5px;padding:3px 7px;color:var(--dim)}
  .badge.ok{color:var(--accent);border-color:var(--accent)}
  .src-name{color:var(--fg);font-weight:600}
  .body{font-size:14px;margin-top:12px;white-space:pre-wrap;color:var(--fg);
        border-top:1px solid var(--line);padding-top:12px}
  mark.hl{background:rgba(63,185,80,.22);color:inherit;padding:1px 2px;border-radius:3px}
  .q{border-left:3px solid var(--accent);padding-left:10px;margin-top:10px;
     color:var(--accent2);font-size:13px}
  .err{background:#3d1d1d;border:1px solid #8b2c2c;color:#ffb3b3;padding:14px;
       border-radius:9px;font-size:14px}
  @media (prefers-color-scheme:light){.err{background:#fff0f0;color:#a40e26;border-color:#ffcecb}}
</style></head><body><div class="wrap">
  <div class="head">
    <div>
      <h1>个人知识库</h1>
      <div class="sub">BGE 向量 + BM25 混排 · 按题型智能路由 · <b>{{ count }}</b> 个知识块</div>
    </div>
    <button id="toggleDocs" class="ghost" type="button">已索引文档</button>
  </div>
  <div id="docsBox" class="docs-box"></div>

  <form id="f">
    <input id="q" type="text" placeholder="问点什么，比如：LoRA 和 Adapter-tuning 有什么差异？" autocomplete="off" autofocus>
    <button id="go">提问</button>
  </form>
  <div class="opts">
    <div class="grp"><span>策略</span>
      <div class="seg">
        <label><input type="radio" name="strategy" value="routed" checked><span>智能路由</span></label>
        <label><input type="radio" name="strategy" value="once"><span>单次</span></label>
        <label><input type="radio" name="strategy" value="agentic"><span>迭代</span></label>
      </div>
    </div>
    <div class="grp"><span>检索</span>
      <div class="seg">
        <label><input type="radio" name="mode" value="hybrid" checked><span>混合</span></label>
        <label><input type="radio" name="mode" value="vector"><span>向量</span></label>
        <label><input type="radio" name="mode" value="bm25"><span>关键词</span></label>
      </div>
    </div>
    <div class="grp"><span>召回</span>
      <div class="seg">
        <label><input type="radio" name="k" value="3"><span>3</span></label>
        <label><input type="radio" name="k" value="5" checked><span>5</span></label>
        <label><input type="radio" name="k" value="8"><span>8</span></label>
      </div>
    </div>
    <label class="chk"><input id="retOnly" type="checkbox"><span>仅检索（不调大模型）</span></label>
  </div>
  <div id="out"></div>
</div>
<script>
const f=document.getElementById('f'), q=document.getElementById('q'),
      go=document.getElementById('go'), out=document.getElementById('out'),
      retOnly=document.getElementById('retOnly'),
      toggleDocs=document.getElementById('toggleDocs'), docsBox=document.getElementById('docsBox');
function esc(s){return String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function highlightText(text, quotes){
  if(!quotes || !quotes.length) return esc(text);
  let best='';
  quotes.forEach(qt=>{ if(qt && text.includes(qt) && qt.length>best.length) best=qt; });
  if(!best) return esc(text);
  const idx=text.indexOf(best);
  return esc(text.slice(0,idx)) + '<mark class="hl">' + esc(best) + '</mark>' + esc(text.slice(idx+best.length));
}
let docsLoaded=false;
toggleDocs.addEventListener('click',async ()=>{
  const opening=!docsBox.classList.contains('open');
  docsBox.classList.toggle('open');
  if(!opening || docsLoaded) return;
  docsBox.textContent='加载文档列表…';
  try{
    const r=await fetch('/api/docs');
    const d=await r.json();
    docsLoaded=true;
    if(!d.docs.length){docsBox.textContent='当前知识库为空。';return;}
    docsBox.innerHTML=`<div>共 <b>${d.docs.length}</b> 篇文档 / <b>${d.total_chunks}</b> 块</div>`+
      '<div class="docs-grid">'+d.docs.map(x=>`<div class="doc-item" title="${esc(x.doc_id)}"><span>${esc(x.source)}</span><span>${x.chunks}块</span></div>`).join('')+'</div>';
  }catch(e){docsBox.textContent='读取失败：'+e.message;}
});
f.addEventListener('submit',async e=>{
  e.preventDefault();
  const text=q.value.trim(); if(!text) return;
  const strategy=document.querySelector('input[name=strategy]:checked').value;
  const mode=document.querySelector('input[name=mode]:checked').value;
  const k=document.querySelector('input[name=k]:checked').value;
  const retrieval_only=retOnly.checked;
  go.disabled=true; go.textContent='检索中';
  out.innerHTML='<div class="meta">正在检索…</div>';
  try{
    const r=await fetch('/api/query',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question:text,strategy,mode,k:+k,retrieval_only})});
    const d=await r.json();
    if(d.error){out.innerHTML=`<div class="err">${esc(d.error)}</div>`; return;}
    const routeTag=d.route?`<span class="pill ${d.route==='multi'?'multi':'single'}">${d.route==='multi'?'多跳':'单跳'}</span>`:'';
    const tokNote=d.tokens?` · ${d.tokens} tok`:'';
    const stopNote=d.stop_reason?` · 停止 ${esc(d.stop_reason)}`:'';
    let h=`<div class="meta">${routeTag}<span>${esc(d.strategy)} / ${esc(d.mode)} · k=${d.k} · ${d.rounds?d.rounds.length:1} 轮 · 检索 ${d.retrieval_ms}ms · 生成 ${d.latency_ms}ms${tokNote}${stopNote}</span></div>`;
    if(!retrieval_only){
      h+= d.answer ? `<div class="ans">${esc(d.answer)}</div>`
                   : `<div class="ans null">资料里没有找到答案。${esc(d.reason||'')}</div>`;
    }
    if((d.subqueries && d.subqueries.length>1) || (d.rounds && d.rounds.length>1)){
      const subs=(d.subqueries||[]).map(s=>esc(s)).join(' ｜ ');
      const rows=(d.rounds||[]).map(rd=>`<div class="trace-row">[第${rd.index}轮] 查询「${esc(rd.query)}」→ 命中 ${rd.hits} / 新增 ${rd.new_chunks} · 自检 ${esc(rd.check)}${rd.missing?'（缺：'+esc(rd.missing)+'）':''}</div>`).join('');
      h+=`<details class="trace"><summary>检索轨迹（${d.rounds.length} 轮${d.subqueries&&d.subqueries.length>1?' · 拆出 '+d.subqueries.length+' 条查询':''}）</summary>${subs?'<div class="trace-row">子查询：'+subs+'</div>':''}${rows}</details>`;
    }
    const quotesByChunk={};
    (d.evidence||[]).forEach(ev=>{
      if(ev.quote_hit){
        (quotesByChunk[ev.chunk_id]=quotesByChunk[ev.chunk_id]||[]).push(ev.quote);
      }
    });
    h+=`<div class="src-head">出处 · ${d.retrieved.length} 块</div>`;
    d.retrieved.forEach(c=>{
      h+=`<details class="chunk"><summary><span class="src-name">${esc(c.source)}${c.page?' p.'+c.page:''}</span>
          <span class="badge">#${c.idx}</span><span class="badge">${c.score.toFixed(3)}</span>
          ${c.cited?'<span class="badge ok">已引用</span>':''}</summary>
          <div class="body">${highlightText(c.text, quotesByChunk[c.id])}</div></details>`;
    });
    if(d.evidence && d.evidence.length){
      h+=`<div class="src-head">引用校验</div>`;
      d.evidence.forEach(e=>{
        h+=`<div class="q">${e.quote_hit?'✓ 原文命中':'✗ 原文找不到'} · ${esc(e.chunk_id)}
            <div style="color:var(--dim);margin-top:4px">${esc(e.quote)}</div></div>`;
      });
    }
    out.innerHTML=h;
  }catch(err){ out.innerHTML=`<div class="err">请求失败：${esc(err.message)}</div>`; }
  finally{ go.disabled=false; go.textContent='提问'; }
});
</script></body></html>"""


def _parse_int(value, name: str, lo: int, hi: int, default: int) -> tuple[int, str | None]:
    if value is None:
        return default, None
    if isinstance(value, bool):
        return default, f"参数 {name} 必须是整数"
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default, f"参数 {name} 必须是整数"
    if parsed < lo or parsed > hi:
        return default, f"参数 {name} 必须在 {lo}..{hi} 之间"
    return parsed, None


def create_app(
    db_path: str = DB_PATH,
    store: KBStore | None = None,
    warmup: bool = True,
) -> Flask:
    kb_store = store or KBStore(db_path)
    # 预热：首次 encode 会加载模型（几秒），不加这行第一个用户要干等
    if warmup and kb_store.count():
        from .store import embed_texts

        embed_texts(["预热"])

    app = Flask(__name__)
    app.extensions["kb_store"] = kb_store

    def _list_docs() -> list[dict]:
        fn = getattr(kb_store, "list_documents", None)
        return fn() if callable(fn) else []

    @app.get("/")
    def index():
        return render_template_string(PAGE, count=kb_store.count())

    @app.get("/api/stats")
    def stats():
        return jsonify(
            {
                "chunks": kb_store.count(),
                "docs": len(_list_docs()),
                "model": getattr(kb_store, "model_name", "unknown"),
            }
        )

    @app.get("/api/docs")
    def docs():
        return jsonify({"docs": _list_docs(), "total_chunks": kb_store.count()})

    @app.post("/api/search")
    def search():
        payload = request.get_json(silent=True) or {}
        question = str(payload.get("question") or "").strip()
        if not question:
            return jsonify({"error": "问题不能为空"}), 400
        mode = payload.get("mode", "hybrid")
        if mode not in VALID_MODES:
            return jsonify({"error": f"未知检索模式 {mode}"}), 400
        k, k_err = _parse_int(payload.get("k"), "k", 1, 20, 5)
        if k_err:
            return jsonify({"error": k_err}), 400

        t0 = time.time()
        hits = kb_store.search(question, k=k, mode=mode)
        retrieval_ms = int((time.time() - t0) * 1000)
        return jsonify(
            {
                "question": question,
                "mode": mode,
                "k": k,
                "retrieval_ms": retrieval_ms,
                "retrieved": [
                    {
                        "id": c.id,
                        "idx": c.idx,
                        "source": c.source,
                        "page": c.page,
                        "score": round(score, 4),
                        "text": c.text,
                    }
                    for c, score in hits
                ],
            }
        )

    @app.post("/api/query")
    def query():
        payload = request.get_json(silent=True) or {}
        question = str(payload.get("question") or "").strip()
        if not question:
            return jsonify({"error": "问题不能为空"}), 400
        mode = payload.get("mode", "hybrid")
        if mode not in VALID_MODES:
            return jsonify({"error": f"未知检索模式 {mode}"}), 400
        strategy = payload.get("strategy", "routed")
        if strategy not in VALID_STRATEGIES:
            return jsonify({"error": f"未知检索策略 {strategy}"}), 400
        planner = payload.get("planner", "rule")
        if planner not in VALID_PLANNERS:
            return jsonify({"error": f"未知规划器 {planner}"}), 400
        k, k_err = _parse_int(payload.get("k"), "k", 1, 20, 5)
        if k_err:
            return jsonify({"error": k_err}), 400
        max_rounds, r_err = _parse_int(payload.get("max_rounds"), "max_rounds", 1, 5, 3)
        if r_err:
            return jsonify({"error": r_err}), 400
        retrieval_only = bool(payload.get("retrieval_only", False))

        effective_planner = "rule" if retrieval_only and planner == "llm" else planner
        searcher = agentic.AgenticSearch(
            kb_store,
            k=k,
            mode=mode,
            planner=effective_planner,
            max_rounds=max_rounds,
            check=not retrieval_only,
        )
        if strategy == "once":
            out = searcher.search_once(question, generate_answer=not retrieval_only)
            out.route = "single"
        elif strategy == "routed":
            out = routing.RoutedSearch(searcher, planner=effective_planner).run(
                question, generate_answer=not retrieval_only
            )
        else:
            out = searcher.run(question, generate_answer=not retrieval_only)
            out.route = "multi" if out.plan.is_multi else "single"

        res = out.result
        checks = out.citations
        cited_ids = {c["chunk_id"] for c in checks if c["quote_hit"]}
        retrieval_ms = sum(r.latency_ms for r in out.rounds) or out.latency_ms

        return jsonify(
            {
                "question": question,
                "mode": mode,
                "k": k,
                "strategy": strategy,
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
                        "followups": r.followups,
                        "latency_ms": r.latency_ms,
                        "tokens": r.tokens,
                    }
                    for r in out.rounds
                ],
                "stop_reason": out.stop_reason,
                "tokens": out.total_tokens,
                "retrieval_ms": retrieval_ms,
                "latency_ms": res.latency_ms if res else 0,
                "answer": res.answer if res else None,
                "reason": (res.error or res.reason) if res else "",
                "error": None if (res is None or res.ok) else (res.error or "生成失败"),
                "retrieved": [
                    {
                        "id": c.id,
                        "idx": c.idx,
                        "source": c.source,
                        "page": c.page,
                        "score": round(out.scores.get(c.id, 0.0), 4),
                        "text": c.text,
                        "cited": c.id in cited_ids,
                    }
                    for c in out.chunks
                ],
                "evidence": checks,
            }
        )

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="个人知识库 Web 界面")
    ap.add_argument("--db", default=DB_PATH)
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-warmup", action="store_true", help="跳过启动时的模型预热")
    args = ap.parse_args()
    create_app(args.db, warmup=not args.no_warmup).run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
