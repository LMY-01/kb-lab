"""Web 界面：提问 → 答案 + 可点开的原始出处。单文件，无前端构建步骤。

    python -m kb_lab.web            # http://127.0.0.1:5000
    python -m kb_lab.web --port 8080
"""
from __future__ import annotations

import argparse
import os

from flask import Flask, jsonify, render_template_string, request

from . import generate
from .store import KBStore

DB_PATH = os.environ.get("KB_DB", "data/chroma")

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
  .wrap{max-width:860px;margin:0 auto;padding:40px 20px 80px}
  h1{font-size:20px;margin:0 0 4px;letter-spacing:.3px}
  .sub{color:var(--dim);font-size:13px;margin-bottom:28px}
  .sub b{color:var(--accent);font-weight:600}
  form{display:flex;gap:8px;margin-bottom:14px}
  input[type=text]{flex:1;background:var(--card);border:1px solid var(--line);
       color:var(--fg);border-radius:8px;padding:12px 14px;font-size:15px;outline:none}
  input[type=text]:focus{border-color:var(--accent2)}
  button{background:var(--accent);color:#fff;border:0;border-radius:8px;
         padding:0 22px;font-size:15px;font-weight:600;cursor:pointer}
  button:disabled{opacity:.5;cursor:default}
  .opts{display:flex;gap:16px;align-items:center;font-size:13px;color:var(--dim);margin-bottom:26px}
  .seg{display:flex;border:1px solid var(--line);border-radius:7px;overflow:hidden}
  .seg label{padding:5px 12px;cursor:pointer;border-right:1px solid var(--line)}
  .seg label:last-child{border-right:0}
  .seg input{display:none}
  .seg input:checked+span{color:var(--accent);font-weight:600}
  .seg label:has(input:checked){background:var(--card)}
  .ans{background:var(--card);border:1px solid var(--line);border-radius:10px;
       padding:18px 20px;white-space:pre-wrap;word-break:break-word;margin-bottom:18px}
  .ans.null{color:var(--warn)}
  .meta{font:12px/1 var(--mono);color:var(--dim);margin-bottom:10px}
  .src-head{font-size:13px;color:var(--dim);margin:22px 0 10px;text-transform:uppercase;
            letter-spacing:1px;font-weight:600}
  details{background:var(--card);border:1px solid var(--line);border-radius:9px;
          padding:12px 16px;margin-bottom:9px}
  details[open]{border-color:var(--accent2)}
  summary{cursor:pointer;font-size:13px;color:var(--dim);display:flex;gap:10px;
          align-items:center;list-style:none}
  summary::-webkit-details-marker{display:none}
  .badge{font:11px/1 var(--mono);background:var(--bg);border:1px solid var(--line);
         border-radius:5px;padding:3px 7px;color:var(--dim)}
  .badge.ok{color:var(--accent);border-color:var(--accent)}
  .src-name{color:var(--fg);font-weight:600}
  .body{font-size:14px;margin-top:12px;white-space:pre-wrap;color:var(--fg);
        border-top:1px solid var(--line);padding-top:12px}
  .q{border-left:3px solid var(--accent);padding-left:10px;margin-top:10px;
     color:var(--accent2);font-size:13px}
  .err{background:#3d1d1d;border:1px solid #8b2c2c;color:#ffb3b3;padding:14px;
       border-radius:9px;font-size:14px}
  @media (prefers-color-scheme:light){.err{background:#fff0f0;color:#a40e26;border-color:#ffcecb}}
</style></head><body><div class="wrap">
  <h1>个人知识库</h1>
  <div class="sub">本地向量检索 + BM25 混排 · <b>{{ count }}</b> 个知识块 · 回答附原文出处</div>

  <form id="f">
    <input id="q" type="text" placeholder="问点什么，比如：混合检索为什么比单一检索稳？" autocomplete="off" autofocus>
    <button id="go">提问</button>
  </form>
  <div class="opts">
    <span>检索</span>
    <div class="seg">
      <label><input type="radio" name="mode" value="hybrid" checked><span>混合</span></label>
      <label><input type="radio" name="mode" value="vector"><span>向量</span></label>
      <label><input type="radio" name="mode" value="bm25"><span>关键词</span></label>
    </div>
    <span>召回</span>
    <div class="seg">
      <label><input type="radio" name="k" value="3"><span>3</span></label>
      <label><input type="radio" name="k" value="5" checked><span>5</span></label>
      <label><input type="radio" name="k" value="8"><span>8</span></label>
    </div>
  </div>
  <div id="out"></div>
</div>
<script>
const f=document.getElementById('f'), q=document.getElementById('q'),
      go=document.getElementById('go'), out=document.getElementById('out');
function esc(s){return String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
f.addEventListener('submit',async e=>{
  e.preventDefault();
  const text=q.value.trim(); if(!text) return;
  const mode=document.querySelector('input[name=mode]:checked').value;
  const k=document.querySelector('input[name=k]:checked').value;
  go.disabled=true; go.textContent='检索中';
  out.innerHTML='<div class="meta">正在检索并生成…</div>';
  try{
    const r=await fetch('/api/query',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question:text,mode,k:+k})});
    const d=await r.json();
    if(d.error){out.innerHTML=`<div class="err">${esc(d.error)}</div>`; return;}
    let h=`<div class="meta">${d.mode} · k=${d.k} · 检索 ${d.retrieval_ms}ms · 生成 ${d.latency_ms}ms</div>`;
    h+= d.answer ? `<div class="ans">${esc(d.answer)}</div>`
                 : `<div class="ans null">资料里没有找到答案。${esc(d.reason||'')}</div>`;
    h+=`<div class="src-head">出处 · ${d.retrieved.length} 块</div>`;
    d.retrieved.forEach(c=>{
      h+=`<details><summary><span class="src-name">${esc(c.source)}${c.page?' p.'+c.page:''}</span>
          <span class="badge">#${c.idx}</span><span class="badge">${c.score.toFixed(3)}</span>
          ${c.cited?'<span class="badge ok">已引用</span>':''}</summary>
          <div class="body">${esc(c.text)}</div></details>`;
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


def create_app(db_path: str = DB_PATH) -> Flask:
    store = KBStore(db_path)
    # 预热：首次 encode 会加载模型（几秒），不加这行第一个用户要干等
    if store.count():
        from .store import embed_texts

        embed_texts(["预热"])
    app = Flask(__name__)

    @app.get("/")
    def index():
        return render_template_string(PAGE, count=store.count())

    @app.get("/api/stats")
    def stats():
        return jsonify({"chunks": store.count(), "model": store.model_name})

    @app.post("/api/query")
    def query():
        payload = request.get_json(silent=True) or {}
        question = (payload.get("question") or "").strip()
        if not question:
            return jsonify({"error": "问题不能为空"}), 400
        mode = payload.get("mode", "hybrid")
        if mode not in ("hybrid", "vector", "bm25"):
            return jsonify({"error": f"未知检索模式 {mode}"}), 400
        k = int(payload.get("k", 5))

        import time

        t0 = time.time()
        hits = store.search(question, k=k, mode=mode)
        retrieval_ms = int((time.time() - t0) * 1000)
        chunks = [c for c, _ in hits]

        res = generate.answer(question, chunks)
        checks = generate.check_citations(res, chunks)
        cited_ids = {c["chunk_id"] for c in checks if c["quote_hit"]}

        return jsonify(
            {
                "question": question,
                "mode": mode,
                "k": k,
                "retrieval_ms": retrieval_ms,
                "latency_ms": res.latency_ms,
                "answer": res.answer,
                "reason": res.error or res.reason,
                "error": None if res.ok else (res.error or "生成失败"),
                "retrieved": [
                    {
                        "id": c.id,
                        "idx": c.idx,
                        "source": c.source,
                        "page": c.page,
                        "score": round(score, 4),
                        "text": c.text,
                        "cited": c.id in cited_ids,
                    }
                    for c, score in hits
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
    args = ap.parse_args()
    create_app(args.db).run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()