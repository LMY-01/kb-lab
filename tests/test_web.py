"""Web API 与新 CLI 命令的离线单测（Flask test_client + FakeStore）。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_lab import cli, generate
from kb_lab.ingest import Chunk
from kb_lab.web import create_app


class FakeWebStore:
    model_name = "fake-bge"

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = {c.id: c for c in chunks}

    def count(self) -> int:
        return len(self._chunks)

    def list_documents(self) -> list[dict]:
        grouped: dict[str, dict] = {}
        for c in self._chunks.values():
            entry = grouped.setdefault(
                c.doc_id, {"doc_id": c.doc_id, "source": c.source, "chunks": 0, "pages": None}
            )
            entry["chunks"] += 1
        return sorted(grouped.values(), key=lambda d: d["source"])

    def delete_document(self, target: str) -> int:
        ids = [cid for cid, c in self._chunks.items() if c.doc_id == target or c.source == target]
        for cid in ids:
            del self._chunks[cid]
        return len(ids)

    def search(self, query: str, k: int = 5, mode: str = "hybrid"):
        del mode
        items = list(self._chunks.values())
        hits = [c for c in items if any(tok in c.text for tok in query.split())] or items
        return [(c, 1.0 / (i + 1)) for i, c in enumerate(hits[:k])]


class TestWebApp(unittest.TestCase):
    def setUp(self):
        self.store = FakeWebStore([
            Chunk(id="d1-0", doc_id="d1", source="lora.md", text="LoRA 通过低秩分解减少微调参数量。", idx=0),
            Chunk(id="d2-0", doc_id="d2", source="adapter.md", text="Adapter-tuning 在层间插入小型前馈网络。", idx=0),
        ])
        self.app = create_app(store=self.store, warmup=False)
        self.client = self.app.test_client()

    def test_index_stats_and_docs(self):
        r_idx = self.client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        self.assertIn("2", r_idx.get_data(as_text=True))

        r_stats = self.client.get("/api/stats")
        self.assertEqual(r_stats.status_code, 200)
        self.assertEqual(r_stats.get_json(), {"chunks": 2, "docs": 2, "model": "fake-bge"})

        r_docs = self.client.get("/api/docs")
        self.assertEqual(r_docs.status_code, 200)
        data = r_docs.get_json()
        self.assertEqual(data["total_chunks"], 2)
        self.assertEqual([d["source"] for d in data["docs"]], ["adapter.md", "lora.md"])

    def test_search_endpoint_and_validation(self):
        ok = self.client.post("/api/search", json={"question": "LoRA", "mode": "bm25", "k": 1})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(len(ok.get_json()["retrieved"]), 1)

        bad_k = self.client.post("/api/search", json={"question": "LoRA", "k": "abc"})
        self.assertEqual(bad_k.status_code, 400)

        out_of_range = self.client.post("/api/search", json={"question": "LoRA", "k": 99})
        self.assertEqual(out_of_range.status_code, 400)

    def test_query_validation_and_strategies(self):
        empty = self.client.post("/api/query", json={"question": "   "})
        self.assertEqual(empty.status_code, 400)

        bad_strategy = self.client.post("/api/query", json={"question": "LoRA", "strategy": "bogus"})
        self.assertEqual(bad_strategy.status_code, 400)

        ret_only = self.client.post(
            "/api/query",
            json={"question": "LoRA 与 Adapter-tuning 的区别", "strategy": "routed", "retrieval_only": True},
        )
        self.assertEqual(ret_only.status_code, 200)
        body = ret_only.get_json()
        self.assertEqual(body["route"], "multi")
        self.assertIsNone(body["answer"])
        self.assertGreater(len(body["subqueries"]), 1)

        fake_res = generate.GenerationResult(
            answer="LoRA 用低秩分解，Adapter 在层间插模块。",
            evidence=[{"chunk_id": "d1-0", "quote": "LoRA 通过低秩分解减少微调参数量。"}],
            latency_ms=15,
            tokens=40,
        )
        with mock.patch("kb_lab.generate.answer", return_value=fake_res):
            ans = self.client.post("/api/query", json={"question": "LoRA 原理", "strategy": "once"})
        self.assertEqual(ans.status_code, 200)
        ans_body = ans.get_json()
        self.assertEqual(ans_body["route"], "single")
        self.assertEqual(ans_body["evidence"][0]["quote_hit"], True)
        self.assertTrue(any(c["id"] == "d1-0" and c["cited"] for c in ans_body["retrieved"]))


class TestCliCommandsOffline(unittest.TestCase):
    def test_docs_delete_ask_and_report(self):
        store = FakeWebStore([
            Chunk(id="d1-0", doc_id="d1", source="a.md", text="LoRA 低秩分解原理", idx=0),
        ])
        with mock.patch("kb_lab.cli._store", return_value=store):
            self.assertEqual(cli.main(["docs"]), 0)
            self.assertEqual(cli.main(["ask", "LoRA", "--retrieval-only", "--json"]), 0)
            self.assertEqual(cli.main(["delete", "a.md"]), 0)
            self.assertEqual(store.count(), 0)
            self.assertEqual(cli.main(["delete", "missing.md"]), 1)

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "rep.json"
            out = Path(tmp) / "rep.html"
            src.write_text(json.dumps({
                "config": "routed",
                "scores": {"quality": 0.85, "recall@k": 0.75, "correct": 0.8, "partial": 0.1, "wrong": 0.1},
                "ops": {"latency_p50_s": 2.0, "latency_p95_s": 4.0, "tokens_p50": 1200, "tokens_mean": 1300, "rounds_mean": 1.2},
                "stages": {"plan": {"label": "拆查询", "pass": 1, "warn": 0, "fail": 0, "n/a": 0}},
                "rows": [],
            }), encoding="utf-8")
            self.assertEqual(cli.main(["report", str(src), "--out", str(out)]), 0)
            html_out = out.read_text(encoding="utf-8")
            self.assertIn("0.750", html_out)


if __name__ == "__main__":
    unittest.main()
