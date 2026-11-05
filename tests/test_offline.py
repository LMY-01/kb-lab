"""离线单测：不联网、不加载模型、不调大模型。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_lab import evaluate, generate, ingest
from kb_lab.store import BM25, rrf, tokenize


class TestChunking(unittest.TestCase):
    def test_chunks_respect_size(self):
        text = "".join(f"第{i}句话讲了一个道理。" for i in range(200))
        chunks = ingest.chunk_text(text, size=120, overlap=30)
        self.assertGreater(len(chunks), 5)
        # 允许单句超长时硬切，但绝大多数块不该超过 size 太多
        self.assertTrue(all(len(c) <= 120 * 2 for c in chunks))
        self.assertTrue(all(c.endswith("。") or len(c) >= 100 for c in chunks))

    def test_overlap_carries_context(self):
        text = "句子一。句子二。句子三。句子四。句子五。句子六。"
        chunks = ingest.chunk_text(text, size=12, overlap=5)
        self.assertGreater(len(chunks), 1)
        # 相邻块之间应有公共片段（overlap 生效）
        self.assertTrue(any(chunks[i][-5:] in chunks[i + 1] for i in range(len(chunks) - 1)))

    def test_long_sentence_hard_split(self):
        text = "无标点" * 500
        chunks = ingest.chunk_text(text, size=100, overlap=10)
        self.assertTrue(all(len(c) <= 100 for c in chunks))
        self.assertEqual("".join(chunks)[:100], chunks[0])

    def test_invalid_params(self):
        with self.assertRaises(ValueError):
            ingest.chunk_text("x", size=10, overlap=10)
        with self.assertRaises(ValueError):
            ingest.chunk_text("x", size=0, overlap=0)

    def test_strip_markdown(self):
        md = "# 标题\n\n正文[链接](http://a.com)内容\n\n- 列表项\n> 引用\n"
        out = ingest.strip_markdown(md)
        self.assertNotIn("#", out)
        self.assertIn("正文链接内容", out)
        self.assertIn("列表项", out)

    def test_chunk_document_keeps_page(self):
        doc = ingest.Document(
            doc_id="d1",
            source="a.pdf",
            pages=[(1, "第一页讲了向量检索的基本原理。"), (2, "第二页讲了关键词检索的优缺点。")],
        )
        chunks = ingest.chunk_document(doc, size=400, overlap=0)
        self.assertEqual([c.page for c in chunks], [1, 2])
        self.assertEqual(chunks[0].id, "d1-0000")


class TestBM25(unittest.TestCase):
    def test_ranks_matching_doc_first(self):
        docs = [tokenize("向量检索 和 关键 词 检索"), tokenize("完全 无关 的 内容 天气")]
        bm = BM25(docs)
        scores = bm.scores(tokenize("向量检索"))
        self.assertGreater(scores[0], scores[1])

    def test_unseen_term_scores_zero(self):
        bm = BM25([tokenize("苹果 香蕉")])
        self.assertEqual(bm.scores(tokenize("拖拉机")), [0.0])

    def test_rrf_prefers_docs_in_both_lists(self):
        fused = rrf([["a", "b", "c"], ["c", "b", "d"]])
        self.assertGreater(fused["b"], fused["a"])
        self.assertGreater(fused["c"], fused["d"])


class TestGeneration(unittest.TestCase):
    def test_parse_plain_json(self):
        r = generate.parse_json_reply('{"answer":"42","evidence":[],"reason":""}')
        self.assertTrue(r.ok)
        self.assertEqual(r.answer, "42")

    def test_parse_fenced_json(self):
        r = generate.parse_json_reply('```json\n{"answer":"好","evidence":[{"chunk_id":"x","quote":"y"}]}\n```')
        self.assertTrue(r.ok)
        self.assertEqual(len(r.evidence), 1)

    def test_parse_with_preamble(self):
        r = generate.parse_json_reply('好的，结果如下：\n{"answer":null,"reason":"没找到"}')
        self.assertTrue(r.ok)
        self.assertIsNone(r.answer)

    def test_parse_failure(self):
        r = generate.parse_json_reply("我拒绝回答")
        self.assertFalse(r.ok)
        self.assertIn("JSON", r.error)

    def test_check_citations_catches_fake_quote(self):
        chunks = [ingest.Chunk(id="c1", doc_id="d", source="s", text="原文说的是甲。", idx=0)]
        res = generate.GenerationResult(
            answer="甲",
            evidence=[{"chunk_id": "c1", "quote": "原文说的是甲。"},
                      {"chunk_id": "c1", "quote": "拼接的...假句子"},
                      {"chunk_id": "nope", "quote": "不存在"}],
        )
        checks = generate.check_citations(res, chunks)
        self.assertTrue(checks[0]["quote_hit"])
        self.assertFalse(checks[1]["quote_hit"])
        self.assertFalse(checks[2]["chunk_found"])

    def test_build_context_marks_source(self):
        chunks = [ingest.Chunk(id="c1", doc_id="d", source="教材.pdf", text="内容", idx=0, page=3)]
        ctx = generate.build_context(chunks)
        self.assertIn("[c1]", ctx)
        self.assertIn("教材.pdf p.3", ctx)


class TestEvaluation(unittest.TestCase):
    def test_judge_correct_partial_wrong(self):
        ref = "向量检索用密集向量表示语义，BM25 靠词频匹配关键词"
        ok = generate.GenerationResult(answer="向量检索用密集向量表示语义，BM25 靠词频匹配关键词")
        half = generate.GenerationResult(answer="向量检索用密集向量表示语义")
        bad = generate.GenerationResult(answer="完全无关的回答")
        self.assertEqual(evaluate.judge(ok, ref, False), "correct")
        self.assertEqual(evaluate.judge(half, ref, False), "partial")
        self.assertEqual(evaluate.judge(bad, ref, False), "wrong")

    def test_short_answer_not_punished(self):
        """问「谁提出的」，答「Wei 等人」是全对的，不能因为参考答案长就判错。"""
        ref = "Wei 等人 2022 年引入的链式思考 CoT 提示，通过中间推理步骤实现复杂的推理能力"
        short = generate.GenerationResult(answer="Wei 等人 2022 年")
        self.assertIn(evaluate.judge(short, ref, False), ("correct", "partial"))
        self.assertGreater(evaluate.overlap_f1(ref, "Wei 等人 2022 年"), 0.3)

    def test_attribute_blames_retrieval_when_missed(self):
        row = evaluate.ItemResult(question="q", reference="r", negative=False, hit=False, verdict="wrong")
        self.assertEqual(evaluate.attribute(row, generate.GenerationResult()), "retrieval_miss")
        row.hit = True
        self.assertEqual(evaluate.attribute(row, generate.GenerationResult()), "generation")

    def test_judge_negative(self):
        silent = generate.GenerationResult(answer=None)
        talkative = generate.GenerationResult(answer="我猜是 42")
        self.assertEqual(evaluate.judge(silent, None, True), "refuse_ok")
        self.assertEqual(evaluate.judge(talkative, None, True), "refuse_bad")

    def test_recall_and_mrr(self):
        store = _FakeStore([
            ingest.Chunk(id="c1", doc_id="d", source="s", text="无关内容", idx=0),
            ingest.Chunk(id="c2", doc_id="d", source="s", text="思维树 每个 步骤 保留 5 个 候选项", idx=1),
        ])
        rep = evaluate.evaluate(
            store,
            [{"question": "保留几个候选项", "reference": "每个步骤保留 5 个候选项"}],
            k=2, mode="hybrid", use_llm=False,
        )
        self.assertEqual(rep["scores"]["recall@k"], 1.0)
        self.assertAlmostEqual(rep["scores"]["mrr"], 0.5)
        self.assertEqual(rep["rows"][0]["first_hit_rank"], 2)

    def test_miss_reported_as_zero(self):
        store = _FakeStore([ingest.Chunk(id="c1", doc_id="d", source="s", text="无关内容", idx=0)])
        rep = evaluate.evaluate(
            store,
            [{"question": "q", "reference": "思维树保留 5 个候选项"}],
            k=1, mode="hybrid", use_llm=False,
        )
        self.assertEqual(rep["scores"]["recall@k"], 0.0)
        self.assertEqual(rep["scores"]["mrr"], 0.0)

    def test_compare_table_renders(self):
        rep = {"scores": {"recall@k": 0.9, "mrr": 0.8, "cite": None},
               "config": {"mode": "hybrid", "k": 5}}
        table = evaluate.compare({"hybrid@k5": rep})
        self.assertIn("| 配置 |", table)
        self.assertIn("0.900", table)
        self.assertIn("—", table)   # None 渲染成破折号


class _FakeStore:
    """替代 KBStore，只实现 search，避免加载模型和 Chroma。"""

    def __init__(self, chunks):
        self._chunks = chunks

    def search(self, query, k=5, mode="hybrid"):
        return [(c, round(1.0 / (i + 1), 4)) for i, c in enumerate(self._chunks[:k])]


class TestCliParser(unittest.TestCase):
    def test_subcommands_parse(self):
        from kb_lab.cli import build_parser

        p = build_parser()
        self.assertEqual(p.parse_args(["build", "data/docs", "--reset"]).reset, True)
        self.assertEqual(p.parse_args(["ask", "问题", "-k", "8"]).k, 8)
        self.assertEqual(p.parse_args(["eval", "--mode", "bm25"]).mode, "bm25")
        with self.assertRaises(SystemExit):
            p.parse_args(["eval", "--mode", "unknown"])


if __name__ == "__main__":
    unittest.main()