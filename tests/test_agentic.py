"""Agentic 检索层的离线单测：不联网、不加载 embedding、不调大模型。

覆盖的是「会在没人看着的时候悄悄错掉」的那几处：
拆查询的边界、题型路由、自检停条件、合并时的预算分配、阶段判定、以及跨文档覆盖的度量。
这几处一旦错了，报告上的数字仍然长得很好看——所以必须有断言钉住。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_lab import agentic, eval_agentic, report_kb
from kb_lab import plan as planning
from kb_lab import route as routing
from kb_lab.agentic import AgenticSearch
from kb_lab.ingest import Chunk


class FakeStore:
    """假库：给每条 query 返回预置的块，用来测循环和合并，不碰真检索。"""

    def __init__(self, mapping: dict[str, list[Chunk]]) -> None:
        self.mapping = mapping
        self.calls: list[str] = []

    def search(self, query: str, k: int = 5, mode: str = "hybrid"):
        self.calls.append(query)
        hits = self.mapping.get(query, [])
        return [(c, 1.0 / (i + 1)) for i, c in enumerate(hits[:k])]


def chunk(cid: str, source: str, text: str, idx: int = 0) -> Chunk:
    return Chunk(id=cid, doc_id=source, source=source, text=text, idx=idx)


class TestRulePlan(unittest.TestCase):
    def test_splits_two_entities_with_topic(self):
        p = planning.rule_plan("vLLM 和 LightLLM 在调度上有什么不同")
        self.assertTrue(p.is_multi)
        self.assertIn("vLLM 调度", p.subqueries)
        self.assertIn("LightLLM 调度", p.subqueries)

    def test_keeps_hyphenated_entity_intact(self):
        # jieba 会把 Adapter-tuning 切成三段，靠原文偏移才不丢连字符
        p = planning.rule_plan("LoRA 与 Adapter-tuning 有什么差异")
        joined = " | ".join(p.subqueries)
        self.assertIn("Adapter-tuning", joined)
        self.assertNotIn("Adapter tuning", joined)

    def test_single_hop_question_not_split(self):
        # 「比」不是并列连接词：同一篇文档内部的对比，拆开反而打断语义
        p = planning.rule_plan("混合检索为什么比单一检索稳？")
        self.assertFalse(p.is_multi)
        self.assertEqual(p.subqueries, ["混合检索为什么比单一检索稳？"])

    def test_original_question_always_first(self):
        q = "PPO 和 DPO 的区别是什么"
        p = planning.rule_plan(q)
        self.assertEqual(p.subqueries[0], q)

    def test_planner_none_returns_single(self):
        p = planning.plan("A 和 B 的区别", planner="none")
        self.assertEqual(p.method, "none")
        self.assertEqual(len(p.subqueries), 1)


class TestRoute(unittest.TestCase):
    def test_compare_question_is_multi(self):
        self.assertEqual(routing.classify("PPO 和 DPO 的区别是什么"), "multi")

    def test_plain_question_is_single(self):
        self.assertEqual(routing.classify("RAG 主要解决大模型的哪两个问题？"), "single")

    def test_route_explains_decision(self):
        info = routing.route("vLLM 和 LightLLM 在调度上有什么不同")
        self.assertEqual(info["kind"], "multi")
        self.assertTrue(info["reason"])

    def test_route_and_routed_search_call_plan_once(self):
        with mock.patch("kb_lab.plan.plan", wraps=planning.plan) as spy:
            routing.route("PPO 和 DPO 的区别是什么", planner="rule")
            self.assertEqual(spy.call_count, 1)

            spy.reset_mock()
            store = FakeStore({
                "PPO 和 DPO 的区别是什么": [chunk("a", "ppo.md", "PPO")],
                "PPO 区别": [chunk("b", "ppo.md", "PPO2")],
                "DPO 区别": [chunk("c", "dpo.md", "DPO")],
            })
            searcher = AgenticSearch(store, max_rounds=2, check=False, planner="rule")
            out = routing.RoutedSearch(searcher, planner="rule").run("PPO 和 DPO 的区别是什么", generate_answer=False)
            self.assertEqual(spy.call_count, 1)
            self.assertEqual(out.route, "multi")


class TestAgenticLoop(unittest.TestCase):
    def test_stops_at_max_rounds(self):
        a, b, c = (chunk(f"c{i}", f"d{i}.md", f"内容{i}") for i in range(3))
        # 用 rule 规划拆出多条 query，才能真正跑到第二轮
        store = FakeStore({"甲 和 乙 的区别": [a], "甲 区别": [b], "乙 区别": [c]})
        searcher = AgenticSearch(store, max_rounds=2, check=False, planner="rule")
        out = searcher.run("甲 和 乙 的区别", generate_answer=False)
        self.assertEqual(out.search_calls, 2)
        self.assertEqual(out.stop_reason, "max_rounds")

    def test_stops_early_when_self_check_says_enough(self):
        store = FakeStore({"甲 和 乙 的区别": [chunk("a", "d.md", "内容")], "甲 区别": [chunk("b", "d2.md", "b")]})
        searcher = AgenticSearch(store, max_rounds=3, check=True, planner="rule")
        with mock.patch("kb_lab.generate.chat_meta", return_value=('{"enough": true, "missing": "", "queries": []}', {"total_tokens": 33})):
            out = searcher.run("甲 和 乙 的区别", generate_answer=False)
        self.assertEqual(out.stop_reason, "enough")
        self.assertEqual(out.search_calls, 1)
        self.assertEqual(out.tokens, 33)

    def test_stops_after_two_stalled_rounds_and_degrades_failed_check(self):
        c1 = chunk("c1", "d1.md", "重复块")
        store = FakeStore({"甲 和 乙 的区别": [c1], "甲 区别": [c1], "乙 区别": [c1]})
        searcher = AgenticSearch(store, max_rounds=4, check=True, planner="rule")
        with mock.patch("kb_lab.generate.chat_meta", side_effect=RuntimeError("boom")):
            out = searcher.run("甲 和 乙 的区别", generate_answer=False)
        self.assertEqual(out.stop_reason, "no_new_chunks")
        self.assertEqual(out.search_calls, 3)
        self.assertEqual(out.rounds[0].check, "failed")

    def test_empty_retrieval_returns_valid_refusal_result(self):
        store = FakeStore({})
        searcher = AgenticSearch(store, planner="none", check=False)
        out_once = searcher.search_once("不存在的问题", generate_answer=True)
        self.assertIsNotNone(out_once.result)
        self.assertTrue(out_once.result.ok)
        self.assertIsNone(out_once.result.answer)

        out_run = searcher.run("不存在的问题", generate_answer=True)
        self.assertIsNotNone(out_run.result)
        self.assertTrue(out_run.result.ok)
        self.assertIsNone(out_run.result.answer)

    def test_context_keeps_first_round_hits(self):
        # 首轮命中的块必须留在上下文里，不能被后续轮次挤掉（mh07 踩过的坑）
        first = [chunk(f"f{i}", "a.md", f"首轮{i}") for i in range(3)]
        second = [chunk(f"s{i}", "b.md", f"次轮{i}") for i in range(5)]
        store = FakeStore({"q": first, "q2": second})
        searcher = AgenticSearch(store, max_rounds=2, check=False, planner="none")
        out = searcher.run("q", generate_answer=False)
        ids = {c.id for c in out.chunks}
        # 首轮的块必须都在（max_context_chunks 默认 8 >= 3）
        self.assertTrue({f"f{i}" for i in range(3)}.issubset(ids))

    def test_doc_quota_caps_one_document(self):
        # 一篇长文档不该吃满整个上下文预算
        many = [chunk(f"x{i}", "big.md", f"大文档{i}") for i in range(10)]
        store = FakeStore({"q": many})
        searcher = AgenticSearch(store, max_rounds=1, check=False,
                                 planner="none", max_context_chunks=6, max_docs_cap=2)
        out = searcher.run("q", generate_answer=False)
        self.assertLessEqual(len(out.chunks), 2)

    def test_search_once_single_round(self):
        store = FakeStore({"q": [chunk("a", "d.md", "x")]})
        searcher = AgenticSearch(store, planner="none")
        out = searcher.search_once("q", generate_answer=False)
        self.assertEqual(out.search_calls, 1)
        self.assertEqual(out.stop_reason, "single_pass")

    def test_oracle_cover_uses_union(self):
        reference = "PagedAttention 用分页管理 KV cache 消除显存碎片；StreamingLLM 用滑动窗口加注意力汇点处理超长序列"
        c1 = chunk("c1", "a.md", "PagedAttention 将 KV cache 分页管理，消除显存碎片")
        c2 = chunk("c2", "b.md", "StreamingLLM 用滑动窗口和注意力汇点处理超长序列")
        union_cov = agentic.oracle_cover([c1, c2], reference)
        self.assertGreater(union_cov, 0.6)


class TestCoverageMetric(unittest.TestCase):
    def test_union_beats_single_chunk(self):
        # 跨文档题：单块最大覆盖达不到阈值，并集才够 —— 这正是第一版 recall 全 0 的原因
        reference = "PagedAttention 用分页管理 KV cache 消除显存碎片；StreamingLLM 用滑动窗口加注意力汇点处理超长序列"
        t1 = "PagedAttention 将 KV cache 分页管理，消除显存碎片"
        t2 = "StreamingLLM 用滑动窗口和注意力汇点处理超长序列"
        single = max(eval_agentic._cover([t1], reference), eval_agentic._cover([t2], reference))
        union = eval_agentic._cover([t1, t2], reference)
        self.assertGreater(union, single)
        self.assertGreater(union, 0.6)

    def test_empty_reference_is_zero(self):
        self.assertEqual(eval_agentic._cover(["任意内容"], ""), 0.0)


class TestStageVerdicts(unittest.TestCase):
    def _row(self, **kw):
        base = {
            "qid": "q", "question": "q", "rounds": 1, "stop_reason": "enough",
            "new_chunks": 3, "context_chunks": 5, "context_docs": 2, "tokens": 100,
            "latency_ms": 1000, "recall_cover": 0.8, "first_cover": 0.8, "hit": True,
            "verdict": "correct", "cite_total": 2, "cite_hit": 2, "route": "single",
            "subqueries": ["q"],
        }
        base.update(kw)
        return eval_agentic.Row(**base)

    def test_all_pass_row(self):
        stages = eval_agentic._stage_verdicts(self._row(), False, ["enough"])
        verdicts = {s["name"]: s["verdict"] for s in stages}
        self.assertEqual(verdicts["answer"], "pass")
        self.assertEqual(verdicts["context"], "pass")
        self.assertEqual(verdicts["cite"], "pass")

    def test_requery_warns_when_round2_adds_zero_chunks(self):
        # 首轮拿到 3 块但第 2 轮 0 新增时，requery 应判 warn，不能被首轮命中掩盖
        stages = eval_agentic._stage_verdicts(
            self._row(rounds=2, new_chunks=3, requery_new_chunks=0), True, ["need_more", "skipped"]
        )
        verdicts = {s["name"]: s["verdict"] for s in stages}
        self.assertEqual(verdicts["requery"], "warn")

    def test_multihop_unsplit_marked_fail_in_plan_stage(self):
        stages = eval_agentic._stage_verdicts(
            self._row(tier="multihop", subqueries=["只有一个问题"]), False, ["skipped"]
        )
        verdicts = {s["name"]: s["verdict"] for s in stages}
        self.assertEqual(verdicts["plan"], "fail")

    def test_retrieval_miss_marked_fail(self):
        stages = eval_agentic._stage_verdicts(
            self._row(recall_cover=0.2, first_cover=0.2, verdict="wrong"), False, ["enough"])
        verdicts = {s["name"]: s["verdict"] for s in stages}
        self.assertEqual(verdicts["first_recall"], "fail")
        self.assertEqual(verdicts["context"], "fail")

    def test_self_check_failure_surfaces(self):
        stages = eval_agentic._stage_verdicts(self._row(), True, ["failed"])
        verdicts = {s["name"]: s["verdict"] for s in stages}
        self.assertEqual(verdicts["coverage"], "fail")

    def test_hitting_round_limit_is_warn(self):
        stages = eval_agentic._stage_verdicts(
            self._row(rounds=3, stop_reason="max_rounds"), True, ["need_more", "need_more", "skipped"])
        verdicts = {s["name"]: s["verdict"] for s in stages}
        self.assertEqual(verdicts["stop"], "warn")

    def test_no_citation_is_na(self):
        stages = eval_agentic._stage_verdicts(self._row(cite_total=0, cite_hit=0), False, ["enough"])
        verdicts = {s["name"]: s["verdict"] for s in stages}
        self.assertEqual(verdicts["cite"], "n/a")

    def test_eight_stages_in_order(self):
        stages = eval_agentic._stage_verdicts(self._row(), False, ["enough"])
        self.assertEqual([s["name"] for s in stages], [n for n, _ in eval_agentic.STAGES])


class TestMergeRepeatsAndReport(unittest.TestCase):
    def _report(self, quality, latency, marker="r0"):
        return {
            "config": "routed",
            "scores": {"quality": quality, "recall@k": 0.8, "correct": 0.7, "partial": 0.1, "wrong": 0.2, "cite": 1.0},
            "ops": {"latency_p50_s": latency, "latency_p95_s": latency * 1.5,
                    "tokens_p50": 5000, "tokens_mean": 5200, "rounds_mean": 2.0, "docs_mean": 2.5},
            "rows": [{"qid": marker, "verdict": "correct", "question": "q", "stages": []}],
            "stages": {},
        }

    def test_median_and_interval_picks_median_run(self):
        merged = eval_agentic.merge_repeats([
            self._report(0.60, 12.0, "low"),
            self._report(0.70, 14.0, "high"),
            self._report(0.65, 13.0, "mid"),
        ])
        self.assertEqual(merged["scores"]["quality"], 0.65)
        self.assertEqual(merged["intervals"]["quality"]["min"], 0.60)
        self.assertEqual(merged["intervals"]["quality"]["max"], 0.70)
        self.assertEqual(merged["rows"][0]["qid"], "mid")
        self.assertEqual(merged["repeat"], 3)

    def test_single_run_has_no_interval(self):
        merged = eval_agentic.merge_repeats([self._report(0.5, 10.0)])
        self.assertNotIn("quality", merged.get("intervals") or {})

    def test_report_renders_recall_and_escapes_single_quotes(self):
        rep = self._report(0.8, 4.0)
        rep["rows"] = [{
            "qid": "g01",
            "verdict": "wrong",
            "question": "q",
            "answer": "bad",
            "reference": "ref",
            "judge_note": "漏了重点",
            "stages": [{"name": "plan", "verdict": "warn", "note": "x' onclick='alert(1)"}],
        }]
        rep["stages"] = {"plan": {"label": "拆查询", "pass": 0, "warn": 1, "fail": 0, "n/a": 0}}
        html_doc = report_kb.render(rep)
        self.assertIn("0.800", html_doc)
        self.assertNotIn("onclick='alert", html_doc)
        self.assertIn("&#x27;", html_doc)
        self.assertIn("漏了重点", html_doc)
        self.assertIn(".compare{display:grid", html_doc)


class TestConfigs(unittest.TestCase):
    def test_all_configs_wired(self):
        for name, cfg in eval_agentic.CONFIGS.items():
            self.assertIn(cfg["runner"], ("once", "agentic", "routed"), name)
            self.assertIn(cfg["planner"], ("none", "rule", "llm"), name)
            self.assertIn(cfg["stance"], ("lenient", "strict"), name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
