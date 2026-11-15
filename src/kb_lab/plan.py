"""问题规划层：把一个提问拆成几条「各自能命中」的检索查询。

为什么必须有这一层：
一次性检索是「单发」的——查询里同时出现两个实体时，向量和 BM25 都会向
「两者同时出现」的块收敛，而语料里讲 A 和讲 B 的往往是两篇不同文档。
结果就是：答案需要跨文档时，第二篇永远进不了上下文。
这不是生成能力的锅，是查询形态的锅。

两档实现刻意并存，评测里要分别跑：
- rule  纯规则，零 token、零延迟、完全可解释，缺点是对复杂句式无能为力
- llm   让模型拆，能处理「为什么 A 会影响 B」这类隐含多跳，但每次多一次调用

如果规则档就能拿到 LLM 档的大部分收益，那就该默认用规则——
这正是评测要回答的问题，而不是拍脑袋选贵的那个。
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import jieba.posseg as pseg

from . import generate

# 并列连接词：出现它们才考虑拆分。单个「比」不算——同一篇文档内部的对比
# （「混合检索为什么比单一检索稳」）拆开反而会打断语义，那条题正确召回只要一次。
JOINERS = {"和", "与", "跟", "以及", "还有", "对比", "vs", "VS", "Vs"}

# 比较类问题的标志（只用于判断是否需要拆分，不参与切分）
COMPARE_CUES = ("区别", "不同", "差异", "对比", "相比", "优劣", "分别", "各自", "哪个", "谁更")

# 问句骨架：抽主题词时去掉，否则「有什么区别」会被当成检索词
_TOPIC_NOISE = re.compile(
    r"(有什么区别|有什么不同|有何不同|有什么差异|的区别|的不同|是什么|为什么|怎么样|"
    r"如何|怎么|哪些|哪个|多少|是否|可以|分别|各自|请|简述|说明|介绍一下|对比)"
)

# 实体片段的边界：这些词性/虚词出现就停（介词、连词、助词、副词、标点）
_STOP_FLAGS = {"p", "c", "u", "d", "x", "w", "y", "e", "o", "r"}
_STOP_WORDS = {"之间", "上", "中", "里", "的", "了", "是", "在", "对", "把", "将", "也", "都", "还", "就", "会", "能", "主要", "一般"}


@dataclass
class Plan:
    """一次规划的结果。subqueries 已去重、已包含原问题（永远不丢原问法）。"""

    original: str
    subqueries: list[str] = field(default_factory=list)
    method: str = "none"   # none / rule / llm
    llm_latency_ms: int = 0

    @property
    def is_multi(self) -> bool:
        return len(self.subqueries) > 1


def _tokens(question: str) -> list[tuple[str, str, int, int]]:
    """分词并带上原文字符偏移，方便后面按原文切片取实体。

    jieba 会把 `Adapter-tuning` 切成 `Adapter` / `-` / `tuning`，
    靠拼接 token 取实体必然丢连字符；按偏移切原文才不会改动用户写法。
    """
    out: list[tuple[str, str, int, int]] = []
    pos = 0
    for w in pseg.cut(question):
        out.append((w.word, w.flag, pos, pos + len(w.word)))
        pos += len(w.word)
    return out


# 实体内部允许出现的符号：`Adapter-tuning`、`self-RAG`、`Qwen2.5`、`C#` 都是实体的一部分
_ENTITY_GLUE = {"-", "_", ".", "+", "#", "/"}


def _is_joiner(token: tuple[str, str, int, int]) -> bool:
    word, flag = token[0], token[1]
    return word in JOINERS and flag not in ("nz", "v")


def _entity_left(tokens: list[tuple[str, str, int, int]], question: str, joiner_idx: int) -> str:
    """连接词左边的实体：向左取连续实词，遇到虚词/标点就停，返回原文切片。

    空白 token 要跳过而不是当边界——「vLLM 和 LightLLM」里的空格是分词产物，
    把它当边界会让两侧都取空，正是第一版拆不动的真实原因。
    """
    start: int | None = None
    for word, flag, s, _e in reversed(tokens[:joiner_idx]):
        if not word.strip():
            continue
        if word in _ENTITY_GLUE:
            continue
        if flag in _STOP_FLAGS or word in _STOP_WORDS or _is_joiner((word, flag, s, s)):
            break
        start = s
        if (tokens[joiner_idx][2] - start) >= 24:
            break
    if start is None:
        return ""
    return question[start : tokens[joiner_idx][2]].strip(" -_.")


def _entity_right(tokens: list[tuple[str, str, int, int]], question: str, joiner_idx: int) -> str:
    end: int | None = None
    for word, flag, _s, e in tokens[joiner_idx + 1 :]:
        if not word.strip():
            continue
        if word in _ENTITY_GLUE:
            continue
        if flag in _STOP_FLAGS or word in _STOP_WORDS or _is_joiner((word, flag, 0, 0)):
            break
        end = e
        if (end - tokens[joiner_idx][3]) >= 24:
            break
    if end is None:
        return ""
    return question[tokens[joiner_idx][3] : end].strip(" -_.")


def _topic(tokens: list[tuple[str, str, int, int]], drop: list[str]) -> str:
    """主题限定词：问题里除了实体以外的名词/动名词。

    「vLLM 和 LightLLM 在调度上有什么不同」→ 「调度」
    检索是词袋模型，语序不重要，实体 + 主题词就够了。
    """
    text = "".join(t[0] for t in tokens)
    for entity in drop:
        text = text.replace(entity, " ")
    text = _TOPIC_NOISE.sub(" ", text)
    terms: list[str] = []
    for word, flag in pseg.cut(text):
        if word in _STOP_WORDS or flag in _STOP_FLAGS:
            continue
        if flag.startswith("n") or flag.startswith("v") or flag == "eng":
            if len(word) >= 2 or flag == "eng":
                terms.append(word)
    # 去重保序，最多留三个，太长的查询会把 BM25 的 IDF 稀释掉
    out: list[str] = []
    for t in terms:
        if t not in out:
            out.append(t)
    return " ".join(out[:3]).strip()


def rule_plan(question: str, max_queries: int = 4) -> Plan:
    """规则档：连接词左右各取一个实体，各配主题词成独立查询。"""
    tokens = _tokens(question)
    joiner_idx = [i for i, tok in enumerate(tokens) if _is_joiner(tok)]

    subqueries: list[str] = [question]
    if joiner_idx:
        pairs: list[tuple[str, str]] = []
        for idx in joiner_idx:
            left, right = _entity_left(tokens, question, idx), _entity_right(tokens, question, idx)
            if left and right:
                pairs.append((left, right))
        if pairs:
            entities: list[str] = []
            for left, right in pairs:
                for e in (left, right):
                    if e not in entities:
                        entities.append(e)
            topic = _topic(tokens, entities)
            for entity in entities[: max_queries - 1]:
                subqueries.append(f"{entity} {topic}".strip() if topic else entity)

    out: list[str] = []
    for q in subqueries:
        q = " ".join(q.split())
        if q and q not in out:
            out.append(q)
    return Plan(original=question, subqueries=out[:max_queries], method="rule")


PLAN_SYSTEM = """你把用户的问题改写成 1-4 条**可直接用于检索**的查询。

规则：
- 每条查询是关键词组合，不是问句；不要出现「请问」「是什么」这类词；
- 问题涉及两个概念的比较时，各自单独一条查询，不要合并成一条；
- 问题需要跨多篇资料才能回答时，把中间步骤拆成独立查询；
- 单跳问题只输出 1 条（就是原问题的关键词化），不要为了凑数硬拆。

只输出 JSON：{"queries": ["...", "..."], "multi_hop": true|false}"""


def llm_plan(question: str, model: str | None = None, timeout: int = 60) -> Plan:
    """LLM 档：能处理规则档拆不动的句式（隐含因果、嵌套条件）。"""
    started = time.time()
    messages = [
        {"role": "system", "content": PLAN_SYSTEM},
        {"role": "user", "content": question},
    ]
    try:
        raw = generate.chat(messages, model=model, timeout=timeout) if model else generate.chat(messages, timeout=timeout)
    except Exception:  # noqa: BLE001 - 规划失败不该让整条评测挂掉
        return rule_plan(question)

    latency = int((time.time() - started) * 1000)
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        return rule_plan(question)
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return rule_plan(question)

    queries = [str(q).strip() for q in (data.get("queries") or []) if str(q).strip()]
    if not queries:
        return rule_plan(question)

    out: list[str] = [question]
    for q in queries[:3]:
        if q not in out:
            out.append(q)
    return Plan(original=question, subqueries=out, method="llm", llm_latency_ms=latency)


def plan(question: str, planner: str = "rule", model: str | None = None) -> Plan:
    if planner == "none":
        return Plan(original=question, subqueries=[question], method="none")
    if planner == "llm":
        return llm_plan(question, model=model)
    return rule_plan(question)