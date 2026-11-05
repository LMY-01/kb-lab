"""生成层：把检索到的片段拼成结构化 prompt，调 OpenAI 兼容端点，解析带引用的答案。

默认走本机 magpie 网关（127.0.0.1:3425），免费额度够用；
任何 OpenAI 兼容端点都能通过环境变量换上。
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from .ingest import Chunk

DEFAULT_BASE = os.environ.get("KB_BASE_URL", "http://127.0.0.1:3425/v1")
DEFAULT_MODEL = os.environ.get("KB_MODEL", "bailian/deepseek-v4.1-flash-1017")

SYSTEM_PROMPT = """你是一个严谨的知识库问答助手。你只能依据【资料】回答，不得使用资料以外的知识。

规则：
1. 资料里没有答案时，answer 填 null，并在 reason 里说明缺什么，不要编造。
2. 每个结论都要给出处：evidence 里填资料编号和原文中**逐字出现**的句子片段。
3. quote 必须从【资料】原文复制，不得改写、不得用省略号拼接不相邻的句子。
4. 引用不到原文依据的内容，宁可不写。

输出严格为 JSON，不要加解释文字或 markdown 代码块：
{"answer": "答案文本或 null", "evidence": [{"chunk_id": "块编号", "quote": "原文片段"}], "reason": "简短说明"}"""

USER_TEMPLATE = """【资料】
{context}

【问题】
{question}

按 JSON 格式输出。"""


class GenerationResult:
    __slots__ = ("answer", "evidence", "reason", "raw", "latency_ms", "ok", "error")

    def __init__(self, answer=None, evidence=None, reason="", raw="", latency_ms=0, ok=True, error=""):
        self.answer = answer
        self.evidence = evidence or []
        self.reason = reason
        self.raw = raw
        self.latency_ms = latency_ms
        self.ok = ok
        self.error = error


def build_context(chunks: list[Chunk]) -> str:
    lines = []
    for c in chunks:
        loc = f"{c.source}" + (f" p.{c.page}" if c.page else "")
        lines.append(f"[{c.id}] ({loc})\n{c.text}")
    return "\n\n---\n\n".join(lines)


def parse_json_reply(text: str) -> GenerationResult:
    """模型偶尔会套 ```json 或加前言，这里做宽松解析。"""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```")[1] if "```" in cleaned[3:] else cleaned.strip("`")
        cleaned = cleaned.removeprefix("json").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        return GenerationResult(raw=text, ok=False, error="输出里找不到 JSON")
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        return GenerationResult(raw=text, ok=False, error=f"JSON 解析失败: {exc}")
    evidence = data.get("evidence") or []
    if not isinstance(evidence, list):
        evidence = []
    return GenerationResult(
        answer=data.get("answer"),
        evidence=[e for e in evidence if isinstance(e, dict)],
        reason=str(data.get("reason", "")),
        raw=text,
        ok=True,
    )


def chat(messages: list[dict], base_url: str = DEFAULT_BASE, model: str = DEFAULT_MODEL,
         temperature: float = 0.0, timeout: int = 90) -> str:
    key = os.environ.get("KB_API_KEY", "")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(
            {"model": model, "messages": messages, "temperature": temperature}
        ).encode(),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {key}"} if key else {}),
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read())
    return payload["choices"][0]["message"]["content"]


def answer(
    question: str,
    chunks: list[Chunk],
    base_url: str = DEFAULT_BASE,
    model: str = DEFAULT_MODEL,
) -> GenerationResult:
    if not chunks:
        return GenerationResult(answer=None, reason="没有检索到相关资料", ok=True)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_TEMPLATE.format(
                context=build_context(chunks), question=question
            ),
        },
    ]
    started = time.time()
    try:
        raw = chat(messages, base_url=base_url, model=model)
    except urllib.error.URLError as exc:
        return GenerationResult(ok=False, error=f"端点不可达: {exc}", latency_ms=int((time.time() - started) * 1000))
    except Exception as exc:  # noqa: BLE001 - 端点异常统一降级成结果对象
        return GenerationResult(ok=False, error=f"调用失败: {exc}", latency_ms=int((time.time() - started) * 1000))

    result = parse_json_reply(raw)
    result.latency_ms = int((time.time() - started) * 1000)
    return result


def check_citations(result: GenerationResult, chunks: list[Chunk]) -> list[dict]:
    """校验 evidence 是否真的能在对应块原文里逐字找到——专抓假引用。"""
    by_id = {c.id: c for c in chunks}
    report = []
    for ev in result.evidence:
        cid = str(ev.get("chunk_id", ""))
        quote = str(ev.get("quote", "")).strip()
        chunk = by_id.get(cid)
        report.append(
            {
                "chunk_id": cid,
                "quote": quote,
                "chunk_found": chunk is not None,
                "quote_hit": bool(chunk and quote and quote in chunk.text),
            }
        )
    return report