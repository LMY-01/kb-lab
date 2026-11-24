"""多格式摄入：PDF / DOCX / Markdown / TXT → 统一切片。

设计要点
- 切块优先在句子边界断开，避免把一句话劈成两半污染 embedding；
- 每块保留 doc_id / page / idx，回答时能精确回溯到来源；
- 切块结果可序列化成 JSONL，评测时复用同一份切片保证可比性。
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".md", ".markdown", ".txt"}

# 中英句子边界：句号/问号/叹号/分号/换行后断开
_SENT_END = re.compile(r"(?<=[。！？；!?;\n])")


@dataclass
class Chunk:
    id: str
    doc_id: str
    source: str
    text: str
    idx: int
    page: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Document:
    doc_id: str
    source: str
    pages: list[tuple[int | None, str]]


def _sha8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


# ---------------------------------------------------------------- 读取


def _read_pdf(path: Path) -> list[tuple[int | None, str]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def _read_docx(path: Path) -> list[tuple[int | None, str]]:
    import docx

    doc = docx.Document(str(path))
    texts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [" ".join(cell.text.split()) for cell in row.cells]
            if any(cells):
                texts.append(" | ".join(c for c in cells if c))
    return [(None, "\n".join(texts))]


def _read_text(path: Path) -> list[tuple[int | None, str]]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() in (".md", ".markdown"):
        raw = strip_markdown(raw)
    return [(None, raw)]


def _strip_code_fence(match: re.Match[str]) -> str:
    body = match.group(1)
    # 去掉开头的语言标识行（如 ```python\n）
    if "\n" in body:
        first, rest = body.split("\n", 1)
        if re.fullmatch(r"[A-Za-z0-9_+\-#.]{0,24}", first.strip()):
            body = rest
    return body.strip("\n")


def strip_markdown(text: str) -> str:
    """去掉 markdown 语法噪声，只留可读正文（代码块保留内容）。"""
    text = re.sub(r"```(.*?)```", _strip_code_fence, text, flags=re.DOTALL)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)          # 图片
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)      # 链接留文字
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)  # 标题井号
    text = re.sub(r"^\s{0,3}[>\-\*\+]\s+", "", text, flags=re.MULTILINE)  # 引用/列表
    text = re.sub(r"^\s*\|?[\s:\-|]{4,}\|?\s*$", "", text, flags=re.MULTILINE)  # 表格分隔线
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


_READERS = {
    ".pdf": _read_pdf,
    ".docx": _read_docx,
    ".md": _read_text,
    ".markdown": _read_text,
    ".txt": _read_text,
}


def load_document(path: Path) -> Document:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in _READERS:
        raise ValueError(f"不支持的格式: {path.name}（支持 {sorted(SUPPORTED)}）")
    doc_id = f"{path.stem}-{_sha8(str(path.resolve()))}"
    return Document(doc_id=doc_id, source=path.name, pages=_READERS[suffix](path))


# ---------------------------------------------------------------- 切片


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_END.split(text)]
    return [p for p in parts if p]


def chunk_text(text: str, size: int = 400, overlap: int = 80) -> list[str]:
    """按句子累加到 size 字符为一块；相邻块之间保留 overlap 字符的上下文。"""
    if size <= 0:
        raise ValueError("size 必须 > 0")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap 必须 0 <= overlap < size")

    sents: list[str] = []
    for para in text.split("\n\n"):
        sents.extend(split_sentences(para))

    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    has_new_content = False

    for sent in sents:
        # 单句超长（如没有标点的表格行）直接硬切
        while len(sent) > size:
            if buf and has_new_content:
                chunks.append("".join(buf).strip())
            buf, buf_len, has_new_content = [], 0, False
            chunks.append(sent[:size])
            sent = sent[size - overlap:]
        buf.append(sent)
        buf_len += len(sent)
        has_new_content = True
        if buf_len >= size:
            chunks.append("".join(buf).strip())
            # 保留尾部 overlap 字符作为下一块的开头，同时避免单句等于 size 时整句留作 overlap 导致下块翻倍
            tail: list[str] = []
            tail_len = 0
            if overlap > 0:
                for s in reversed(buf):
                    if tail_len >= overlap or tail_len + len(s) >= size:
                        break
                    tail.insert(0, s)
                    tail_len += len(s)
                if not tail and buf:
                    suffix = buf[-1][-overlap:]
                    tail = [suffix]
                    tail_len = len(suffix)
            buf, buf_len, has_new_content = tail, tail_len, False

    if buf and has_new_content and "".join(buf).strip():
        chunks.append("".join(buf).strip())

    return [c for c in chunks if len(c.strip()) >= 10]


def chunk_document(doc: Document, size: int = 400, overlap: int = 80) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_no, text in doc.pages:
        for piece in chunk_text(text, size=size, overlap=overlap):
            idx = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{doc.doc_id}-{idx:04d}",
                    doc_id=doc.doc_id,
                    source=doc.source,
                    text=piece,
                    idx=idx,
                    page=page_no,
                )
            )
    return chunks


def ingest_paths(paths: Iterable[str | Path], size: int = 400, overlap: int = 80) -> list[Chunk]:
    """把文件或目录（递归）摄入成切片列表。"""
    files: list[Path] = []
    for p in map(Path, paths):
        if not p.exists():
            raise FileNotFoundError(f"路径不存在: {p}")
        if p.is_dir():
            files.extend(
                sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED)
            )
        elif p.is_file() and p.suffix.lower() in SUPPORTED:
            files.append(p)
    out: list[Chunk] = []
    for f in files:
        out.extend(chunk_document(load_document(f), size=size, overlap=overlap))
    return out


def save_chunks(chunks: list[Chunk], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(path: str | Path) -> list[Chunk]:
    with Path(path).open(encoding="utf-8") as fh:
        return [Chunk(**json.loads(line)) for line in fh if line.strip()]