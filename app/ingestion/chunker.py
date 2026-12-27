import math
import re
from dataclasses import dataclass, field
from typing import Any

from app.config import settings

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*```")


@dataclass(slots=True)
class Chunk:
    chunk_index: int
    content: str
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


def estimate_tokens(text: str) -> int:
    """Fast offline-safe token estimator (works without downloading tiktoken BPE files)."""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = len(text) - cjk
    return max(1, cjk + math.ceil(other / 4)) if text.strip() else 0


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split text by Markdown headings while ignoring '#' inside fenced code blocks."""
    sections: list[tuple[str, list[str]]] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    in_code_block = False

    def flush() -> None:
        joined = "\n".join(buffer).strip()
        if joined:
            path = " > ".join(title for _, title in heading_stack)
            sections.append((path, joined))
        buffer.clear()

    for line in text.splitlines():
        if _FENCE_RE.match(line):
            in_code_block = not in_code_block
            buffer.append(line)
            continue

        if not in_code_block:
            match = _HEADING_RE.match(line)
            if match:
                flush()
                level = len(match.group(1))
                title = match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                buffer.append(line)
                continue

        buffer.append(line)

    flush()
    return sections


def _split_preserving_code_blocks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Group paragraphs and fenced code blocks without breaking code fences mid-block."""
    units: list[str] = []
    current: list[str] = []
    in_code = False

    for line in text.splitlines():
        if _FENCE_RE.match(line):
            current.append(line)
            if in_code:
                units.append("\n".join(current).strip())
                current.clear()
                in_code = False
            else:
                # Flush prose accumulated before the code block
                if len(current) > 1:
                    prose = "\n".join(current[:-1]).strip()
                    if prose:
                        units.append(prose)
                    current = [line]
                in_code = True
            continue

        if not in_code and not line.strip():
            if current:
                block = "\n".join(current).strip()
                if block:
                    units.append(block)
                current.clear()
            continue

        current.append(line)

    if current:
        tail = "\n".join(current).strip()
        if tail:
            units.append(tail)

    # A code fragment must have its own fences. Never prepend a prose overlap
    # taken from the middle of a code block.
    chunks: list[str] = []
    acc = ""
    for unit in units:
        if _FENCE_RE.match(unit) and len(unit) > chunk_size:
            if acc:
                chunks.append(acc)
                acc = ""
            lines = unit.splitlines()
            opening = lines.pop(0)
            if lines and _FENCE_RE.match(lines[-1]):
                lines.pop()
            budget = max(1, chunk_size - len(opening) - 5)
            part = []
            for line in lines:
                if part and len("\n".join([*part, line])) > budget:
                    chunks.append("\n".join([opening, *part, "\x60\x60\x60"]))
                    part = []
                part.append(line)
            if part:
                chunks.append("\n".join([opening, *part, "\x60\x60\x60"]))
            continue
        if not acc:
            if len(unit) <= chunk_size:
                acc = unit
            else:
                chunks.extend(_hard_slice(unit, chunk_size, overlap))
            continue

        candidate = f"{acc}\n\n{unit}"
        if len(candidate) <= chunk_size:
            acc = candidate
        else:
            chunks.append(acc)
            if len(unit) <= chunk_size:
                if overlap > 0 and len(acc) > overlap and "\x60\x60\x60" not in acc:
                    # Keep a small clean tail only when it fits comfortably
                    tail_slice = acc[-overlap:].lstrip()
                    combined = f"{tail_slice}\n\n{unit}"
                    acc = combined if len(combined) <= chunk_size else unit
                else:
                    acc = unit
            else:
                chunks.extend(_hard_slice(unit, chunk_size, overlap))
                acc = ""

    if acc:
        chunks.append(acc)

    return chunks


def _hard_slice(text: str, chunk_size: int, overlap: int) -> list[str]:
    step = max(1, chunk_size - overlap)
    parts: list[str] = []
    for start in range(0, len(text), step):
        piece = text[start : start + chunk_size].strip()
        if piece:
            parts.append(piece)
        if start + chunk_size >= len(text):
            break
    return parts


def chunk_document(
    content: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    size = settings.CHUNK_SIZE if chunk_size is None else chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP

    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Require 0 <= chunk_overlap < chunk_size.")
    sections = _split_markdown_sections(content)
    chunks: list[Chunk] = []
    idx = 0

    for heading_path, body in sections:
        pieces = (
            [body]
            if len(body) <= size
            else _split_preserving_code_blocks(body, size, overlap)
        )
        for piece in pieces:
            cleaned = piece.strip()
            if not cleaned:
                continue
            chunks.append(
                Chunk(
                    chunk_index=idx,
                    content=cleaned,
                    token_count=estimate_tokens(cleaned),
                    metadata={"heading_path": heading_path} if heading_path else {},
                )
            )
            idx += 1

    return chunks
