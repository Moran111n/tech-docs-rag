import hashlib
import io
import json
from functools import lru_cache
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".pdf", ".html", ".htm"}


@dataclass(slots=True)
class LoadedDocument:
    source: str
    title: str
    file_type: str
    content: str
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)


def compute_sha256(data: bytes | str) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def _decode_text(raw: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_markdown_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        match = re.match(r"^\s*#\s+(.+?)\s*$", line)
        if match:
            return match.group(1).strip()[:255]
    return fallback[:255]


def _extract_pdf_text(raw: bytes) -> tuple[str, int]:
    reader = PdfReader(io.BytesIO(raw))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append(f"## Page {idx}\n\n{extracted}")
    return "\n\n".join(pages), len(reader.pages)


def _extract_html_text(text: str, fallback: str) -> tuple[str, str]:
    soup = BeautifulSoup(text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    title = soup.title.string.strip() if soup.title and soup.title.string else fallback
    body_text = soup.get_text("\n", strip=True)
    return body_text, title[:255]


def load_bytes(source: str, filename: str, raw: bytes) -> LoadedDocument:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    stem = Path(filename).stem
    content_hash = compute_sha256(raw)
    metadata: dict[str, Any] = {"filename": filename, "size_bytes": len(raw)}

    if ext in {".md", ".markdown"}:
        content = _decode_text(raw).strip()
        title = _extract_markdown_title(content, stem)
        file_type = "md"
    elif ext == ".txt":
        content = _decode_text(raw).strip()
        title = stem[:255]
        file_type = "txt"
    elif ext == ".pdf":
        content, page_count = _extract_pdf_text(raw)
        title = stem[:255]
        file_type = "pdf"
        metadata["page_count"] = page_count
    else:
        raw_html = _decode_text(raw)
        content, title = _extract_html_text(raw_html, stem)
        file_type = "html"

    if not content.strip():
        raise ValueError(f"Document '{source}' contains no extractable text.")

    return LoadedDocument(
        source=source,
        title=title,
        file_type=file_type,
        content=content,
        content_hash=content_hash,
        metadata=metadata,
    )


_EXAMPLE = re.compile(r"^\{\*\s+(?:\.\./)+docs_src/(\S+).*?\*\}\s*$", re.MULTILINE)
_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def _example_bundle() -> dict:
    return json.loads((_ROOT / "resources/fastapi_examples.json").read_text(encoding="utf-8"))


def _prepare_tutorial(doc: LoadedDocument) -> None:
    """Expand only bundled tutorials. Never resolve paths supplied by uploads."""
    bundle = _example_bundle()
    used = set()

    def expand(match: re.Match) -> str:
        path = match.group(1)
        if path in used:
            return ""
        code = bundle["examples"].get(path)
        if not code:
            raise ValueError(f"Missing FastAPI example: {path}")
        used.add(path)
        return f"\n```python\n{code}\n```\n"

    content = _EXAMPLE.sub(expand, doc.content.replace("\r\n", "\n"))
    content = re.sub(r"(?m)^///.*$", "", content)
    content = re.sub(r"(?m) +\{ #[^}]+\} *$", "", content)
    content = re.sub(r"</?(?:span|font|div)(?: [^>]*)?>", "", content)
    doc.content = re.sub(r"\n{3,}", "\n\n", content).strip()
    doc.title = _extract_markdown_title(doc.content, doc.title)
    doc.content_hash = compute_sha256(doc.content)
    doc.metadata.update(example_version=bundle["version"], examples=sorted(used))


def load_file(path: Path, base_dir: Path | None = None) -> LoadedDocument:
    raw = path.read_bytes()
    if base_dir is not None:
        try:
            source = path.resolve().relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            source = path.resolve().as_posix()
    else:
        source = path.name
    doc = load_bytes(source=source, filename=path.name, raw=raw)
    if path.resolve().parent == (_ROOT / "data").resolve() and "docs_src/" in doc.content:
        _prepare_tutorial(doc)
    return doc
