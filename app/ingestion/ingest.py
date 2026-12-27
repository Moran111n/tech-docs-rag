"""Offline ingestion CLI for loading Markdown docs into PostgreSQL (pgvector).

Usage:
    python -m app.ingestion.ingest
    python -m app.ingestion.ingest --dir data --chunk-size 500 --chunk-overlap 50 --force
"""

import argparse
import asyncio
from pathlib import Path

from app.config import settings
from app.db.init_db import init_db
from app.db.session import AsyncSessionLocal, engine
from app.ingestion.pipeline import ingest_directory
from app.llm.embeddings import EmbeddingClient
from app.retrieval.cache import QACache


async def run_ingest(
    data_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    force: bool,
    markdown_only: bool = True,
) -> None:
    # Ensure pgvector extension, tables, and schema upgrades exist
    await init_db()

    embedder = EmbeddingClient()
    cache = QACache()
    extensions = {".md", ".markdown"} if markdown_only else None

    try:
        async with AsyncSessionLocal() as session:
            results = await ingest_directory(
                session=session,
                embedder=embedder,
                directory=data_dir,
                force=force,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                extensions=extensions,
            )

        created = sum(1 for r in results if r.status == "created")
        updated = sum(1 for r in results if r.status == "updated")
        skipped = sum(1 for r in results if r.status == "skipped")
        total_chunks = sum(r.chunk_count for r in results)

        if created or updated:
            await cache.bump_version()

        print(f"Directory:      {data_dir.as_posix()}")
        print(f"Embedding mode: {embedder.mode} (model={embedder.model}, dim={embedder.dim})")
        print(f"Chunk params:   chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")
        print(
            f"Summary:        files={len(results)}, created={created}, "
            f"updated={updated}, skipped={skipped}, total_chunks={total_chunks}"
        )
    finally:
        await embedder.aclose()
        await cache.aclose()
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Markdown documents into pgvector.")
    parser.add_argument("--dir", type=Path, default=Path(settings.DATA_DIR), help="Source directory")
    parser.add_argument("--chunk-size", type=int, default=settings.CHUNK_SIZE, help="Target chunk size in characters")
    parser.add_argument("--chunk-overlap", type=int, default=settings.CHUNK_OVERLAP, help="Overlap size in characters")
    parser.add_argument("--force", action="store_true", help="Re-embed and replace existing docs")
    parser.add_argument(
        "--all-types",
        action="store_true",
        help="Ingest all supported file types (.md, .txt, .pdf, .html), not just Markdown",
    )
    args = parser.parse_args()

    asyncio.run(
        run_ingest(
            data_dir=args.dir,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            force=args.force,
            markdown_only=not args.all_types,
        )
    )


if __name__ == "__main__":
    main()
