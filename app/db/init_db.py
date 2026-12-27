import asyncio

from sqlalchemy import text

from app.db.base import Base
from app.db.models import Document, DocumentChunk  # noqa: F401
from app.db.session import engine


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
        # Idempotent schema upgrade for existing document_chunks tables missing `source`
        await conn.execute(
            text(
                "ALTER TABLE document_chunks "
                "ADD COLUMN IF NOT EXISTS source VARCHAR(512)"
            )
        )
        await conn.execute(
            text(
                "UPDATE document_chunks dc "
                "SET source = d.source "
                "FROM documents d "
                "WHERE dc.document_id = d.id AND dc.source IS NULL"
            )
        )
        await conn.execute(
            text(
                "ALTER TABLE document_chunks "
                "ALTER COLUMN source SET NOT NULL"
            )
        )
        await conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_document_chunks_source "
                "ON document_chunks (source)"
            )
        )
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(init_db())
    print("Database initialized successfully.")
