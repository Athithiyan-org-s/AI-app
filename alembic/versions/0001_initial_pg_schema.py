"""Initial ThinkFrame AI PostgreSQL schema, GIN FTS indexes, and optional pgvector."""
from __future__ import annotations

from alembic import op
from sqlalchemy import text

from ai_app.database import Base

revision = "0001_initial_pg"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind)

    if bind.dialect.name == "postgresql":
        # Trigram extension for partial/multilingual/typo-tolerant search
        op.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))

        # GIN full-text search indexes on chats, messages, document_chunks, memories
        op.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_chats_title_tsv ON chats "
                "USING GIN (to_tsvector('simple', COALESCE(title, '')))"
            )
        )
        op.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_chats_title_trgm ON chats "
                "USING GIN (title gin_trgm_ops)"
            )
        )
        op.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_messages_content_tsv ON messages "
                "USING GIN (to_tsvector('simple', COALESCE(content, '')))"
            )
        )
        op.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_doc_chunks_content_tsv ON document_chunks "
                "USING GIN (to_tsvector('simple', COALESCE(content, '')))"
            )
        )
        op.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_memories_content_tsv ON memories "
                "USING GIN (to_tsvector('simple', COALESCE(content, '')))"
            )
        )

        # Optional native pgvector extension & embedding metadata columns
        has_vector = bind.execute(
            text("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'")
        ).first()
        if has_vector:
            op.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            op.execute(text("ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS embedding vector(384)"))
            op.execute(text("ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS embedding_model TEXT DEFAULT ''"))
            op.execute(text("ALTER TABLE memories ADD COLUMN IF NOT EXISTS embedding vector(384)"))
            op.execute(text("ALTER TABLE memories ADD COLUMN IF NOT EXISTS embedding_model TEXT DEFAULT ''"))


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        for idx in (
            "ix_chats_title_tsv",
            "ix_chats_title_trgm",
            "ix_messages_content_tsv",
            "ix_doc_chunks_content_tsv",
            "ix_memories_content_tsv",
        ):
            op.execute(text(f"DROP INDEX IF EXISTS {idx}"))
    Base.metadata.drop_all(bind=bind)
