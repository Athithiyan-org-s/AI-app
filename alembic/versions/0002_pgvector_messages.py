"""Add pgvector embedding columns to messages for semantic conversation history retrieval."""
from __future__ import annotations

from alembic import op
from sqlalchemy import text

revision = "0002_pgvector_messages"
down_revision = "0001_initial_pg"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return
    has_vector = bind.execute(
        text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
    ).first()
    if has_vector:
        op.execute(text("ALTER TABLE messages ADD COLUMN IF NOT EXISTS embedding vector(384)"))
        op.execute(text("ALTER TABLE messages ADD COLUMN IF NOT EXISTS embedding_model TEXT DEFAULT ''"))


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(text("ALTER TABLE messages DROP COLUMN IF EXISTS embedding"))
        op.execute(text("ALTER TABLE messages DROP COLUMN IF EXISTS embedding_model"))
