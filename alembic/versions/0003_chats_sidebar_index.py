"""Add partial composite index for instant sidebar chat history listing."""
from __future__ import annotations

from alembic import op
from sqlalchemy import text

revision = "0003_chats_sidebar_idx"
down_revision = "0002_pgvector_messages"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_chats_sidebar_list "
                "ON chats (pinned DESC, updated_at DESC, id DESC) "
                "WHERE (archived IS NOT TRUE) AND (classification = 'user' OR classification IS NULL)"
            )
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(text("DROP INDEX IF EXISTS ix_chats_sidebar_list"))
