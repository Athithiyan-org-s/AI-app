"""Add durable generation_id, generation_status, finish_reason, updated_at to messages."""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0006_durable_msg_gen"
down_revision = "0005_intelligence_runs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    cols = {c["name"] for c in insp.get_columns("messages")}

    if "generation_id" not in cols:
        op.add_column("messages", sa.Column("generation_id", sa.String(length=64), nullable=True, server_default=""))
    if "generation_status" not in cols:
        op.add_column("messages", sa.Column("generation_status", sa.String(length=32), nullable=True, server_default="completed"))
    if "finish_reason" not in cols:
        op.add_column("messages", sa.Column("finish_reason", sa.String(length=64), nullable=True, server_default=""))
    if "updated_at" not in cols:
        op.add_column("messages", sa.Column("updated_at", sa.String(length=64), nullable=True))

    if bind.dialect.name == "postgresql":
        op.execute(sa.text("CREATE INDEX IF NOT EXISTS ix_messages_generation_id ON messages (generation_id)"))


def downgrade() -> None:
    op.drop_column("messages", "updated_at")
    op.drop_column("messages", "finish_reason")
    op.drop_column("messages", "generation_status")
    op.drop_column("messages", "generation_id")
