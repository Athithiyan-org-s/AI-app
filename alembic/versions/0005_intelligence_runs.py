"""Add intelligence_runs table for routing, validation, and failure classification."""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0005_intelligence_runs"
down_revision = "0004_plugins_mcp_skills"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    if "intelligence_runs" not in set(insp.get_table_names()):
        op.create_table(
            "intelligence_runs",
            sa.Column("id", sa.String(length=64), primary_key=True),
            sa.Column("chat_id", sa.String(length=64), nullable=True),
            sa.Column("category", sa.String(length=64), nullable=True),
            sa.Column("primary_intent", sa.String(length=64), nullable=True),
            sa.Column("model_role", sa.String(length=32), nullable=True),
            sa.Column("subtasks_count", sa.Integer(), nullable=True),
            sa.Column("tools_used_json", sa.Text(), nullable=True),
            sa.Column("validation_ok", sa.Boolean(), nullable=True),
            sa.Column("failure_class", sa.String(length=64), nullable=True),
            sa.Column("issues_json", sa.Text(), nullable=True),
            sa.Column("correction_attempts", sa.Integer(), nullable=True),
            sa.Column("duration_ms", sa.Integer(), nullable=True),
            sa.Column("created_at", sa.String(length=64), nullable=True),
        )


def downgrade() -> None:
    op.drop_table("intelligence_runs")
