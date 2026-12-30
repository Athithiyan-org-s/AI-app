"""Add user_plugins, mcp_servers, and user_skills tables."""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0004_plugins_mcp_skills"
down_revision = "0003_chats_sidebar_idx"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    existing = set(insp.get_table_names())

    if "user_plugins" not in existing:
        op.create_table(
            "user_plugins",
            sa.Column("id", sa.String(length=64), primary_key=True),
            sa.Column("name", sa.String(length=128), nullable=False),
            sa.Column("description", sa.Text(), nullable=True),
            sa.Column("icon", sa.String(length=64), nullable=True),
            sa.Column("version", sa.String(length=32), nullable=True),
            sa.Column("author", sa.String(length=128), nullable=True),
            sa.Column("source_type", sa.String(length=32), nullable=True),
            sa.Column("endpoint_url", sa.Text(), nullable=True),
            sa.Column("auth_type", sa.String(length=32), nullable=True),
            sa.Column("auth_header", sa.String(length=64), nullable=True),
            sa.Column("permissions_json", sa.Text(), nullable=True),
            sa.Column("manifest_json", sa.Text(), nullable=True),
            sa.Column("enabled", sa.Boolean(), nullable=True),
            sa.Column("created_at", sa.String(length=64), nullable=True),
            sa.Column("updated_at", sa.String(length=64), nullable=True),
        )

    if "mcp_servers" not in existing:
        op.create_table(
            "mcp_servers",
            sa.Column("id", sa.String(length=64), primary_key=True),
            sa.Column("name", sa.String(length=128), nullable=False),
            sa.Column("transport", sa.String(length=32), nullable=True),
            sa.Column("url", sa.Text(), nullable=True),
            sa.Column("command", sa.Text(), nullable=True),
            sa.Column("args_json", sa.Text(), nullable=True),
            sa.Column("auth_type", sa.String(length=32), nullable=True),
            sa.Column("auth_ref", sa.String(length=128), nullable=True),
            sa.Column("status", sa.String(length=32), nullable=True),
            sa.Column("tools_json", sa.Text(), nullable=True),
            sa.Column("resources_json", sa.Text(), nullable=True),
            sa.Column("prompts_json", sa.Text(), nullable=True),
            sa.Column("permissions_json", sa.Text(), nullable=True),
            sa.Column("enabled", sa.Boolean(), nullable=True),
            sa.Column("last_error", sa.Text(), nullable=True),
            sa.Column("created_at", sa.String(length=64), nullable=True),
            sa.Column("updated_at", sa.String(length=64), nullable=True),
        )

    if "user_skills" not in existing:
        op.create_table(
            "user_skills",
            sa.Column("id", sa.String(length=64), primary_key=True),
            sa.Column("name", sa.String(length=128), nullable=False),
            sa.Column("description", sa.Text(), nullable=True),
            sa.Column("icon", sa.String(length=64), nullable=True),
            sa.Column("content_md", sa.Text(), nullable=True),
            sa.Column("triggers_json", sa.Text(), nullable=True),
            sa.Column("source_type", sa.String(length=32), nullable=True),
            sa.Column("enabled", sa.Boolean(), nullable=True),
            sa.Column("created_at", sa.String(length=64), nullable=True),
            sa.Column("updated_at", sa.String(length=64), nullable=True),
        )


def downgrade() -> None:
    op.drop_table("user_skills")
    op.drop_table("mcp_servers")
    op.drop_table("user_plugins")
