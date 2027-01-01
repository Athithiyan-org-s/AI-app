"""Keep legacy titles untouched and record ownership for new conversations."""
from alembic import op
import sqlalchemy as sa

revision = "0007_title_ownership"
down_revision = "0006_durable_msg_gen"
branch_labels = None
depends_on = None


def upgrade():
    columns = sa.inspect(op.get_bind()).get_columns("chats")
    if not any(c["name"] == "title_state" for c in columns):
        op.add_column("chats", sa.Column("title_state", sa.String(16), nullable=True))


def downgrade():
    # Older builds ignore the column. Keep ownership to protect manual renames.
    pass
