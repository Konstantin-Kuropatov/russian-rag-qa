"""История поиска."""

import sqlalchemy as sa
from alembic import op

revision = "001"
down_revision = None


def upgrade() -> None:
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("question", sa.String, nullable=False),
        sa.Column("passage_ids", sa.JSON, nullable=False),
        sa.Column("latency_ms", sa.Double, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("predictions")
