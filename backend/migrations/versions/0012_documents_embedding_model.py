from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from app.config import get_settings

revision: str = "0012"
down_revision: str | Sequence[str] | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS embedding_model TEXT")
    op.get_bind().execute(
        sa.text("UPDATE documents SET embedding_model = :model WHERE embedding_model IS NULL AND status = 'ready'"),
        {"model": get_settings().active_embedding_model},
    )


def downgrade() -> None:
    op.execute("ALTER TABLE documents DROP COLUMN IF EXISTS embedding_model")
