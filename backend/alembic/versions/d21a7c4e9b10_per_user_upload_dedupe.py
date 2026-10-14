"""per-user upload dedupe: checksum unique per user, not globally

Revision ID: d21a7c4e9b10
Revises: 8c1facaec960
Create Date: 2026-10-14 12:00:00.000000

Phase 21 hardening: the same PDF uploaded by two different users is two
independent library entries. Before, `checksum_sha256` was globally unique,
so the second user got a 409 naming the first user's file. Existing rows are
untouched — the old constraint was stricter than the new one, so every
existing row already satisfies (user_id, checksum_sha256) uniqueness.
"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = 'd21a7c4e9b10'
down_revision: Union[str, Sequence[str], None] = '8c1facaec960'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.drop_constraint('uploaded_papers_checksum_sha256_key', 'uploaded_papers', type_='unique')
    op.create_unique_constraint('uq_uploaded_papers_user_checksum', 'uploaded_papers', ['user_id', 'checksum_sha256'])


def downgrade() -> None:
    """Downgrade schema. Fails if two users have since uploaded the same PDF —
    remove one of those rows first."""
    op.drop_constraint('uq_uploaded_papers_user_checksum', 'uploaded_papers', type_='unique')
    op.create_unique_constraint('uploaded_papers_checksum_sha256_key', 'uploaded_papers', ['checksum_sha256'])
