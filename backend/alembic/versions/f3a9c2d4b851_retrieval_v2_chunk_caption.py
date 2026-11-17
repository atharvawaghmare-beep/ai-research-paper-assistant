"""retrieval v2: caption of the table/figure a chunk belongs to

Revision ID: f3a9c2d4b851
Revises: e26b1f0c7a31
Create Date: 2026-10-16 00:30:00.000000

Phase 26: a table chunk (and every fragment of a long table) records its
table's caption, a caption chunk its own caption without the figure text
extracted before it — used for embedding, scoring and "In Table 2, ..."
routing. Only the v2 table changes.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


# revision identifiers, used by Alembic.
revision: str = 'f3a9c2d4b851'
down_revision: Union[str, Sequence[str], None] = 'e26b1f0c7a31'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('document_chunks_v2', sa.Column('caption', sa.String(length=300), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('document_chunks_v2', 'caption')
