"""notifications: the classifier's primary + also-relevant categories

Revision ID: a7c3e91d2f40
Revises: f3a9c2d4b851
Create Date: 2026-10-17 12:00:00.000000

An alert keeps the category classifier's view of the paper it is about
(primary + also-relevant categories with calibrated percentages), so the alerts
bell shows them the same way as the paper page, recommendation cards and
Discover. Nullable and additive: existing alerts keep their `categories`.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = 'a7c3e91d2f40'
down_revision: Union[str, Sequence[str], None] = 'f3a9c2d4b851'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('notifications', sa.Column('predicted_categories', postgresql.JSONB(astext_type=sa.Text()), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('notifications', 'predicted_categories')
