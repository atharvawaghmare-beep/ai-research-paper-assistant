"""recommendation snapshots: same library, same recommendations

Revision ID: b4d8e2f6a913
Revises: a7c3e91d2f40
Create Date: 2026-10-17 18:00:00.000000

Stores the recommendation set computed for each composition of a user's library
(fingerprinted by its papers' categories), so a reload, a refresh or a backend
restart shows the same set until papers that change the categories are added or
deleted. New table only; nothing existing changes.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = 'b4d8e2f6a913'
down_revision: Union[str, Sequence[str], None] = 'a7c3e91d2f40'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'recommendation_snapshots',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('library_signature', sa.String(length=64), nullable=False),
        sa.Column('interest_profile', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('items', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('last_used_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('user_id', 'library_signature', name='uq_recommendation_snapshots_user_signature'),
    )
    op.create_index(op.f('ix_recommendation_snapshots_user_id'), 'recommendation_snapshots', ['user_id'], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_recommendation_snapshots_user_id'), table_name='recommendation_snapshots')
    op.drop_table('recommendation_snapshots')
