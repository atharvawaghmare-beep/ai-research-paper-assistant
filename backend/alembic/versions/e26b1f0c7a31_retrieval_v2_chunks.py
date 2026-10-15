"""retrieval v2: structure-aware chunk table + re-processing job status

Revision ID: e26b1f0c7a31
Revises: d21a7c4e9b10
Create Date: 2026-10-15 23:00:00.000000

Phase 26: the v2 chunker's rows live in a NEW table next to `document_chunks`,
so v1 chunk rows, their embeddings, FAISS vectors and offsets are never
touched. Ids start at 1,000,000,000 so v1 and v2 chunk ids never collide
(citations and analytics key on chunk_id). Downgrade drops only the new tables.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


# revision identifiers, used by Alembic.
revision: str = 'e26b1f0c7a31'
down_revision: Union[str, Sequence[str], None] = 'd21a7c4e9b10'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'document_chunks_v2',
        sa.Column('id', sa.Integer(), sa.Identity(start=1000000000), nullable=False),
        sa.Column('paper_id', sa.Integer(), nullable=False),
        sa.Column('chunker_version', sa.String(length=16), nullable=False),
        sa.Column('chunk_index', sa.Integer(), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('token_count', sa.Integer(), nullable=True),
        sa.Column('character_start', sa.Integer(), nullable=False),
        sa.Column('character_end', sa.Integer(), nullable=False),
        sa.Column('page_start', sa.Integer(), nullable=False),
        sa.Column('page_end', sa.Integer(), nullable=False),
        sa.Column('section_index', sa.Integer(), nullable=True),
        sa.Column('section_title', sa.String(length=300), nullable=True),
        sa.Column('subsection_title', sa.String(length=300), nullable=True),
        sa.Column('chunk_type', sa.String(length=16), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['paper_id'], ['uploaded_papers.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('paper_id', 'chunker_version', 'chunk_index', name='uq_document_chunks_v2_paper_version_index'),
    )
    op.create_index(op.f('ix_document_chunks_v2_paper_id'), 'document_chunks_v2', ['paper_id'], unique=False)
    op.create_table(
        'retrieval_index_v2_jobs',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('paper_id', sa.Integer(), nullable=False),
        sa.Column('index_key', sa.String(length=200), nullable=False),
        sa.Column('status', sa.String(length=16), nullable=False),
        sa.Column('chunk_count', sa.Integer(), nullable=True),
        sa.Column('seconds', sa.Float(), nullable=True),
        sa.Column('error', sa.Text(), nullable=True),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['paper_id'], ['uploaded_papers.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('paper_id', 'index_key', name='uq_retrieval_index_v2_jobs_paper_key'),
    )
    op.create_index(op.f('ix_retrieval_index_v2_jobs_paper_id'), 'retrieval_index_v2_jobs', ['paper_id'], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_retrieval_index_v2_jobs_paper_id'), table_name='retrieval_index_v2_jobs')
    op.drop_table('retrieval_index_v2_jobs')
    op.drop_index(op.f('ix_document_chunks_v2_paper_id'), table_name='document_chunks_v2')
    op.drop_table('document_chunks_v2')
