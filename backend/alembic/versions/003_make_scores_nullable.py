"""Make confidence_gap and consistency_failure nullable in verification_reports and sentence_analyses.

Revision ID: 003_make_scores_nullable
Revises: 002_add_corrected_response
Create Date: 2026-07-29
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = '003_make_scores_nullable'
down_revision: Union[str, None] = '002_add_corrected_response'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table('verification_reports') as batch_op:
        batch_op.alter_column(
            'confidence_gap_score',
            existing_type=sa.Float(),
            nullable=True,
        )
        batch_op.alter_column(
            'consistency_failure_score',
            existing_type=sa.Float(),
            nullable=True,
        )
    with op.batch_alter_table('sentence_analyses') as batch_op:
        batch_op.alter_column(
            'confidence_gap',
            existing_type=sa.Float(),
            nullable=True,
        )
        batch_op.alter_column(
            'consistency_failure',
            existing_type=sa.Float(),
            nullable=True,
        )


def downgrade() -> None:
    with op.batch_alter_table('verification_reports') as batch_op:
        batch_op.alter_column(
            'confidence_gap_score',
            existing_type=sa.Float(),
            nullable=False,
        )
        batch_op.alter_column(
            'consistency_failure_score',
            existing_type=sa.Float(),
            nullable=False,
        )
    with op.batch_alter_table('sentence_analyses') as batch_op:
        batch_op.alter_column(
            'confidence_gap',
            existing_type=sa.Float(),
            nullable=False,
        )
        batch_op.alter_column(
            'consistency_failure',
            existing_type=sa.Float(),
            nullable=False,
        )
