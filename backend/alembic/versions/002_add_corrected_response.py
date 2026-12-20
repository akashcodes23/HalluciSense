"""Add corrected_response column to verification_reports.

Revision ID: 002_add_corrected_response
Revises: 001_initial_schema
Create Date: 2026-07-29
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = '002_add_corrected_response'
down_revision: Union[str, None] = '001_initial_schema'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    cols = {c["name"] for c in sa.inspect(bind).get_columns("verification_reports")}
    if "corrected_response" not in cols:
        op.add_column(
            "verification_reports",
            sa.Column("corrected_response", sa.Text(), nullable=True),
        )


def downgrade() -> None:
    bind = op.get_bind()
    cols = {c["name"] for c in sa.inspect(bind).get_columns("verification_reports")}
    if "corrected_response" in cols:
        op.drop_column("verification_reports", "corrected_response")
