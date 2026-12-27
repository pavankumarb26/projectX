"""Add expiry/supersession dates, jurisdiction, and claim-level evidence to knowledge_records.

Revision ID: 0003_knowledge_freshness_claims
Revises: 0002_phase3_knowledge_storage
Create Date: 2026-12-27
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0003_knowledge_freshness_claims"
down_revision: Union[str, Sequence[str], None] = "0002_phase3_knowledge_storage"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("knowledge_records", sa.Column("expiry_date", sa.String(length=64), nullable=True))
    op.add_column("knowledge_records", sa.Column("supersession_date", sa.String(length=64), nullable=True))
    op.add_column("knowledge_records", sa.Column("superseded_by", sa.String(length=255), nullable=True))
    op.add_column(
        "knowledge_records",
        sa.Column("jurisdiction", sa.String(length=32), nullable=False, server_default="UNKNOWN"),
    )
    op.add_column(
        "knowledge_records",
        sa.Column(
            "claims_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
    )


def downgrade() -> None:
    op.drop_column("knowledge_records", "claims_json")
    op.drop_column("knowledge_records", "jurisdiction")
    op.drop_column("knowledge_records", "superseded_by")
    op.drop_column("knowledge_records", "supersession_date")
    op.drop_column("knowledge_records", "expiry_date")
