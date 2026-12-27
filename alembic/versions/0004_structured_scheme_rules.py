"""Add structured scheme categories and verified_rules_json to knowledge_records.

Revision ID: 0004_structured_scheme_rules
Revises: 0003_knowledge_freshness_claims
Create Date: 2026-12-27
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004_structured_scheme_rules"
down_revision: Union[str, None] = "0003_knowledge_freshness_claims"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "knowledge_records",
        sa.Column("final_resolved_url", sa.String(length=1024), nullable=True),
    )
    op.add_column(
        "knowledge_records",
        sa.Column(
            "incident_categories",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
    )
    op.add_column(
        "knowledge_records",
        sa.Column(
            "beneficiary_categories",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
    )
    op.add_column(
        "knowledge_records",
        sa.Column(
            "verified_rules_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
    )


def downgrade() -> None:
    op.drop_column("knowledge_records", "verified_rules_json")
    op.drop_column("knowledge_records", "beneficiary_categories")
    op.drop_column("knowledge_records", "incident_categories")
    op.drop_column("knowledge_records", "final_resolved_url")
