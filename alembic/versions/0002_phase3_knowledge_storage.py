"""Phase 3 official knowledge records and searchable chunks.

Revision ID: 0002_phase3_knowledge_storage
Revises: 0001_initial_case_schema
Create Date: 2026-12-27
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0002_phase3_knowledge_storage"
down_revision: Union[str, Sequence[str], None] = "0001_initial_case_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "knowledge_records",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("scheme_or_procedure_name", sa.String(length=255), nullable=False),
        sa.Column("department", sa.String(length=255), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column(
            "eligibility_conditions",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("benefit_amount", sa.String(length=255), nullable=True),
        sa.Column(
            "required_documents",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("application_procedure", sa.Text(), nullable=True),
        sa.Column("responsible_authority", sa.String(length=255), nullable=True),
        sa.Column("official_source_url", sa.String(length=1024), nullable=False),
        sa.Column("go_or_document_reference", sa.String(length=255), nullable=True),
        sa.Column("publication_date", sa.String(length=64), nullable=True),
        sa.Column("effective_date", sa.String(length=64), nullable=True),
        sa.Column("last_verified_date", sa.String(length=64), nullable=True),
        sa.Column("verification_status", sa.String(length=32), nullable=False),
        sa.Column("source_version", sa.Integer(), nullable=False),
        sa.Column(
            "update_history",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("official_source_url"),
    )
    op.create_index(
        "ix_knowledge_records_scheme_name",
        "knowledge_records",
        ["scheme_or_procedure_name"],
    )
    op.create_index(
        "ix_knowledge_records_verification_status",
        "knowledge_records",
        ["verification_status"],
    )

    op.create_table(
        "knowledge_chunks",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_record_id", sa.String(length=36), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("source_url", sa.String(length=1024), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["knowledge_record_id"], ["knowledge_records.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_knowledge_chunks_record_id",
        "knowledge_chunks",
        ["knowledge_record_id"],
    )
    op.create_index(
        "ix_knowledge_chunks_content_hash",
        "knowledge_chunks",
        ["content_hash"],
    )
    op.execute(
        "CREATE INDEX ix_knowledge_chunks_fts ON knowledge_chunks "
        "USING gin (to_tsvector('english', content))"
    )


def downgrade() -> None:
    op.drop_index("ix_knowledge_chunks_fts", table_name="knowledge_chunks")
    op.drop_table("knowledge_chunks")
    op.drop_table("knowledge_records")
