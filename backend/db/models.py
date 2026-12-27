import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UserORM(Base):
    """Authentication-ready user table (anonymous session users in Phase 2)."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    external_auth_id: Mapped[Optional[str]] = mapped_column(
        String(128), unique=True, nullable=True
    )
    phone: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    display_name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    role: Mapped[str] = mapped_column(String(32), default="family")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )

    cases: Mapped[list["CaseORM"]] = relationship(back_populates="user")


class CaseORM(Base):
    """Persistent fisherman-family assistance case."""

    __tablename__ = "cases"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    incident_category: Mapped[str] = mapped_column(
        String(64), default="unknown", index=True
    )
    urgency: Mapped[str] = mapped_column(String(32), default="normal", index=True)
    status: Mapped[str] = mapped_column(
        String(64), default="intake_in_progress", index=True
    )
    happened_at_sea: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    incident_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    incident_location: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    death_confirmation_status: Mapped[str] = mapped_column(
        String(64), default="not_applicable"
    )
    case_state_json: Mapped[dict] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    user: Mapped[Optional["UserORM"]] = relationship(back_populates="cases")
    facts: Mapped[list["CaseFactORM"]] = relationship(
        back_populates="case", cascade="all, delete-orphan"
    )
    conversations: Mapped[list["ConversationORM"]] = relationship(
        back_populates="case", cascade="all, delete-orphan"
    )
    action_plans: Mapped[list["ActionPlanORM"]] = relationship(
        back_populates="case", cascade="all, delete-orphan"
    )


class CaseFactORM(Base):
    """Normalized per-field facts with explicit verification source tracking."""

    __tablename__ = "case_facts"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    case_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cases.id", ondelete="CASCADE"), index=True
    )
    field_name: Mapped[str] = mapped_column(String(128), index=True)
    value_json: Mapped[dict] = mapped_column(JSONB, default=dict)
    verification_source: Mapped[str] = mapped_column(
        String(32), default="family_reported"
    )
    is_conflicting: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    case: Mapped["CaseORM"] = relationship(back_populates="facts")


class ConversationORM(Base):
    """Voice/chat conversation session linked to a case."""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    case_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cases.id", ondelete="CASCADE"), index=True
    )
    session_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )
    ended_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    case: Mapped["CaseORM"] = relationship(back_populates="conversations")
    messages: Mapped[list["ConversationMessageORM"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="ConversationMessageORM.turn_index",
    )


class ConversationMessageORM(Base):
    """Individual user/assistant turns within a conversation."""

    __tablename__ = "conversation_messages"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    conversation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    turn_index: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )

    conversation: Mapped["ConversationORM"] = relationship(back_populates="messages")


class KnowledgeRecordORM(Base):
    """Phase 3 structured government scheme / procedure knowledge record."""

    __tablename__ = "knowledge_records"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    scheme_or_procedure_name: Mapped[str] = mapped_column(String(255), index=True)
    department: Mapped[str] = mapped_column(String(255), default="")
    description: Mapped[str] = mapped_column(Text, default="")
    eligibility_conditions: Mapped[list] = mapped_column(JSONB, default=list)
    benefit_amount: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    required_documents: Mapped[list] = mapped_column(JSONB, default=list)
    application_procedure: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    responsible_authority: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    official_source_url: Mapped[str] = mapped_column(String(1024), unique=True, index=True)
    final_resolved_url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    go_or_document_reference: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    incident_categories: Mapped[list] = mapped_column(JSONB, default=list)
    beneficiary_categories: Mapped[list] = mapped_column(JSONB, default=list)
    publication_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    effective_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    expiry_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    supersession_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    superseded_by: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    last_verified_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    jurisdiction: Mapped[str] = mapped_column(String(32), default="UNKNOWN")
    verification_status: Mapped[str] = mapped_column(
        String(32), default="NEEDS_VERIFICATION", index=True
    )
    claims_json: Mapped[list] = mapped_column(JSONB, default=list)
    verified_rules_json: Mapped[list] = mapped_column(JSONB, default=list)
    source_version: Mapped[int] = mapped_column(Integer, default=1)
    update_history: Mapped[list] = mapped_column(JSONB, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    chunks: Mapped[list["KnowledgeChunkORM"]] = relationship(
        back_populates="record", cascade="all, delete-orphan"
    )


class KnowledgeChunkORM(Base):
    """Searchable extracted text chunks from official HTML pages and PDF GOs."""

    __tablename__ = "knowledge_chunks"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    knowledge_record_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("knowledge_records.id", ondelete="CASCADE"),
        index=True,
    )
    chunk_index: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    source_url: Mapped[str] = mapped_column(String(1024))
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )

    record: Mapped["KnowledgeRecordORM"] = relationship(back_populates="chunks")


class ActionPlanORM(Base):
    """Persisted personalized assistance action plan for a case."""

    __tablename__ = "action_plans"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    case_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cases.id", ondelete="CASCADE"), index=True
    )
    scheme_references_json: Mapped[list] = mapped_column(JSONB, default=list)
    verified_benefits_json: Mapped[list] = mapped_column(JSONB, default=list)
    eligibility_assessments_json: Mapped[list] = mapped_column(JSONB, default=list)
    document_checklists_json: Mapped[list] = mapped_column(JSONB, default=list)
    recommended_actions_json: Mapped[list] = mapped_column(JSONB, default=list)
    human_verification_requirements_json: Mapped[list] = mapped_column(JSONB, default=list)
    evidence_provenance_json: Mapped[list] = mapped_column(JSONB, default=list)
    next_recommended_action: Mapped[str] = mapped_column(Text, default="")
    responsible_authority: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    case: Mapped["CaseORM"] = relationship(back_populates="action_plans")
