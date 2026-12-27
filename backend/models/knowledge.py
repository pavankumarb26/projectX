from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class VerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    NEEDS_VERIFICATION = "NEEDS_VERIFICATION"
    CONFLICTING = "CONFLICTING"
    OUTDATED = "OUTDATED"
    UNAVAILABLE = "UNAVAILABLE"


class JurisdictionScope(str, Enum):
    NATIONAL_PAN_INDIA = "NATIONAL_PAN_INDIA"
    ANDHRA_PRADESH_SPECIFIC = "ANDHRA_PRADESH_SPECIFIC"
    RESTRICTED_OTHER_STATE = "RESTRICTED_OTHER_STATE"
    UNKNOWN = "UNKNOWN"


ClaimType = Literal[
    "benefit_amount",
    "eligibility_conditions",
    "required_documents",
    "application_procedure",
    "responsible_authority",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ClaimEvidence(BaseModel):
    claim_id: str
    claim_type: ClaimType
    claim_value: Any
    chunk_id: Optional[str] = None
    supporting_excerpt: str = ""
    official_source_url: str
    verification_status: VerificationStatus = VerificationStatus.NEEDS_VERIFICATION
    jurisdiction: JurisdictionScope = JurisdictionScope.UNKNOWN
    verified_at: Optional[str] = None
    reviewed_by: Optional[str] = None
    review_notes: Optional[str] = None


class KnowledgeRecordData(BaseModel):
    id: str
    scheme_or_procedure_name: str
    department: str = ""
    description: str = ""
    eligibility_conditions: list[str] = Field(default_factory=list)
    benefit_amount: Optional[str] = None
    required_documents: list[str] = Field(default_factory=list)
    application_procedure: Optional[str] = None
    responsible_authority: Optional[str] = None
    official_source_url: str
    final_resolved_url: Optional[str] = None
    go_or_document_reference: Optional[str] = None
    incident_categories: list[str] = Field(default_factory=list)
    beneficiary_categories: list[str] = Field(default_factory=list)
    publication_date: Optional[str] = None
    effective_date: Optional[str] = None
    expiry_date: Optional[str] = None
    supersession_date: Optional[str] = None
    superseded_by: Optional[str] = None
    last_verified_date: Optional[str] = None
    jurisdiction: JurisdictionScope = JurisdictionScope.UNKNOWN
    verification_status: VerificationStatus = VerificationStatus.NEEDS_VERIFICATION
    claims: list[ClaimEvidence] = Field(default_factory=list)
    verified_rules_sets: list[dict[str, Any]] = Field(default_factory=list)
    source_version: int = 1
    update_history: list[dict[str, Any]] = Field(default_factory=list)


class KnowledgeChunkData(BaseModel):
    id: str
    knowledge_record_id: str
    chunk_index: int
    content: str
    source_url: str
    content_hash: str


class SearchDiscoveryResult(BaseModel):
    title: str
    url: str
    snippet: str
    authority_score: float = 0.0
    is_official_domain: bool = False
    verification_status: Literal[VerificationStatus.NEEDS_VERIFICATION] = (
        VerificationStatus.NEEDS_VERIFICATION
    )


class IngestionResult(BaseModel):
    url: str
    final_url: Optional[str] = None
    content_type: Literal["html", "pdf", "unknown"] = "unknown"
    title: str = ""
    extracted_chars: int = 0
    chunks_stored: int = 0
    content_hash: str = ""
    deduplicated: bool = False
    verification_status: VerificationStatus = VerificationStatus.NEEDS_VERIFICATION
    error: Optional[str] = None
