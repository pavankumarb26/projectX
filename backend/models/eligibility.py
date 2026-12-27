from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

from backend.models.knowledge import ClaimEvidence, JurisdictionScope, VerificationStatus


class EligibilityStatus(str, Enum):
    ELIGIBLE_BASED_ON_VERIFIED_INFO = "Eligible based on currently verified information"
    POTENTIALLY_ELIGIBLE = "Potentially eligible"
    MORE_INFORMATION_REQUIRED = "More information required"
    NOT_ELIGIBLE = "Not eligible under the known rules"
    UNCLEAR_HUMAN_VERIFICATION_REQUIRED = "Unclear; human verification required"


class EvidenceAssessment(BaseModel):
    record_id: str
    scheme_or_procedure_name: str
    official_source_url: str
    verification_status: VerificationStatus
    authority_score: float = 0.0
    is_official_domain: bool = False
    jurisdiction: JurisdictionScope = JurisdictionScope.UNKNOWN
    is_ap_applicable: Optional[bool] = None
    last_verified_date: Optional[str] = None
    effective_date: Optional[str] = None
    expiry_date: Optional[str] = None
    supersession_date: Optional[str] = None
    superseded_by: Optional[str] = None
    claim_assessments: list[ClaimEvidence] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


class RuleCondition(BaseModel):
    """Deterministic eligibility rule condition evaluated against CaseStateData."""

    field_name: str
    operator: Literal["eq", "in", "is_true", "not_empty"]
    expected_value: Any = None
    label: str
    mandatory: bool = True


class EligibilityAssessmentResult(BaseModel):
    scheme_or_procedure_name: str
    department: str = ""
    status: EligibilityStatus
    evidence_status: VerificationStatus
    supporting_sources: list[str] = Field(default_factory=list)
    last_verified_date: Optional[str] = None
    matched_facts: list[str] = Field(default_factory=list)
    missing_facts: list[str] = Field(default_factory=list)
    unverified_facts: list[str] = Field(default_factory=list)
    conflicting_facts: list[str] = Field(default_factory=list)
    explanation: str = ""


class DocumentRequirementItem(BaseModel):
    document_name: str
    requirement_level: Literal["mandatory", "conditional"] = "mandatory"
    condition_note: str = ""
    purpose_explanation: str = ""
    family_status: Literal["available", "missing", "unverified"] = "missing"
    supporting_source_url: str
    evidence_status: VerificationStatus
    supporting_claim_id: Optional[str] = None


class DocumentChecklistResult(BaseModel):
    scheme_or_procedure_name: str
    items: list[DocumentRequirementItem] = Field(default_factory=list)
    evidence_status: VerificationStatus
    supporting_sources: list[str] = Field(default_factory=list)
    note: str = ""


class VerifiedRuleSet(BaseModel):
    """Human-reviewed, evidence-backed structured eligibility rule set for a scheme."""

    rule_set_id: str
    record_id: str
    scheme_or_procedure_name: str
    incident_categories: list[str] = Field(default_factory=list)
    beneficiary_categories: list[str] = Field(default_factory=list)
    jurisdiction: JurisdictionScope = JurisdictionScope.UNKNOWN
    effective_date: Optional[str] = None
    expiry_date: Optional[str] = None
    superseded_by: Optional[str] = None
    supporting_claim_id: str
    supporting_excerpt: str
    official_source_url: str
    rules: list[RuleCondition] = Field(default_factory=list)
    verification_status: VerificationStatus = VerificationStatus.NEEDS_VERIFICATION
    approved_by: Optional[str] = None
    approved_at: Optional[str] = None
    review_notes: Optional[str] = None


class SchemeCaseAnalysis(BaseModel):
    """Per-scheme personalized case analysis grounded in verified rules & case memory."""

    scheme_or_procedure_name: str
    department: str = ""
    official_source_url: str
    go_or_document_reference: Optional[str] = None
    eligibility_status: EligibilityStatus
    evidence_status: VerificationStatus
    matched_verified_facts: list[str] = Field(default_factory=list)
    failed_verified_facts: list[str] = Field(default_factory=list)
    missing_facts: list[str] = Field(default_factory=list)
    family_reported_only_facts: list[str] = Field(default_factory=list)
    needs_document_verification_facts: list[str] = Field(default_factory=list)
    conflicting_facts: list[str] = Field(default_factory=list)
    human_verification_required: bool = True
    explanation: str = ""


class AssistanceActionPlan(BaseModel):
    """Structured action plan produced from verified research and case state."""

    case_id: str
    applicable_schemes: list[SchemeCaseAnalysis] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    verified_document_checklist: list[DocumentChecklistResult] = Field(default_factory=list)
    application_preparation_steps: list[str] = Field(default_factory=list)
    responsible_authority: Optional[str] = None
    verified_benefit_amounts: list[str] = Field(default_factory=list)
    next_recommended_action: str = ""
    human_verification_requirements: list[str] = Field(default_factory=list)
