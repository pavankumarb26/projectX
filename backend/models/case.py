from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class IncidentCategory(str, Enum):
    FISHERMAN_DEATH = "fisherman_death"
    MISSING_AT_SEA = "missing_at_sea"
    FISHING_ACCIDENT_INJURY = "fishing_accident_injury"
    PERMANENT_DISABILITY = "permanent_disability"
    BOAT_DAMAGE_LIVELIHOOD_LOSS = "boat_damage_livelihood_loss"
    OTHER_WELFARE_ENQUIRY = "other_welfare_enquiry"
    UNKNOWN = "unknown"


class UrgencyLevel(str, Enum):
    EMERGENCY = "emergency"
    HIGH = "high"
    NORMAL = "normal"


class CaseStatus(str, Enum):
    INTAKE_IN_PROGRESS = "intake_in_progress"
    EMERGENCY_GUIDANCE_GIVEN = "emergency_guidance_given"
    READY_FOR_RESEARCH = "ready_for_research"
    AWAITING_DOCUMENTS = "awaiting_documents"
    CLOSED = "closed"


class VerificationSource(str, Enum):
    FAMILY_REPORTED = "family_reported"
    DOCUMENT_EXTRACTED = "document_extracted"
    OFFICIALLY_VERIFIED = "officially_verified"


class DeathConfirmationStatus(str, Enum):
    NOT_APPLICABLE = "not_applicable"
    CONFIRMED = "confirmed"
    UNCONFIRMED = "unconfirmed"
    MISSING_PRESUMED_ALIVE = "missing_presumed_alive"
    BODY_RECOVERED = "body_recovered"
    BODY_NOT_RECOVERED = "body_not_recovered"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class FactRecord(BaseModel):
    field_name: str
    value: Any
    source: VerificationSource = VerificationSource.FAMILY_REPORTED
    confidence: Literal["high", "medium", "low"] = "medium"
    updated_at: str = Field(default_factory=utc_now_iso)
    notes: str = ""


class ConflictRecord(BaseModel):
    field_name: str
    previous_value: Any
    new_value: Any
    source: VerificationSource = VerificationSource.FAMILY_REPORTED
    detected_at: str = Field(default_factory=utc_now_iso)
    resolved: bool = False


class PersonAndFamilyDetails(BaseModel):
    caller_name: Optional[str] = None
    caller_relation: Optional[str] = None
    affected_person_name: Optional[str] = None
    affected_person_age: Optional[int] = None
    dependents_count: Optional[int] = None
    phone: Optional[str] = None
    village: Optional[str] = None
    mandal: Optional[str] = None
    district: Optional[str] = None


class FishermanRegistrationDetails(BaseModel):
    is_registered: Optional[bool | Literal["unknown"]] = None
    registration_number: Optional[str] = None
    society_or_association: Optional[str] = None
    boat_registration_number: Optional[str] = None
    source: VerificationSource = VerificationSource.FAMILY_REPORTED


class CaseStateData(BaseModel):
    case_id: str
    incident_category: IncidentCategory = IncidentCategory.UNKNOWN
    urgency: UrgencyLevel = UrgencyLevel.NORMAL
    case_status: CaseStatus = CaseStatus.INTAKE_IN_PROGRESS

    person_and_family: PersonAndFamilyDetails = Field(
        default_factory=PersonAndFamilyDetails
    )
    registration: FishermanRegistrationDetails = Field(
        default_factory=FishermanRegistrationDetails
    )

    incident_date: Optional[str] = None
    incident_location: Optional[str] = None
    happened_at_sea: Optional[bool] = None
    incident_circumstances: Optional[str] = None
    death_confirmation_status: DeathConfirmationStatus = (
        DeathConfirmationStatus.NOT_APPLICABLE
    )
    authorities_notified: Optional[bool] = None

    documents_available: list[str] = Field(default_factory=list)
    assistance_requirements: list[str] = Field(default_factory=list)

    known_facts: dict[str, FactRecord] = Field(default_factory=dict)
    missing_information: list[str] = Field(default_factory=list)
    conflicting_information: list[ConflictRecord] = Field(default_factory=list)

    next_question_key: Optional[str] = None
    next_question_reason: Optional[str] = None
    emergency_guidance_provided: bool = False
    research_references: list[dict[str, Any]] = Field(default_factory=list)
