"""
Phase 3 Research-Agent Tool Interface (Placeholder / Contract Only).
Phase 2 does NOT perform live government scheme research or return fabricated results.
These typed tool contracts allow the central LangGraph orchestrator to cleanly
request official verification in Phase 3.
"""
from typing import Literal, Optional
from langchain_core.tools import tool
from pydantic import BaseModel


class ResearchPendingResult(BaseModel):
    tool_name: str
    status: Literal["pending_phase_3_verification"] = "pending_phase_3_verification"
    message: str
    requested_params: dict


@tool
def request_scheme_research(
    incident_category: str,
    state: str = "Andhra Pradesh",
    district: Optional[str] = None,
) -> dict:
    """Request Phase 3 official government scheme research for a fisherman family case."""
    return ResearchPendingResult(
        tool_name="request_scheme_research",
        message="Official scheme research will be executed in Phase 3; do not invent scheme names or amounts.",
        requested_params={
            "incident_category": incident_category,
            "state": state,
            "district": district,
        },
    ).model_dump()


@tool
def request_procedure_research(
    procedure_type: str,
    district: Optional[str] = None,
) -> dict:
    """Request Phase 3 official administrative procedure research (e.g., death registration, legal heir)."""
    return ResearchPendingResult(
        tool_name="request_procedure_research",
        message="Official procedure verification will be executed in Phase 3; do not invent procedures.",
        requested_params={"procedure_type": procedure_type, "district": district},
    ).model_dump()


@tool
def request_eligibility_verification(case_id: str, scheme_name: str) -> dict:
    """Request Phase 3 deterministic eligibility verification against official rules."""
    return ResearchPendingResult(
        tool_name="request_eligibility_verification",
        message="Eligibility verification requires Phase 3 knowledge base rules.",
        requested_params={"case_id": case_id, "scheme_name": scheme_name},
    ).model_dump()


@tool
def request_document_requirements(scheme_or_procedure: str) -> dict:
    """Request Phase 3 verified document checklist for a scheme or administrative procedure."""
    return ResearchPendingResult(
        tool_name="request_document_requirements",
        message="Verified document checklist will be retrieved in Phase 3.",
        requested_params={"scheme_or_procedure": scheme_or_procedure},
    ).model_dump()


@tool
def request_local_office_verification(
    district: str,
    mandal: Optional[str] = None,
    department: str = "Fisheries Department",
) -> dict:
    """Request Phase 3 official directory lookup for local Fisheries / Revenue / Sachivalayam office."""
    return ResearchPendingResult(
        tool_name="request_local_office_verification",
        message="Local office and jurisdiction verification will be executed in Phase 3.",
        requested_params={
            "district": district,
            "mandal": mandal,
            "department": department,
        },
    ).model_dump()


PHASE_3_RESEARCH_TOOLS = [
    request_scheme_research,
    request_procedure_research,
    request_eligibility_verification,
    request_document_requirements,
    request_local_office_verification,
]
