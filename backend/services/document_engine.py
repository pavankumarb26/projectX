from typing import Optional

from backend.models.case import CaseStateData
from backend.models.eligibility import (
    DocumentChecklistResult,
    DocumentRequirementItem,
    EvidenceAssessment,
)
from backend.models.knowledge import ClaimEvidence, KnowledgeRecordData, VerificationStatus


def _find_matching_doc_claim(
    doc_name: str,
    doc_claims: list[ClaimEvidence],
) -> Optional[ClaimEvidence]:
    """Match an individual document name to its own required_documents ClaimEvidence."""
    target = doc_name.strip().lower()
    if not target:
        return None

    for cl in doc_claims:
        val = cl.claim_value
        if isinstance(val, str):
            if val.strip().lower() == target:
                return cl
        elif isinstance(val, list):
            if any(isinstance(v, str) and v.strip().lower() == target for v in val):
                return cl
    return None


class DocumentRequirementEngine:
    """
    Produces document checklists strictly from retrieved official KnowledgeRecordData
    and verifies EACH document requirement independently against its own ClaimEvidence.
    Never exposes an unverified document as officially verified or mandatory.
    """

    def build_checklist(
        self,
        case_state: CaseStateData,
        record: Optional[KnowledgeRecordData],
        evidence: Optional[EvidenceAssessment],
    ) -> DocumentChecklistResult:
        if (
            record is None
            or evidence is None
            or evidence.verification_status == VerificationStatus.UNAVAILABLE
            or not record.required_documents
        ):
            return DocumentChecklistResult(
                scheme_or_procedure_name=(
                    record.scheme_or_procedure_name if record else "Unknown Scheme"
                ),
                items=[],
                evidence_status=(
                    evidence.verification_status
                    if evidence
                    else VerificationStatus.UNAVAILABLE
                ),
                supporting_sources=[record.official_source_url] if record else [],
                note="No verified official document list available; cannot invent document requirements.",
            )

        doc_claims = [
            c for c in evidence.claim_assessments if c.claim_type == "required_documents"
        ]
        available_norm = {d.strip().lower() for d in case_state.documents_available}
        items: list[DocumentRequirementItem] = []

        for raw_doc in record.required_documents:
            doc_str = raw_doc.strip()
            if not doc_str:
                continue

            matched_claim = _find_matching_doc_claim(doc_str, doc_claims)
            if evidence.verification_status in (
                VerificationStatus.OUTDATED,
                VerificationStatus.CONFLICTING,
            ):
                item_status = evidence.verification_status
            else:
                if matched_claim is None:
                    item_status = VerificationStatus.NEEDS_VERIFICATION
                elif matched_claim.verification_status in (
                    VerificationStatus.VERIFIED,
                    VerificationStatus.CONFLICTING,
                    VerificationStatus.OUTDATED,
                ):
                    item_status = matched_claim.verification_status
                else:
                    item_status = VerificationStatus.NEEDS_VERIFICATION

            is_conditional = any(
                marker in doc_str.lower()
                for marker in ("if applicable", "conditional", "optional", "where applicable")
            )
            # Never expose unverified documents as confirmed mandatory official requirements
            if item_status != VerificationStatus.VERIFIED:
                level = "conditional"
                cond_note = "Requires official confirmation (not yet verified)."
            elif is_conditional:
                level = "conditional"
                cond_note = "Conditional on case circumstances."
            else:
                level = "mandatory"
                cond_note = ""

            doc_low = doc_str.lower()
            has_doc = any(avail in doc_low or doc_low in avail for avail in available_norm)

            purpose = (
                matched_claim.supporting_excerpt
                if matched_claim is not None
                and item_status == VerificationStatus.VERIFIED
                and matched_claim.supporting_excerpt
                else "Needs official confirmation for why and when this document is required."
            )

            items.append(
                DocumentRequirementItem(
                    document_name=doc_str,
                    requirement_level=level,  # type: ignore[arg-type]
                    condition_note=cond_note,
                    purpose_explanation=purpose,
                    family_status="available" if has_doc else "missing",
                    supporting_source_url=record.official_source_url,
                    evidence_status=item_status,
                    supporting_claim_id=matched_claim.claim_id if matched_claim else None,
                )
            )

        statuses = {i.evidence_status for i in items}
        if VerificationStatus.OUTDATED in statuses:
            overall_status = VerificationStatus.OUTDATED
            note = "Supporting official document is outdated/superseded; verify current requirements."
        elif VerificationStatus.CONFLICTING in statuses:
            overall_status = VerificationStatus.CONFLICTING
            note = "Official sources conflict on requirements; human verification required."
        elif items and statuses == {VerificationStatus.VERIFIED}:
            overall_status = VerificationStatus.VERIFIED
            note = ""
        else:
            overall_status = VerificationStatus.NEEDS_VERIFICATION
            note = "Some or all document requirements lack verified claim evidence and require official confirmation."

        return DocumentChecklistResult(
            scheme_or_procedure_name=record.scheme_or_procedure_name,
            items=items,
            evidence_status=overall_status,
            supporting_sources=[record.official_source_url],
            note=note,
        )
