from typing import Optional

from backend.models.case import CaseStateData, VerificationSource
from backend.models.eligibility import (
    AssistanceActionPlan,
    DocumentChecklistResult,
    EligibilityAssessmentResult,
    EligibilityStatus,
    EvidenceAssessment,
    SchemeCaseAnalysis,
)
from backend.models.knowledge import KnowledgeRecordData, VerificationStatus


class ActionPlanBuilder:
    """
    Produces a deterministic, evidence-grounded SchemeCaseAnalysis per scheme
    and an overall AssistanceActionPlan from verified research + case memory.
    Never exposes unverified offices, deadlines, amounts, or procedures as official.
    """

    def build(
        self,
        case_state: CaseStateData,
        records: list[KnowledgeRecordData],
        assessments: list[EvidenceAssessment],
        eligibility_results: list[EligibilityAssessmentResult],
        document_checklists: list[DocumentChecklistResult],
    ) -> AssistanceActionPlan:
        rec_by_id = {r.id: r for r in records}
        elig_by_name = {e.scheme_or_procedure_name: e for e in eligibility_results}

        applicable_schemes: list[SchemeCaseAnalysis] = []
        missing_info: list[str] = []
        prep_steps: list[str] = []
        verified_benefits: list[str] = []
        human_reqs: list[str] = []
        verified_authority: Optional[str] = None

        # Identify family-reported vs document-extracted facts in case memory
        family_only_global: list[str] = []
        doc_verify_global: list[str] = []
        for fname, fobj in case_state.known_facts.items():
            if fobj.source == VerificationSource.FAMILY_REPORTED:
                family_only_global.append(fname)
                doc_verify_global.append(fname)
            elif fobj.source == VerificationSource.DOCUMENT_EXTRACTED:
                doc_verify_global.append(fname)

        for assess in assessments:
            rec = rec_by_id.get(assess.record_id)
            elig = elig_by_name.get(assess.scheme_or_procedure_name)
            elig_status = (
                elig.status
                if elig is not None
                else EligibilityStatus.UNCLEAR_HUMAN_VERIFICATION_REQUIRED
            )

            matched = list(elig.matched_facts) if elig else []
            missing = list(elig.missing_facts) if elig else []
            unverified = list(elig.unverified_facts) if elig else []
            conflicting = list(elig.conflicting_facts) if elig else []

            failed_verified: list[str] = []
            if elig_status == EligibilityStatus.NOT_ELIGIBLE and elig and elig.explanation:
                failed_verified.append(elig.explanation)

            needs_human = (
                assess.verification_status != VerificationStatus.VERIFIED
                or elig_status
                in (
                    EligibilityStatus.UNCLEAR_HUMAN_VERIFICATION_REQUIRED,
                    EligibilityStatus.MORE_INFORMATION_REQUIRED,
                )
                or bool(unverified)
                or bool(conflicting)
            )

            applicable_schemes.append(
                SchemeCaseAnalysis(
                    scheme_or_procedure_name=assess.scheme_or_procedure_name,
                    department=rec.department if rec else "",
                    official_source_url=assess.official_source_url,
                    go_or_document_reference=rec.go_or_document_reference if rec else None,
                    eligibility_status=elig_status,
                    evidence_status=assess.verification_status,
                    matched_verified_facts=matched,
                    failed_verified_facts=failed_verified,
                    missing_facts=missing,
                    family_reported_only_facts=list(family_only_global),
                    needs_document_verification_facts=list(doc_verify_global),
                    conflicting_facts=conflicting,
                    human_verification_required=needs_human,
                    explanation=elig.explanation if elig else "Official verification required.",
                )
            )

            for m in missing:
                if m not in missing_info:
                    missing_info.append(m)

            if assess.verification_status != VerificationStatus.VERIFIED:
                human_reqs.append(
                    f"{assess.scheme_or_procedure_name}: source status is {assess.verification_status.value}."
                )
            elif needs_human:
                human_reqs.append(
                    f"{assess.scheme_or_procedure_name}: human/official verification required before confirming eligibility."
                )

            # Extract ONLY individually VERIFIED claims for steps, authority, benefit amounts
            for cl in assess.claim_assessments:
                if cl.verification_status != VerificationStatus.VERIFIED:
                    continue
                if cl.claim_type == "application_procedure":
                    val = str(cl.claim_value).strip()
                    if val and val not in prep_steps:
                        prep_steps.append(val)
                elif cl.claim_type == "responsible_authority" and verified_authority is None:
                    val = str(cl.claim_value).strip()
                    if val:
                        verified_authority = val
                elif cl.claim_type == "benefit_amount":
                    val = str(cl.claim_value).strip()
                    if val and val not in verified_benefits:
                        verified_benefits.append(val)

        if not assessments:
            human_reqs.append(
                "No verified official scheme records found; human caseworker verification required."
            )

        if case_state.next_question_key:
            next_action = f"Collect missing intake detail: {case_state.next_question_key}"
        elif missing_info:
            next_action = f"Collect missing eligibility facts: {', '.join(missing_info)}"
        elif human_reqs:
            next_action = "Route case for human/official verification before confirming benefits."
        elif prep_steps:
            next_action = prep_steps[0]
        else:
            next_action = "Review verified checklist and proceed with official verification."

        return AssistanceActionPlan(
            case_id=case_state.case_id,
            applicable_schemes=applicable_schemes,
            missing_information=missing_info,
            verified_document_checklist=document_checklists,
            application_preparation_steps=prep_steps,
            responsible_authority=verified_authority,
            verified_benefit_amounts=verified_benefits,
            next_recommended_action=next_action,
            human_verification_requirements=human_reqs,
        )
