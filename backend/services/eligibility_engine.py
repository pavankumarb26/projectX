from typing import Any, Optional

from backend.models.case import CaseStateData, VerificationSource
from backend.models.eligibility import (
    EligibilityAssessmentResult,
    EligibilityStatus,
    EvidenceAssessment,
    RuleCondition,
)
from backend.models.knowledge import (
    JurisdictionScope,
    KnowledgeRecordData,
    VerificationStatus,
)


def _get_case_field(
    case_state: CaseStateData, field_name: str
) -> tuple[Any, Optional[VerificationSource]]:
    """Retrieve a structured field value and its verification source from CaseStateData."""
    fact = case_state.known_facts.get(field_name)
    if fact is not None:
        return fact.value, fact.source

    if field_name == "incident_category":
        return case_state.incident_category.value, VerificationSource.FAMILY_REPORTED
    if field_name == "happened_at_sea":
        return case_state.happened_at_sea, VerificationSource.FAMILY_REPORTED
    if field_name == "death_confirmation_status":
        return case_state.death_confirmation_status.value, VerificationSource.FAMILY_REPORTED
    if field_name == "registration.is_registered":
        return case_state.registration.is_registered, case_state.registration.source
    if field_name == "documents_available":
        return case_state.documents_available, VerificationSource.FAMILY_REPORTED
    if field_name == "person_and_family.district":
        return case_state.person_and_family.district, VerificationSource.FAMILY_REPORTED
    return None, None


def _evaluate_condition(cond: RuleCondition, value: Any) -> Optional[bool]:
    """
    Evaluate a single RuleCondition.
    Returns True (pass), False (fail), or None (missing/unknown).
    """
    if value is None or value == "" or value == "unknown":
        return None

    if cond.operator == "is_true":
        return bool(value is True)
    if cond.operator == "eq":
        return bool(value == cond.expected_value)
    if cond.operator == "in":
        return bool(value in (cond.expected_value or []))
    if cond.operator == "not_empty":
        return bool(value)
    return None


class DeterministicEligibilityEngine:
    """
    Evaluates eligibility deterministically against verified official evidence
    and structured RuleConditions. Never fabricates eligibility or ignores
    unverified/conflicting facts.
    """

    def assess(
        self,
        case_state: CaseStateData,
        record: Optional[KnowledgeRecordData],
        evidence: Optional[EvidenceAssessment],
        rules: list[RuleCondition],
    ) -> EligibilityAssessmentResult:
        scheme_name = record.scheme_or_procedure_name if record else "Unknown Scheme"
        dept = record.department if record else ""

        if record is None or evidence is None or evidence.verification_status == VerificationStatus.UNAVAILABLE:
            return EligibilityAssessmentResult(
                scheme_or_procedure_name=scheme_name,
                department=dept,
                status=EligibilityStatus.UNCLEAR_HUMAN_VERIFICATION_REQUIRED,
                evidence_status=VerificationStatus.UNAVAILABLE,
                supporting_sources=[record.official_source_url] if record else [],
                explanation="Official scheme evidence is unavailable; cannot assess eligibility.",
            )

        sources = [evidence.official_source_url]
        unresolved_conflicts = {
            c.field_name for c in case_state.conflicting_information if not c.resolved
        }

        if evidence.verification_status in (
            VerificationStatus.CONFLICTING,
            VerificationStatus.OUTDATED,
        ):
            return EligibilityAssessmentResult(
                scheme_or_procedure_name=scheme_name,
                department=dept,
                status=EligibilityStatus.UNCLEAR_HUMAN_VERIFICATION_REQUIRED,
                evidence_status=evidence.verification_status,
                supporting_sources=sources,
                last_verified_date=evidence.last_verified_date,
                explanation="; ".join(evidence.issues) or "Official evidence is conflicting or outdated.",
            )

        if evidence.jurisdiction == JurisdictionScope.RESTRICTED_OTHER_STATE:
            return EligibilityAssessmentResult(
                scheme_or_procedure_name=scheme_name,
                department=dept,
                status=EligibilityStatus.NOT_ELIGIBLE,
                evidence_status=evidence.verification_status,
                supporting_sources=sources,
                last_verified_date=evidence.last_verified_date,
                explanation="Scheme jurisdiction is restricted to another state, not Andhra Pradesh.",
            )

        if not rules:
            return EligibilityAssessmentResult(
                scheme_or_procedure_name=scheme_name,
                department=dept,
                status=EligibilityStatus.UNCLEAR_HUMAN_VERIFICATION_REQUIRED,
                evidence_status=evidence.verification_status,
                supporting_sources=sources,
                last_verified_date=evidence.last_verified_date,
                explanation="No structured eligibility rules extracted from official record.",
            )

        matched: list[str] = []
        missing: list[str] = []
        unverified: list[str] = []
        conflicting: list[str] = []

        for cond in rules:
            if cond.field_name in unresolved_conflicts:
                conflicting.append(cond.field_name)
                continue

            val, src = _get_case_field(case_state, cond.field_name)
            passed = _evaluate_condition(cond, val)
            if passed is None:
                if cond.mandatory:
                    missing.append(cond.field_name)
            elif passed is False:
                if cond.mandatory:
                    if src == VerificationSource.OFFICIALLY_VERIFIED:
                        return EligibilityAssessmentResult(
                            scheme_or_procedure_name=scheme_name,
                            department=dept,
                            status=EligibilityStatus.NOT_ELIGIBLE,
                            evidence_status=evidence.verification_status,
                            supporting_sources=sources,
                            last_verified_date=evidence.last_verified_date,
                            matched_facts=matched,
                            explanation=f"Mandatory condition not met under verified info: {cond.label} ({cond.field_name}={val!r}).",
                        )
                    # FAMILY_REPORTED or DOCUMENT_EXTRACTED failed condition must not produce definitive NOT_ELIGIBLE
                    unverified.append(cond.field_name)
                    return EligibilityAssessmentResult(
                        scheme_or_procedure_name=scheme_name,
                        department=dept,
                        status=EligibilityStatus.UNCLEAR_HUMAN_VERIFICATION_REQUIRED,
                        evidence_status=evidence.verification_status,
                        supporting_sources=sources,
                        last_verified_date=evidence.last_verified_date,
                        matched_facts=matched,
                        unverified_facts=unverified,
                        explanation=(
                            f"Mandatory condition ({cond.label}) appears unmet based on {src.value if src else 'unverified'} info; "
                            "official verification required before rejection."
                        ),
                    )
            else:
                matched.append(cond.field_name)
                if src == VerificationSource.FAMILY_REPORTED:
                    unverified.append(cond.field_name)

        if conflicting:
            return EligibilityAssessmentResult(
                scheme_or_procedure_name=scheme_name,
                department=dept,
                status=EligibilityStatus.UNCLEAR_HUMAN_VERIFICATION_REQUIRED,
                evidence_status=evidence.verification_status,
                supporting_sources=sources,
                last_verified_date=evidence.last_verified_date,
                matched_facts=matched,
                conflicting_facts=conflicting,
                explanation=f"Unresolved conflicting case facts: {', '.join(conflicting)}.",
            )

        if missing:
            return EligibilityAssessmentResult(
                scheme_or_procedure_name=scheme_name,
                department=dept,
                status=EligibilityStatus.MORE_INFORMATION_REQUIRED,
                evidence_status=evidence.verification_status,
                supporting_sources=sources,
                last_verified_date=evidence.last_verified_date,
                matched_facts=matched,
                missing_facts=missing,
                unverified_facts=unverified,
                explanation=f"Missing required case facts: {', '.join(missing)}.",
            )

        # All mandatory rules passed. Check both evidence verification and fact verification:
        if (
            evidence.verification_status == VerificationStatus.VERIFIED
            and evidence.is_ap_applicable is True
            and not unverified
        ):
            return EligibilityAssessmentResult(
                scheme_or_procedure_name=scheme_name,
                department=dept,
                status=EligibilityStatus.ELIGIBLE_BASED_ON_VERIFIED_INFO,
                evidence_status=evidence.verification_status,
                supporting_sources=sources,
                last_verified_date=evidence.last_verified_date,
                matched_facts=matched,
                explanation="All mandatory rules passed with officially verified evidence and facts.",
            )

        return EligibilityAssessmentResult(
            scheme_or_procedure_name=scheme_name,
            department=dept,
            status=EligibilityStatus.POTENTIALLY_ELIGIBLE,
            evidence_status=evidence.verification_status,
            supporting_sources=sources,
            last_verified_date=evidence.last_verified_date,
            matched_facts=matched,
            unverified_facts=unverified,
            explanation=(
                "Potentially eligible based on family-reported information or unverified evidence; "
                "official verification still required."
            ),
        )
