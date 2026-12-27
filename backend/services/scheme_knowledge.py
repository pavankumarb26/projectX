import uuid
from typing import Any, Callable, Optional

from backend.models.case import CaseStateData
from backend.models.eligibility import RuleCondition, VerifiedRuleSet
from backend.models.knowledge import (
    ClaimEvidence,
    JurisdictionScope,
    KnowledgeChunkData,
    KnowledgeRecordData,
    VerificationStatus,
    utc_now_iso,
)
from backend.services.evidence_verifier import EvidenceVerifier


DraftExtractorFn = Callable[[str], list[dict[str, Any]]]


class SafeSchemeExtractor:
    """
    Extracts structured draft claims from official chunks without ever
    auto-verifying them or creating trusted RuleConditions.
    Never silently overwrites existing VERIFIED claims.
    """

    def extract_draft_claims(
        self,
        record: KnowledgeRecordData,
        chunks: list[KnowledgeChunkData],
        extractor_fn: Optional[DraftExtractorFn] = None,
    ) -> KnowledgeRecordData:
        if not chunks or extractor_fn is None:
            return record

        existing_claims = list(record.claims)
        verified_by_type: dict[str, list[ClaimEvidence]] = {}
        for cl in existing_claims:
            if cl.verification_status == VerificationStatus.VERIFIED:
                verified_by_type.setdefault(cl.claim_type, []).append(cl)

        new_claims: list[ClaimEvidence] = []
        for ch in chunks:
            raw_items = extractor_fn(ch.content) or []
            for item in raw_items:
                ctype = item.get("claim_type")
                cval = item.get("claim_value")
                excerpt = str(item.get("supporting_excerpt") or ch.content[:240]).strip()
                if not ctype or cval is None or not excerpt:
                    continue

                status = VerificationStatus.NEEDS_VERIFICATION
                # Never overwrite verified claims; flag disagreement as CONFLICTING
                prior_verified = verified_by_type.get(ctype, [])
                if prior_verified and all(
                    str(p.claim_value).strip().lower() != str(cval).strip().lower()
                    for p in prior_verified
                ):
                    status = VerificationStatus.CONFLICTING

                new_claims.append(
                    ClaimEvidence(
                        claim_id=str(item.get("claim_id") or f"draft-{uuid.uuid4().hex[:8]}"),
                        claim_type=ctype,
                        claim_value=cval,
                        chunk_id=ch.id,
                        supporting_excerpt=excerpt,
                        official_source_url=record.official_source_url,
                        verification_status=status,
                        jurisdiction=record.jurisdiction,
                        verified_at=None,
                    )
                )

        if not new_claims:
            return record

        history = list(record.update_history)
        history.append(
            {
                "action": "safe_draft_extraction",
                "timestamp": utc_now_iso(),
                "draft_claims_added": len(new_claims),
            }
        )
        return record.model_copy(
            update={
                "claims": existing_claims + new_claims,
                "update_history": history,
            }
        )


class HumanReviewService:
    """
    Human-in-the-loop review and approval for extracted claims and structured
    RuleCondition sets.
    """

    def __init__(self, verifier: Optional[EvidenceVerifier] = None) -> None:
        self._verifier = verifier or EvidenceVerifier()

    def approve_claim(
        self,
        record: KnowledgeRecordData,
        claim_id: str,
        reviewer_id: str,
        notes: str = "",
    ) -> KnowledgeRecordData:
        if not reviewer_id.strip():
            raise ValueError("reviewer_id is required to approve a claim.")

        now = utc_now_iso()
        updated_claims: list[ClaimEvidence] = []
        found = False

        for cl in record.claims:
            if cl.claim_id != claim_id:
                updated_claims.append(cl)
                continue

            found = True
            if not cl.chunk_id or not cl.supporting_excerpt.strip():
                raise ValueError(
                    "Cannot approve claim without supporting chunk_id and supporting_excerpt."
                )
            candidate = cl.model_copy(
                update={
                    "verification_status": VerificationStatus.VERIFIED,
                    "verified_at": now,
                    "reviewed_by": reviewer_id.strip(),
                    "review_notes": notes or None,
                }
            )
            # Re-check deterministic excerpt & freshness rules before promoting
            temp_record = record.model_copy(
                update={
                    "claims": [candidate],
                    "last_verified_date": record.last_verified_date or now[:10],
                }
            )
            assessment = self._verifier.verify_records([temp_record])[0]
            if (
                not assessment.claim_assessments
                or assessment.claim_assessments[0].verification_status
                != VerificationStatus.VERIFIED
            ):
                raise ValueError(
                    "Supporting excerpt or source status failed deterministic verification."
                )
            updated_claims.append(candidate)

        if not found:
            raise ValueError(f"Claim '{claim_id}' not found on record '{record.id}'.")

        history = list(record.update_history)
        history.append(
            {
                "action": "human_approve_claim",
                "claim_id": claim_id,
                "reviewer_id": reviewer_id.strip(),
                "timestamp": now,
                "notes": notes,
            }
        )
        return record.model_copy(
            update={
                "claims": updated_claims,
                "last_verified_date": record.last_verified_date or now[:10],
                "update_history": history,
            }
        )

    def approve_rule_set(
        self,
        record: KnowledgeRecordData,
        rules: list[RuleCondition],
        incident_categories: list[str],
        beneficiary_categories: list[str],
        supporting_claim_id: str,
        reviewer_id: str,
        notes: str = "",
        rule_set_id: Optional[str] = None,
    ) -> tuple[KnowledgeRecordData, VerifiedRuleSet]:
        if not reviewer_id.strip():
            raise ValueError("reviewer_id is required to approve eligibility rules.")
        if not rules:
            raise ValueError("At least one RuleCondition is required.")

        supporting_claim = next(
            (c for c in record.claims if c.claim_id == supporting_claim_id), None
        )
        if (
            supporting_claim is None
            or supporting_claim.verification_status != VerificationStatus.VERIFIED
        ):
            raise ValueError(
                "Rules can only be approved when linked to a VERIFIED supporting claim."
            )

        assessment = self._verifier.verify_records([record])[0]
        if assessment.verification_status == VerificationStatus.OUTDATED:
            raise ValueError("Cannot approve rules for an expired or superseded record.")
        if assessment.is_ap_applicable is False:
            raise ValueError(
                "Cannot approve AP eligibility rules for a record restricted to another state."
            )

        now = utc_now_iso()
        rule_set = VerifiedRuleSet(
            rule_set_id=rule_set_id or f"ruleset-{uuid.uuid4().hex[:8]}",
            record_id=record.id,
            scheme_or_procedure_name=record.scheme_or_procedure_name,
            incident_categories=list(incident_categories),
            beneficiary_categories=list(beneficiary_categories),
            jurisdiction=record.jurisdiction,
            effective_date=record.effective_date,
            expiry_date=record.expiry_date,
            superseded_by=record.superseded_by,
            supporting_claim_id=supporting_claim.claim_id,
            supporting_excerpt=supporting_claim.supporting_excerpt,
            official_source_url=record.official_source_url,
            rules=list(rules),
            verification_status=VerificationStatus.VERIFIED,
            approved_by=reviewer_id.strip(),
            approved_at=now,
            review_notes=notes or None,
        )

        existing_sets = [
            s
            for s in record.verified_rules_sets
            if s.get("rule_set_id") != rule_set.rule_set_id
        ]
        existing_sets.append(rule_set.model_dump(mode="json"))

        history = list(record.update_history)
        history.append(
            {
                "action": "human_approve_rule_set",
                "rule_set_id": rule_set.rule_set_id,
                "supporting_claim_id": supporting_claim_id,
                "reviewer_id": reviewer_id.strip(),
                "timestamp": now,
                "notes": notes,
            }
        )
        updated_record = record.model_copy(
            update={
                "incident_categories": list(
                    dict.fromkeys(list(record.incident_categories) + list(incident_categories))
                ),
                "beneficiary_categories": list(
                    dict.fromkeys(
                        list(record.beneficiary_categories) + list(beneficiary_categories)
                    )
                ),
                "verified_rules_sets": existing_sets,
                "update_history": history,
            }
        )
        return updated_record, rule_set

    def reject_claim(
        self,
        record: KnowledgeRecordData,
        claim_id: str,
        reviewer_id: str,
        notes: str = "",
        mark_outdated: bool = False,
    ) -> KnowledgeRecordData:
        if not reviewer_id.strip():
            raise ValueError("reviewer_id is required to reject a claim.")
        now = utc_now_iso()
        target_status = (
            VerificationStatus.OUTDATED
            if mark_outdated
            else VerificationStatus.NEEDS_VERIFICATION
        )
        updated_claims: list[ClaimEvidence] = []
        found = False
        for cl in record.claims:
            if cl.claim_id != claim_id:
                updated_claims.append(cl)
                continue
            found = True
            updated_claims.append(
                cl.model_copy(
                    update={
                        "verification_status": target_status,
                        "verified_at": None,
                        "reviewed_by": reviewer_id.strip(),
                        "review_notes": notes or "Rejected by human reviewer",
                    }
                )
            )
        if not found:
            raise ValueError(f"Claim '{claim_id}' not found on record '{record.id}'.")

        history = list(record.update_history)
        history.append(
            {
                "action": "human_reject_claim",
                "claim_id": claim_id,
                "reviewer_id": reviewer_id.strip(),
                "timestamp": now,
                "notes": notes,
            }
        )
        return record.model_copy(update={"claims": updated_claims, "update_history": history})

    def reject_rule_set(
        self,
        record: KnowledgeRecordData,
        rule_set_id: str,
        reviewer_id: str,
        notes: str = "",
    ) -> KnowledgeRecordData:
        if not reviewer_id.strip():
            raise ValueError("reviewer_id is required to reject a rule set.")
        now = utc_now_iso()
        updated_sets: list[dict[str, Any]] = []
        found = False
        for rs in record.verified_rules_sets:
            if rs.get("rule_set_id") == rule_set_id:
                found = True
                rs_copy = dict(rs)
                rs_copy["verification_status"] = VerificationStatus.NEEDS_VERIFICATION.value
                rs_copy["review_notes"] = notes or "Rejected by human reviewer"
                rs_copy["rejected_by"] = reviewer_id.strip()
                rs_copy["rejected_at"] = now
                updated_sets.append(rs_copy)
            else:
                updated_sets.append(rs)
        if not found:
            raise ValueError(f"RuleSet '{rule_set_id}' not found on record '{record.id}'.")

        history = list(record.update_history)
        history.append(
            {
                "action": "human_reject_rule_set",
                "rule_set_id": rule_set_id,
                "reviewer_id": reviewer_id.strip(),
                "timestamp": now,
                "notes": notes,
            }
        )
        return record.model_copy(
            update={"verified_rules_sets": updated_sets, "update_history": history}
        )


def build_verified_rules_provider(
    case_state: CaseStateData,
    verifier: Optional[EvidenceVerifier] = None,
) -> Callable[[KnowledgeRecordData], list[RuleCondition]]:
    """
    Create a rules_provider for DeterministicEligibilityEngine that ONLY returns
    human-approved VerifiedRuleSet conditions matching case jurisdiction,
    incident category, and non-outdated official evidence.
    """
    ev_verifier = verifier or EvidenceVerifier()

    def _provider(record: KnowledgeRecordData) -> list[RuleCondition]:
        assessment = ev_verifier.verify_records([record])[0]
        if assessment.verification_status != VerificationStatus.VERIFIED:
            return []
        if assessment.is_ap_applicable is False:
            return []

        applicable_rules: list[RuleCondition] = []
        for raw_set in record.verified_rules_sets:
            try:
                rset = VerifiedRuleSet.model_validate(raw_set)
            except Exception:
                continue

            if rset.verification_status != VerificationStatus.VERIFIED or not rset.approved_by:
                continue
            if rset.jurisdiction == JurisdictionScope.RESTRICTED_OTHER_STATE:
                continue
            if (
                rset.incident_categories
                and case_state.incident_category.value not in rset.incident_categories
            ):
                continue

            applicable_rules.extend(rset.rules)

        return applicable_rules

    return _provider
