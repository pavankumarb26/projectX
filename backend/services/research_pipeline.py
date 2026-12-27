import logging
import time
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

from backend.models.case import CaseStateData, IncidentCategory, UrgencyLevel
from backend.models.eligibility import (
    AssistanceActionPlan,
    DocumentChecklistResult,
    EligibilityAssessmentResult,
    EligibilityStatus,
    EvidenceAssessment,
    RuleCondition,
)
from backend.models.knowledge import KnowledgeRecordData, VerificationStatus
from backend.services.action_plan import ActionPlanBuilder
from backend.services.document_engine import DocumentRequirementEngine
from backend.services.eligibility_engine import DeterministicEligibilityEngine
from backend.services.evidence_verifier import EvidenceVerifier
from backend.services.knowledge_ingestion import (
    OfficialKnowledgeIngestor,
    TavilySearchProvider,
)
from backend.services.knowledge_repository import KnowledgeRepositoryProtocol
from backend.services.scheme_knowledge import build_verified_rules_provider

logger = logging.getLogger(__name__)

# Intent-oriented triggers: avoid single words like "registration" or "document"
# that match ordinary intake statements ("registration లేదు").
RESEARCH_TRIGGER_KEYWORDS = (
    "scheme",
    "schemes",
    "pathakam",
    "పథకం",
    "పథకాలు",
    "compensation",
    "పరిహారం",
    "నష్టపరిహారం",
    "dabbulu vastaya",
    "dabbulu emaina vastaya",
    "డబ్బులు ఏమైనా వస్తాయా",
    "insurance",
    "బీమా",
    "pension",
    "పింఛన్",
    "eligibility",
    "అర్హత",
    "documents em kavali",
    "documents ఏం కావాలి",
    "required documents",
    "కావాల్సిన documents",
    "ekkadiki vellali",
    "ఎక్కడికి వెళ్ళాలి",
    "ఎక్కడికి వెళ్లాలి",
    "registration ela",
    "ఎలా apply",
    "application procedure",
    "government assistance",
    "ప్రభుత్వ సహాయం",
    "సహాయం వస్తుందా",
    "ఏమైనా సహాయం",
    "ఎంత వస్తుంది",
    "assistance em vastundi",
    "eligibility check",
    "deadlines",
)

GREETING_WORDS = {
    "హలో",
    "నమస్కారం",
    "నమస్కారం అండీ",
    "నమస్తే",
    "hello",
    "hi",
    "hey",
    "namaskaram",
    "namaste",
}


class ResearchEvidenceBundle(BaseModel):
    triggered: bool = False
    reason: str = ""
    query: str = ""
    assessments: list[EvidenceAssessment] = Field(default_factory=list)
    eligibility_results: list[EligibilityAssessmentResult] = Field(default_factory=list)
    document_checklists: list[DocumentChecklistResult] = Field(default_factory=list)
    verified_evidence_dicts: list[dict[str, Any]] = Field(default_factory=list)
    verified_claim_types: list[str] = Field(default_factory=list)
    verified_claims_by_type: dict[str, list[Any]] = Field(default_factory=dict)
    confirmed_eligible: bool = False
    has_verified_claims: bool = False
    action_plan: Optional[AssistanceActionPlan] = None
    llm_evidence_context: str = ""


def should_trigger_research(
    user_text: str, case_state: CaseStateData
) -> tuple[bool, str]:
    """
    Decide whether the current turn requires government knowledge research.
    Emergency guidance and ordinary greetings/intake never trigger research.
    """
    cleaned = user_text.strip()
    low = cleaned.lower().strip(".!?,। ")

    if not cleaned or low in GREETING_WORDS:
        return False, "greeting_or_empty"

    if case_state.urgency == UrgencyLevel.EMERGENCY and not case_state.emergency_guidance_provided:
        return False, "emergency_priority"

    if any(kw in low for kw in RESEARCH_TRIGGER_KEYWORDS):
        return True, "user_requested_government_info"

    return False, "ordinary_conversation"


class _CachedResearchEntry:
    __slots__ = ("created_at", "records")

    def __init__(self, created_at: float, records: list[KnowledgeRecordData]) -> None:
        self.created_at = created_at
        self.records = records


class GovernmentResearchPipeline:
    """
    Coordinates Milestone 1 & Milestone 2 components for Milestone 3:
    1. Search PostgreSQL KnowledgeRepository first (with safe error handling).
    2. Fallback to Tavily discovery + HTTPS official ingestion only when verified knowledge is insufficient.
    3. Verify records and individual claims with EvidenceVerifier.
    4. Run DeterministicEligibilityEngine & DocumentRequirementEngine.
    5. Cache ONLY VERIFIED records with TTL + context-aware key + freshness revalidation.
    """

    def __init__(
        self,
        knowledge_repo: KnowledgeRepositoryProtocol,
        verifier: Optional[EvidenceVerifier] = None,
        eligibility_engine: Optional[DeterministicEligibilityEngine] = None,
        document_engine: Optional[DocumentRequirementEngine] = None,
        tavily_provider: Optional[TavilySearchProvider] = None,
        ingestor: Optional[OfficialKnowledgeIngestor] = None,
        rules_provider: Optional[
            Callable[[KnowledgeRecordData], list[RuleCondition]]
        ] = None,
        cache_ttl_sec: float = 300.0,
    ) -> None:
        self.repo = knowledge_repo
        self.verifier = verifier or EvidenceVerifier()
        self.eligibility_engine = eligibility_engine or DeterministicEligibilityEngine()
        self.document_engine = document_engine or DocumentRequirementEngine()
        self.tavily = tavily_provider
        self.ingestor = ingestor
        self.rules_provider = rules_provider
        self.action_plan_builder = ActionPlanBuilder()
        self.cache_ttl_sec = cache_ttl_sec
        self._cache: dict[tuple[str, str, Optional[bool], str], _CachedResearchEntry] = {}

    def _build_query(self, user_text: str, case_state: CaseStateData) -> str:
        cat = case_state.incident_category.value.replace("_", " ")
        parts = []
        if case_state.incident_category != IncidentCategory.UNKNOWN:
            parts.append(cat)
        if case_state.happened_at_sea is True:
            parts.append("sea fishing")
        parts.append("Andhra Pradesh fishermen")
        parts.append(user_text.strip()[:120])
        return " ".join(parts)

    async def investigate(
        self,
        user_text: str,
        case_state: CaseStateData,
    ) -> ResearchEvidenceBundle:
        trigger, reason = should_trigger_research(user_text, case_state)
        if not trigger:
            return ResearchEvidenceBundle(triggered=False, reason=reason)

        query = self._build_query(user_text, case_state)
        district_key = (case_state.person_and_family.district or "").strip().lower()
        cache_key = (
            user_text.strip().lower(),
            case_state.incident_category.value,
            case_state.happened_at_sea,
            district_key,
        )

        now = time.monotonic()
        cached_entry = self._cache.get(cache_key)
        if cached_entry is not None:
            if (now - cached_entry.created_at) <= self.cache_ttl_sec:
                # Always revalidate freshness, expiry, supersession, and claim status before reuse
                revalidated = self.verifier.verify_records(cached_entry.records)
                has_verified_claim = any(
                    a.verification_status == VerificationStatus.VERIFIED
                    and any(
                        cl.verification_status == VerificationStatus.VERIFIED
                        for cl in a.claim_assessments
                    )
                    for a in revalidated
                )
                if has_verified_claim:
                    return self._evaluate_and_format(
                        query=query,
                        reason="cached_verified_research",
                        pre_assessments=revalidated,
                        case_state=case_state,
                        raw_records=cached_entry.records,
                    )
            # Expired TTL or no longer has VERIFIED claims -> evict
            self._cache.pop(cache_key, None)

        # Step 1: Search PostgreSQL KnowledgeRepository first (safe on DB failure)
        records_map: dict[str, KnowledgeRecordData] = {}
        try:
            chunk_hits = await self.repo.search_chunks(query, limit=5)
            for _, rec in chunk_hits:
                records_map[rec.id] = rec

            if not records_map:
                for rec in await self.repo.list_records(limit=10):
                    records_map[rec.id] = rec
        except Exception as exc:
            logger.warning("Knowledge repository retrieval failed: %s", exc)
            return ResearchEvidenceBundle(
                triggered=True,
                reason="repository_unavailable",
                query=query,
                action_plan=self.action_plan_builder.build(
                    case_state, [], [], [], []
                ),
                llm_evidence_context=(
                    "RESEARCH_STATUS: UNAVAILABLE. Official knowledge store could not be reached. "
                    "Tell the family clearly in simple Telugu that official information could not be retrieved right now and needs verification."
                ),
            )

        assessments = self.verifier.verify_records(list(records_map.values()))
        has_valid_verified = any(
            a.verification_status == VerificationStatus.VERIFIED for a in assessments
        )

        # Step 2: Use Tavily only when existing verified knowledge is insufficient or outdated
        if not has_valid_verified and self.tavily and self.ingestor:
            discoveries = await self.tavily.search_official(query, max_results=3)
            official_urls = [d.url for d in discoveries if d.is_official_domain][:2]
            for url in official_urls:
                await self.ingestor.ingest_url(url)
                ingested_rec = await self.repo.get_record_by_url(url)
                if ingested_rec:
                    records_map[ingested_rec.id] = ingested_rec
            assessments = self.verifier.verify_records(list(records_map.values()))

        raw_records = list(records_map.values())
        bundle = self._evaluate_and_format(
            query=query,
            reason=reason,
            pre_assessments=assessments,
            case_state=case_state,
            raw_records=raw_records,
        )

        # Cache ONLY records that are VERIFIED AND have at least one VERIFIED individual claim
        verified_records = [
            rec
            for rec, assess in zip(raw_records, assessments)
            if assess.verification_status == VerificationStatus.VERIFIED
            and any(
                cl.verification_status == VerificationStatus.VERIFIED
                for cl in assess.claim_assessments
            )
        ]
        if verified_records:
            self._cache[cache_key] = _CachedResearchEntry(
                created_at=now,
                records=verified_records,
            )

        return bundle

    def _evaluate_and_format(
        self,
        query: str,
        reason: str,
        pre_assessments: list[EvidenceAssessment],
        case_state: CaseStateData,
        raw_records: list[KnowledgeRecordData],
    ) -> ResearchEvidenceBundle:
        rec_lookup = {r.id: r for r in raw_records}
        eligibility_results: list[EligibilityAssessmentResult] = []
        document_checklists: list[DocumentChecklistResult] = []
        verified_dicts: list[dict[str, Any]] = []
        verified_claim_types_set: set[str] = set()
        verified_claims_by_type: dict[str, list[Any]] = {}

        default_rules_fn = build_verified_rules_provider(case_state, self.verifier)
        for assess in pre_assessments:
            rec = rec_lookup.get(assess.record_id)
            if not rec:
                continue

            rules = (
                self.rules_provider(rec)
                if self.rules_provider is not None
                else default_rules_fn(rec)
            )
            elig = self.eligibility_engine.assess(case_state, rec, assess, rules)
            eligibility_results.append(elig)

            checklist = self.document_engine.build_checklist(case_state, rec, assess)
            document_checklists.append(checklist)

            verified_claims = [
                cl
                for cl in assess.claim_assessments
                if cl.verification_status == VerificationStatus.VERIFIED
            ]
            for cl in verified_claims:
                verified_claim_types_set.add(cl.claim_type)
                verified_claims_by_type.setdefault(cl.claim_type, []).append(
                    cl.claim_value
                )
            if checklist.evidence_status == VerificationStatus.VERIFIED and checklist.items:
                verified_claim_types_set.add("required_documents")
                verified_claims_by_type.setdefault("required_documents", []).extend(
                    [i.document_name for i in checklist.items]
                )

            verified_dicts.append(
                {
                    "record_id": rec.id,
                    "scheme_or_procedure_name": rec.scheme_or_procedure_name,
                    "department": rec.department,
                    "go_reference": rec.go_or_document_reference,
                    "official_source_url": rec.official_source_url,
                    "final_resolved_url": rec.final_resolved_url,
                    "last_verified_date": rec.last_verified_date,
                    "verification_status": assess.verification_status.value,
                    "verified_claims": [c.model_dump(mode="json") for c in verified_claims],
                    "claim_ids": [c.claim_id for c in assess.claim_assessments],
                    "chunk_ids": [c.chunk_id for c in assess.claim_assessments if c.chunk_id],
                    "supporting_excerpts": [
                        c.supporting_excerpt
                        for c in verified_claims
                        if c.supporting_excerpt
                    ],
                    "verified_at_timestamps": [
                        c.verified_at for c in verified_claims if c.verified_at
                    ],
                    "eligibility_status": elig.status.value,
                    "document_checklist_status": checklist.evidence_status.value,
                    "issues": assess.issues,
                }
            )

        has_verified_claims = bool(verified_claim_types_set)
        confirmed_eligible = any(
            e.status == EligibilityStatus.ELIGIBLE_BASED_ON_VERIFIED_INFO
            for e in eligibility_results
        )
        action_plan = self.action_plan_builder.build(
            case_state=case_state,
            records=raw_records,
            assessments=pre_assessments,
            eligibility_results=eligibility_results,
            document_checklists=document_checklists,
        )
        llm_context = self._format_llm_context(
            assessments=pre_assessments,
            records_by_id=rec_lookup,
            eligibility_results=eligibility_results,
            document_checklists=document_checklists,
            has_verified_claims=has_verified_claims,
            action_plan=action_plan,
        )

        return ResearchEvidenceBundle(
            triggered=True,
            reason=reason,
            query=query,
            assessments=pre_assessments,
            eligibility_results=eligibility_results,
            document_checklists=document_checklists,
            verified_evidence_dicts=verified_dicts,
            verified_claim_types=sorted(verified_claim_types_set),
            verified_claims_by_type=verified_claims_by_type,
            confirmed_eligible=confirmed_eligible,
            has_verified_claims=has_verified_claims,
            action_plan=action_plan,
            llm_evidence_context=llm_context,
        )

    @staticmethod
    def _format_llm_context(
        assessments: list[EvidenceAssessment],
        records_by_id: dict[str, KnowledgeRecordData],
        eligibility_results: list[EligibilityAssessmentResult],
        document_checklists: list[DocumentChecklistResult],
        has_verified_claims: bool,
        action_plan: Optional[AssistanceActionPlan] = None,
    ) -> str:
        if not assessments:
            return (
                "RESEARCH_STATUS: UNAVAILABLE. No verified official government evidence was found. "
                "Tell the family clearly in simple Telugu that official confirmation is required, and do NOT invent any scheme, amount, document, or office."
            )

        lines: list[str] = []
        if has_verified_claims:
            lines.append("VERIFIED_EVIDENCE (use ONLY these verified claims; cite source name, GO/reference, and date):")
        else:
            lines.append(
                "VERIFIED_EVIDENCE: NO_VERIFIED_CLAIMS. Records exist but are NEEDS_VERIFICATION/CONFLICTING/OUTDATED/UNAVAILABLE. "
                "Do NOT state unverified amounts, documents, or procedures as confirmed; tell the family official verification is required."
            )

        for assess in assessments:
            rec = records_by_id.get(assess.record_id)
            go_ref = rec.go_or_document_reference if rec else None
            lines.append(
                f"- Source: {assess.scheme_or_procedure_name} | Dept: {rec.department if rec else ''} | "
                f"URL: {assess.official_source_url} | GO/Ref: {go_ref or 'N/A'} | "
                f"LastVerified: {assess.last_verified_date or 'N/A'} | Status: {assess.verification_status.value}"
            )
            for cl in assess.claim_assessments:
                if cl.verification_status == VerificationStatus.VERIFIED:
                    lines.append(
                        f"  * [VERIFIED {cl.claim_type}] {cl.claim_value} (excerpt: \"{cl.supporting_excerpt}\", chunk={cl.chunk_id})"
                    )
                else:
                    lines.append(
                        f"  * [{cl.verification_status.value} {cl.claim_type}] (do not state as verified)"
                    )

        for elig in eligibility_results:
            lines.append(
                f"- Eligibility ({elig.scheme_or_procedure_name}): {elig.status.value} | "
                f"missing={elig.missing_facts} | unverified_family_facts={elig.unverified_facts}"
            )

        for chk in document_checklists:
            if chk.items and chk.evidence_status == VerificationStatus.VERIFIED:
                doc_names = [
                    f"{i.document_name} ({i.family_status}; why: {i.purpose_explanation[:80]})"
                    for i in chk.items
                ]
                lines.append(
                    f"- Verified Documents ({chk.scheme_or_procedure_name}): {', '.join(doc_names)}"
                )
            elif chk.note:
                lines.append(f"- Documents ({chk.scheme_or_procedure_name}): {chk.note}")

        if action_plan is not None:
            lines.append(f"- Next Action: {action_plan.next_recommended_action}")
            if action_plan.human_verification_requirements:
                lines.append(
                    f"- Needs Human Verification: {'; '.join(action_plan.human_verification_requirements)}"
                )

        return "\n".join(lines)
