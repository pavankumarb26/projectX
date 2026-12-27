"""
Mocked regression tests for Structured Government Knowledge, Human Review,
Verified RuleSets, Personalized Case Analysis, Document Checklists, and
Action Plans (0 live Groq, Sarvam, or Tavily calls).
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from backend.models.case import (
    CaseStateData,
    ConflictRecord,
    FactRecord,
    IncidentCategory,
    UrgencyLevel,
    VerificationSource,
)
from backend.models.eligibility import (
    EligibilityStatus,
    RuleCondition,
)
from backend.models.knowledge import (
    ClaimEvidence,
    JurisdictionScope,
    KnowledgeChunkData,
    KnowledgeRecordData,
    VerificationStatus,
)
from backend.services.case_agent import CaseUnderstandingAgent
from backend.services.knowledge_repository import InMemoryKnowledgeRepository
from backend.services.research_pipeline import GovernmentResearchPipeline
from backend.services.scheme_knowledge import (
    HumanReviewService,
    SafeSchemeExtractor,
    build_verified_rules_provider,
)


def _base_scheme_record(
    rec_id: str = "rec-struct-1",
    jurisdiction: JurisdictionScope = JurisdictionScope.ANDHRA_PRADESH_SPECIFIC,
    expiry_date: str | None = None,
    superseded_by: str | None = None,
    supersession_date: str | None = None,
) -> KnowledgeRecordData:
    return KnowledgeRecordData(
        id=rec_id,
        scheme_or_procedure_name="AP Fishermen Relief Scheme",
        department="AP Fisheries Department",
        description="Structured relief scheme for fishermen families.",
        benefit_amount="Rs. 5,00,000",
        required_documents=["Death Certificate", "Fisheries Registration Card"],
        application_procedure="Submit claim form with verified documents.",
        responsible_authority="District Fisheries Officer",
        official_source_url="https://fisheries.ap.gov.in/schemes/relief-2026",
        final_resolved_url="https://fisheries.ap.gov.in/schemes/relief-2026",
        go_or_document_reference="G.O.Ms.No.45",
        incident_categories=["fisherman_death"],
        beneficiary_categories=["fisherman_family"],
        effective_date="2026-01-01",
        expiry_date=expiry_date,
        superseded_by=superseded_by,
        supersession_date=supersession_date,
        last_verified_date="2026-12-20",
        jurisdiction=jurisdiction,
        verification_status=VerificationStatus.VERIFIED,
        claims=[
            ClaimEvidence(
                claim_id="cl-ben-1",
                claim_type="benefit_amount",
                claim_value="Rs. 5,00,000",
                chunk_id="ch-1",
                supporting_excerpt="Registered fisherman family receives Rs. 5,00,000 relief.",
                official_source_url="https://fisheries.ap.gov.in/schemes/relief-2026",
                verification_status=VerificationStatus.VERIFIED,
                verified_at="2026-12-20T10:00:00Z",
            ),
            ClaimEvidence(
                claim_id="cl-elig-1",
                claim_type="eligibility_conditions",
                claim_value="Fisherman must be registered with Fisheries Department",
                chunk_id="ch-1",
                supporting_excerpt="Fisherman must be registered with Fisheries Department.",
                official_source_url="https://fisheries.ap.gov.in/schemes/relief-2026",
                verification_status=VerificationStatus.NEEDS_VERIFICATION,
                verified_at=None,
            ),
            ClaimEvidence(
                claim_id="cl-doc-1",
                claim_type="required_documents",
                claim_value="Death Certificate",
                chunk_id="ch-1",
                supporting_excerpt="Death Certificate is required to confirm death.",
                official_source_url="https://fisheries.ap.gov.in/schemes/relief-2026",
                verification_status=VerificationStatus.VERIFIED,
                verified_at="2026-12-20T10:00:00Z",
            ),
            ClaimEvidence(
                claim_id="cl-proc-1",
                claim_type="application_procedure",
                claim_value="Submit claim form with verified documents.",
                chunk_id="ch-1",
                supporting_excerpt="Submit claim form with verified documents.",
                official_source_url="https://fisheries.ap.gov.in/schemes/relief-2026",
                verification_status=VerificationStatus.VERIFIED,
                verified_at="2026-12-20T10:00:00Z",
            ),
        ],
    )


def _sample_chunk(rec_id: str = "rec-struct-1") -> KnowledgeChunkData:
    return KnowledgeChunkData(
        id="ch-1",
        knowledge_record_id=rec_id,
        chunk_index=0,
        content=(
            "AP Fishermen Relief Scheme G.O.Ms.No.45: Registered fisherman family receives "
            "Rs. 5,00,000 relief. Fisherman must be registered with Fisheries Department. "
            "Death Certificate is required to confirm death. Submit claim form with verified documents."
        ),
        source_url="https://fisheries.ap.gov.in/schemes/relief-2026",
        content_hash="h-struct-1",
    )


# 1 & 2. Structured scheme creation & safe extraction (never auto-verifies or overwrites)
def test_safe_extraction_marks_needs_verification_and_preserves_verified():
    rec = _base_scheme_record()
    chunk = _sample_chunk()
    extractor = SafeSchemeExtractor()

    def _mock_llm_extract(_text: str):
        return [
            {
                "claim_type": "benefit_amount",
                "claim_value": "Rs. 10,00,000",  # conflicts with verified Rs. 5,00,000
                "supporting_excerpt": "Rs. 10,00,000 relief.",
            },
            {
                "claim_type": "responsible_authority",
                "claim_value": "District Fisheries Officer",
                "supporting_excerpt": "District Fisheries Officer processes claims.",
            },
        ]

    updated = extractor.extract_draft_claims(rec, [chunk], extractor_fn=_mock_llm_extract)
    # Original verified claim untouched
    orig_ben = next(c for c in updated.claims if c.claim_id == "cl-ben-1")
    assert orig_ben.verification_status == VerificationStatus.VERIFIED
    assert orig_ben.claim_value == "Rs. 5,00,000"

    # Conflicting extracted benefit claim marked CONFLICTING
    conf_ben = [c for c in updated.claims if c.claim_value == "Rs. 10,00,000"][0]
    assert conf_ben.verification_status == VerificationStatus.CONFLICTING

    # New extracted authority marked NEEDS_VERIFICATION
    new_auth = [c for c in updated.claims if c.claim_type == "responsible_authority"][0]
    assert new_auth.verification_status == VerificationStatus.NEEDS_VERIFICATION
    assert new_auth.verified_at is None
    # Never creates RuleConditions automatically
    assert updated.verified_rules_sets == []


# 3 & 4. Human approval of claims and rules + DeterministicEligibilityEngine integration
@pytest.mark.asyncio
async def test_human_approval_and_verified_rules_in_pipeline():
    rec = _base_scheme_record()
    review = HumanReviewService()

    # Cannot approve rules against an unverified claim
    with pytest.raises(ValueError, match="VERIFIED supporting claim"):
        review.approve_rule_set(
            record=rec,
            rules=[
                RuleCondition(
                    field_name="is_registered",
                    operator="eq",
                    expected_value=True,
                    label="Registered fisherman",
                )
            ],
            incident_categories=["fisherman_death"],
            beneficiary_categories=["fisherman_family"],
            supporting_claim_id="cl-elig-1",
            reviewer_id="reviewer-1",
        )

    # Approve eligibility claim first, then approve rule set
    rec = review.approve_claim(
        rec, claim_id="cl-elig-1", reviewer_id="reviewer-1", notes="Verified from GO"
    )
    rec, rule_set = review.approve_rule_set(
        record=rec,
        rules=[
            RuleCondition(
                field_name="is_registered",
                operator="eq",
                expected_value=True,
                label="Registered fisherman",
            )
        ],
        incident_categories=["fisherman_death"],
        beneficiary_categories=["fisherman_family"],
        supporting_claim_id="cl-elig-1",
        reviewer_id="reviewer-1",
        notes="Approved rule",
    )
    assert rule_set.verification_status == VerificationStatus.VERIFIED
    assert rule_set.approved_by == "reviewer-1"

    repo = InMemoryKnowledgeRepository()
    stored = await repo.upsert_record(rec)
    await repo.replace_chunks(stored.id, [_sample_chunk(stored.id)])

    pipeline = GovernmentResearchPipeline(knowledge_repo=repo)
    case = CaseStateData(
        case_id="c-struct-elig",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        known_facts={
            "happened_at_sea": FactRecord(
                field_name="happened_at_sea",
                value=True,
                source=VerificationSource.OFFICIALLY_VERIFIED,
            ),
            "is_registered": FactRecord(
                field_name="is_registered",
                value=True,
                source=VerificationSource.OFFICIALLY_VERIFIED,
            ),
        },
        documents_available=["Death Certificate"],
    )

    bundle = await pipeline.investigate("మాకు ఏమైనా government assistance వస్తుందా?", case)
    assert bundle.confirmed_eligible is True
    assert bundle.eligibility_results[0].status == EligibilityStatus.ELIGIBLE_BASED_ON_VERIFIED_INFO
    assert bundle.action_plan is not None
    assert bundle.action_plan.verified_benefit_amounts == ["Rs. 5,00,000"]
    assert bundle.action_plan.application_preparation_steps == [
        "Submit claim form with verified documents."
    ]
    # Unverified responsible_authority must remain None
    assert bundle.action_plan.responsible_authority is None


# 5. Incorrect jurisdiction & mismatched incident category
def test_rules_provider_rejects_wrong_jurisdiction_and_incident():
    review = HumanReviewService()
    rec_ap = _base_scheme_record(jurisdiction=JurisdictionScope.ANDHRA_PRADESH_SPECIFIC)
    rec_ap = review.approve_claim(rec_ap, "cl-elig-1", "reviewer-1")
    rec_ap, _ = review.approve_rule_set(
        rec_ap,
        rules=[
            RuleCondition(
                field_name="is_registered",
                operator="eq",
                expected_value=True,
                label="Registered fisherman",
            )
        ],
        incident_categories=["fisherman_death"],
        beneficiary_categories=["fisherman_family"],
        supporting_claim_id="cl-elig-1",
        reviewer_id="reviewer-1",
    )

    # Mismatched incident category -> returns []
    missing_case = CaseStateData(
        case_id="c-wrong-inc",
        incident_category=IncidentCategory.BOAT_DAMAGE_LIVELIHOOD_LOSS,
    )
    assert build_verified_rules_provider(missing_case)(rec_ap) == []

    # Other state record -> cannot even approve AP rule set
    rec_other = _base_scheme_record(
        rec_id="rec-tn",
        jurisdiction=JurisdictionScope.RESTRICTED_OTHER_STATE,
    )
    rec_other = rec_other.model_copy(
        update={
            "claims": [
                rec_other.claims[1].model_copy(
                    update={
                        "verification_status": VerificationStatus.VERIFIED,
                        "verified_at": "2026-12-20T10:00:00Z",
                    }
                )
            ]
        }
    )
    with pytest.raises(ValueError, match="restricted to another state"):
        review.approve_rule_set(
            rec_other,
            rules=[
                RuleCondition(
                    field_name="is_registered",
                    operator="eq",
                    expected_value=True,
                    label="Registered fisherman",
                )
            ],
            incident_categories=["fisherman_death"],
            beneficiary_categories=["fisherman_family"],
            supporting_claim_id="cl-elig-1",
            reviewer_id="reviewer-1",
        )


# 6. Expired and superseded rules
def test_expired_and_superseded_rules_rejected_and_ignored():
    review = HumanReviewService()
    rec_exp = _base_scheme_record(expiry_date="2025-12-31")
    rec_exp = rec_exp.model_copy(
        update={
            "claims": [
                rec_exp.claims[1].model_copy(
                    update={
                        "verification_status": VerificationStatus.VERIFIED,
                        "verified_at": "2026-12-20T10:00:00Z",
                    }
                )
            ]
        }
    )
    with pytest.raises(ValueError, match="expired or superseded"):
        review.approve_rule_set(
            rec_exp,
            rules=[
                RuleCondition(
                    field_name="is_registered",
                    operator="eq",
                    expected_value=True,
                    label="Registered fisherman",
                )
            ],
            incident_categories=["fisherman_death"],
            beneficiary_categories=["fisherman_family"],
            supporting_claim_id="cl-elig-1",
            reviewer_id="reviewer-1",
        )

    # Record approved earlier, later superseded -> rules provider returns []
    rec_sup = _base_scheme_record(
        superseded_by="G.O.Ms.No.99",
        supersession_date="2026-12-01",
    )
    rec_sup = rec_sup.model_copy(
        update={
            "verified_rules_sets": [
                {
                    "rule_set_id": "rs-old",
                    "record_id": rec_sup.id,
                    "scheme_or_procedure_name": rec_sup.scheme_or_procedure_name,
                    "incident_categories": ["fisherman_death"],
                    "beneficiary_categories": ["fisherman_family"],
                    "jurisdiction": "ANDHRA_PRADESH_SPECIFIC",
                    "supporting_claim_id": "cl-elig-1",
                    "supporting_excerpt": "Registered",
                    "official_source_url": rec_sup.official_source_url,
                    "rules": [
                        {
                            "field_name": "is_registered",
                            "operator": "eq",
                            "expected_value": True,
                            "label": "Registered fisherman",
                        }
                    ],
                    "verification_status": "VERIFIED",
                    "approved_by": "reviewer-1",
                }
            ]
        }
    )
    case = CaseStateData(
        case_id="c-sup", incident_category=IncidentCategory.FISHERMAN_DEATH
    )
    assert build_verified_rules_provider(case)(rec_sup) == []


# 7 & 8. Missing/conflicting facts + personalized document checklist & action plan
@pytest.mark.asyncio
async def test_missing_conflicting_facts_and_personalized_checklist_in_action_plan():
    review = HumanReviewService()
    rec = _base_scheme_record()
    rec = review.approve_claim(rec, "cl-elig-1", "reviewer-1")
    rec, _ = review.approve_rule_set(
        rec,
        rules=[
            RuleCondition(
                field_name="is_registered",
                operator="eq",
                expected_value=True,
                label="Registered fisherman",
            )
        ],
        incident_categories=["fisherman_death"],
        beneficiary_categories=["fisherman_family"],
        supporting_claim_id="cl-elig-1",
        reviewer_id="reviewer-1",
    )

    repo = InMemoryKnowledgeRepository()
    stored = await repo.upsert_record(rec)
    await repo.replace_chunks(stored.id, [_sample_chunk(stored.id)])

    pipeline = GovernmentResearchPipeline(knowledge_repo=repo)
    case = CaseStateData(
        case_id="c-plan-1",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        known_facts={
            "happened_at_sea": FactRecord(
                field_name="happened_at_sea",
                value=True,
                source=VerificationSource.FAMILY_REPORTED,
            )
        },
        conflicting_information=[
            ConflictRecord(
                field_name="is_registered",
                previous_value=True,
                new_value=False,
            )
        ],
        documents_available=["Death Certificate"],
    )

    bundle = await pipeline.investigate("మాకు ఏమైనా government assistance వస్తుందా?", case)
    plan = bundle.action_plan
    assert plan is not None
    assert plan.applicable_schemes[0].eligibility_status == EligibilityStatus.UNCLEAR_HUMAN_VERIFICATION_REQUIRED
    assert "happened_at_sea" in plan.applicable_schemes[0].family_reported_only_facts
    assert "is_registered" in plan.applicable_schemes[0].conflicting_facts
    assert plan.applicable_schemes[0].human_verification_required is True

    items = {i.document_name: i for i in plan.verified_document_checklist[0].items}
    assert items["Death Certificate"].family_status == "available"
    assert items["Death Certificate"].evidence_status == VerificationStatus.VERIFIED
    assert "confirm death" in items["Death Certificate"].purpose_explanation.lower()
    assert items["Fisheries Registration Card"].family_status == "missing"
    assert items["Fisheries Registration Card"].evidence_status == VerificationStatus.NEEDS_VERIFICATION


# 9 & 10. Unsupported amounts/authorities blocked & Telugu response from structured results
@pytest.mark.asyncio
async def test_telugu_response_from_structured_plan_blocks_unsupported_claims():
    async def _fake_create(*args, **kwargs):
        if kwargs.get("stream"):
            async def _gen():
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(
                                content="అధికారిక సమాచారం ప్రకారం ₹5 lakh సహాయం ఉంది. మీ ఆయనకు Fisheries registration ఉందా?"
                            )
                        )
                    ]
                )
            return _gen()
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps({"incident_category": "fisherman_death", "happened_at_sea": True})
                    )
                )
            ]
        )

    mock_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create))
    )

    repo = InMemoryKnowledgeRepository()
    rec = _base_scheme_record()
    stored = await repo.upsert_record(rec)
    await repo.replace_chunks(stored.id, [_sample_chunk(stored.id)])

    pipeline = GovernmentResearchPipeline(knowledge_repo=repo)
    agent = CaseUnderstandingAgent(api_key="mock-key", research_pipeline=pipeline)
    agent._client = mock_client

    case = CaseStateData(
        case_id="c-telugu-plan",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        urgency=UrgencyLevel.HIGH,
        emergency_guidance_provided=True,
        known_facts={
            "happened_at_sea": FactRecord(field_name="happened_at_sea", value=True),
            "death_confirmation_status": FactRecord(
                field_name="death_confirmation_status", value="confirmed"
            ),
            "incident_date": FactRecord(field_name="incident_date", value="yesterday"),
            "incident_location": FactRecord(field_name="incident_location", value="Kakinada sea"),
            "authority_reported": FactRecord(field_name="authority_reported", value=True),
        },
        next_question_key="is_registered",
    )
    _, stream = await agent.process_turn(
        user_text="మాకు ఏమైనా government assistance వస్తుందా?",
        case_state=case,
        history=[],
        cancel_event=asyncio.Event(),
    )
    reply = "".join([c async for c in stream])
    assert "₹5 lakh" in reply
    assert "Fisheries registration" in reply


# 11. Research failure & emergency bypass
@pytest.mark.asyncio
async def test_research_failure_and_emergency_bypass_with_action_plan_pipeline():
    class _FailingRepo(InMemoryKnowledgeRepository):
        async def search_chunks(self, query: str, limit: int = 5):
            raise RuntimeError("DB down")

    pipeline = GovernmentResearchPipeline(knowledge_repo=_FailingRepo())

    # Emergency bypasses research completely
    emerg_case = CaseStateData(
        case_id="c-emerg-struct",
        incident_category=IncidentCategory.MISSING_AT_SEA,
        urgency=UrgencyLevel.EMERGENCY,
        emergency_guidance_provided=False,
    )
    emerg_bundle = await pipeline.investigate("మాకు government assistance వస్తుందా?", emerg_case)
    assert emerg_bundle.triggered is False
    assert emerg_bundle.reason == "emergency_priority"

    # Non-emergency DB failure produces safe UNAVAILABLE bundle without crashing
    normal_case = CaseStateData(
        case_id="c-fail-struct",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        urgency=UrgencyLevel.HIGH,
    )
    fail_bundle = await pipeline.investigate("మాకు government assistance వస్తుందా?", normal_case)
    assert fail_bundle.triggered is True
    assert fail_bundle.has_verified_claims is False
    assert fail_bundle.action_plan is not None
    assert fail_bundle.action_plan.human_verification_requirements
