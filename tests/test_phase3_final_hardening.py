"""
Mocked regression tests for Phase 3 Final Verification Hardening
(0 live Groq, Sarvam, or Tavily calls).

Covers:
1. One verified document and several unverified documents (DocumentRequirementEngine)
2. One verified procedure but unverified authority (claim-level response guard)
3. Unverified benefit amount & hallucinated amount mismatch against verified ₹5 lakh
4. Unverified eligibility conditions (definitive eligibility claim blocked)
5. Family-reported false registration -> UNCLEAR_HUMAN_VERIFICATION_REQUIRED
6. Officially verified false registration -> NOT_ELIGIBLE
7. Unknown registration -> MORE_INFORMATION_REQUIRED
8. Conflicting registration -> UNCLEAR_HUMAN_VERIFICATION_REQUIRED
9. Cache entry with verified parent record but zero verified individual claims -> NOT cached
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
    PersonAndFamilyDetails,
    VerificationSource,
)
from backend.models.eligibility import (
    EligibilityStatus,
    EvidenceAssessment,
    RuleCondition,
)
from backend.models.knowledge import (
    ClaimEvidence,
    JurisdictionScope,
    KnowledgeChunkData,
    KnowledgeRecordData,
    VerificationStatus,
)
from backend.services.case_agent import (
    VERIFICATION_NEEDED_TE,
    CaseUnderstandingAgent,
    _reply_violates_guards,
)
from backend.services.document_engine import DocumentRequirementEngine
from backend.services.eligibility_engine import DeterministicEligibilityEngine
from backend.services.evidence_verifier import EvidenceVerifier
from backend.services.knowledge_repository import InMemoryKnowledgeRepository
from backend.services.research_pipeline import GovernmentResearchPipeline


def _make_mock_client(extracted_json: dict, reply_text: str):
    async def _fake_create(*args, **kwargs):
        if kwargs.get("stream"):
            async def _gen():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=reply_text))]
                )

            return _gen()
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(extracted_json))
                )
            ]
        )

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create))
    )


def _registration_rule_record() -> KnowledgeRecordData:
    return KnowledgeRecordData(
        id="rec-elig-1",
        scheme_or_procedure_name="AP Fishermen Insurance",
        department="AP Fisheries Department",
        description="Insurance for registered fishermen.",
        official_source_url="https://fisheries.ap.gov.in/schemes/insurance",
        go_or_document_reference="G.O.Ms.No.15",
        last_verified_date="2026-12-20",
        jurisdiction=JurisdictionScope.ANDHRA_PRADESH_SPECIFIC,
        verification_status=VerificationStatus.VERIFIED,
        claims=[
            ClaimEvidence(
                claim_id="cl-elig",
                claim_type="eligibility_conditions",
                claim_value="Fisherman must be registered with Fisheries Department",
                chunk_id="ch-1",
                supporting_excerpt="Fisherman must be registered with Fisheries Department.",
                official_source_url="https://fisheries.ap.gov.in/schemes/insurance",
                verification_status=VerificationStatus.VERIFIED,
                verified_at="2026-12-20T10:00:00Z",
            )
        ],
    )


def _registration_rule() -> list[RuleCondition]:
    return [
        RuleCondition(
            field_name="is_registered",
            operator="eq",
            expected_value=True,
            mandatory=True,
            label="Fisherman must be registered with Fisheries Department",
        )
    ]


def _verified_evidence(rec: KnowledgeRecordData) -> EvidenceAssessment:
    return EvidenceAssessment(
        record_id=rec.id or "rec-1",
        scheme_or_procedure_name=rec.scheme_or_procedure_name,
        official_source_url=rec.official_source_url,
        verification_status=VerificationStatus.VERIFIED,
        is_official_domain=True,
        jurisdiction=rec.jurisdiction,
        is_ap_applicable=True,
        last_verified_date=rec.last_verified_date,
        claim_assessments=rec.claims,
    )


# 1. One verified document and several unverified documents
def test_one_verified_document_and_several_unverified_documents():
    rec = KnowledgeRecordData(
        id="rec-doc-partial",
        scheme_or_procedure_name="AP Fishermen Relief",
        department="AP Fisheries Department",
        description="Relief checklist",
        required_documents=[
            "Death Certificate",
            "Fisheries Registration Card",
            "Boat Registration",
        ],
        official_source_url="https://fisheries.ap.gov.in/schemes/relief",
        go_or_document_reference="G.O.Ms.No.12",
        last_verified_date="2026-12-20",
        jurisdiction=JurisdictionScope.ANDHRA_PRADESH_SPECIFIC,
        verification_status=VerificationStatus.VERIFIED,
        claims=[
            ClaimEvidence(
                claim_id="cl-doc-1",
                claim_type="required_documents",
                claim_value="Death Certificate",
                chunk_id="ch-1",
                supporting_excerpt="Death Certificate is required for the claim.",
                official_source_url="https://fisheries.ap.gov.in/schemes/relief",
                verification_status=VerificationStatus.VERIFIED,
                verified_at="2026-12-20T10:00:00Z",
            )
        ],
    )
    engine = DocumentRequirementEngine()
    case = CaseStateData(
        case_id="c-doc-1",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
    )
    checklist = engine.build_checklist(
        case_state=case,
        record=rec,
        evidence=_verified_evidence(rec),
    )

    by_name = {item.document_name: item for item in checklist.items}
    assert by_name["Death Certificate"].evidence_status == VerificationStatus.VERIFIED
    assert by_name["Death Certificate"].requirement_level == "mandatory"

    for unverified_doc in ("Fisheries Registration Card", "Boat Registration"):
        assert by_name[unverified_doc].evidence_status == VerificationStatus.NEEDS_VERIFICATION
        assert by_name[unverified_doc].requirement_level == "conditional"
        assert "official confirmation" in (by_name[unverified_doc].condition_note or "").lower()

    # Overall checklist cannot be VERIFIED when unverified items remain
    assert checklist.evidence_status == VerificationStatus.NEEDS_VERIFICATION


# 2. One verified procedure but unverified authority
@pytest.mark.asyncio
async def test_verified_procedure_does_not_authorize_unverified_authority():
    case = CaseStateData(
        case_id="c-proc-auth",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        known_facts={
            "happened_at_sea": FactRecord(field_name="happened_at_sea", value=True),
        },
        next_question_key="incident_date",
    )
    verified_claims = {
        "application_procedure": [
            {"claim_id": "cl-proc", "claim_value": "Submit application within 30 days"}
        ]
    }
    # Guard must block unverified authority mention even though procedure is verified
    assert _reply_violates_guards(
        "మీరు సముద్ర శాఖ ఆఫీసులో దరఖాస్తు చేయాలి.",
        case,
        verified_claims,
        confirmed_eligible=False,
    )
    # Guard allows procedure-only mention without unverified authority
    assert not _reply_violates_guards(
        "మీరు 30 రోజుల్లో దరఖాస్తు చేయాలి. ఇది ఎప్పుడు జరిగిందో చెప్పగలరా?",
        case,
        verified_claims,
        confirmed_eligible=False,
    )


# 3. Unverified benefit amount & hallucinated amount mismatch
def test_unverified_and_mismatched_benefit_amount_blocked():
    case = CaseStateData(
        case_id="c-ben-1",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        next_question_key="incident_date",
    )
    # Case A: No benefit_amount claim verified at all
    assert _reply_violates_guards(
        "మీ కుటుంబానికి ₹5 లక్షల సహాయం వస్తుంది.",
        case,
        verified_claims_by_type={},
        confirmed_eligible=False,
    )
    # Case B: Verified benefit is Rs. 5,00,000, LLM hallucinates ₹10 lakh
    verified_5l = {
        "benefit_amount": [{"claim_id": "cl-b1", "claim_value": "Rs. 5,00,000"}]
    }
    assert _reply_violates_guards(
        "మీకు ₹10 లక్షల సహాయం వస్తుంది.",
        case,
        verified_claims_by_type=verified_5l,
        confirmed_eligible=False,
    )
    # Case C: Verified ₹5 lakh matches ₹5 lakh in reply
    assert not _reply_violates_guards(
        "అధికారిక సమాచారం ప్రకారం ₹5 lakh సహాయం ఉంది. ఇది ఎప్పుడు జరిగిందో చెప్పగలరా?",
        case,
        verified_claims_by_type=verified_5l,
        confirmed_eligible=False,
    )


# 4. Unverified eligibility conditions blocked
def test_unverified_eligibility_claim_blocked():
    case = CaseStateData(
        case_id="c-elig-guard",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        next_question_key="is_registered",
    )
    assert _reply_violates_guards(
        "మీరు ఈ పథకానికి ఖచ్చితంగా అర్హులు.",
        case,
        verified_claims_by_type={},
        confirmed_eligible=False,
    )
    # Even if eligibility_conditions text is verified, confirmed_eligible=False still blocks
    assert _reply_violates_guards(
        "మీరు ఈ పథకానికి అర్హత ఉంది.",
        case,
        verified_claims_by_type={
            "eligibility_conditions": [{"claim_id": "cl-e1", "claim_value": "Registered fisherman"}]
        },
        confirmed_eligible=False,
    )


# 5. Family-reported false registration -> UNCLEAR_HUMAN_VERIFICATION_REQUIRED (NOT NOT_ELIGIBLE)
def test_family_reported_false_registration_does_not_reject():
    engine = DeterministicEligibilityEngine()
    rec = _registration_rule_record()
    case = CaseStateData(
        case_id="c-fam-false",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        person_details=PersonAndFamilyDetails(is_registered=False),
        known_facts={
            "is_registered": FactRecord(
                field_name="is_registered",
                value=False,
                source=VerificationSource.FAMILY_REPORTED,
            )
        },
    )
    result = engine.assess(
        case_state=case,
        record=rec,
        evidence=_verified_evidence(rec),
        rules=_registration_rule(),
    )
    assert result.status == EligibilityStatus.UNCLEAR_HUMAN_VERIFICATION_REQUIRED
    assert result.status != EligibilityStatus.NOT_ELIGIBLE
    assert any("is_registered" in f for f in result.unverified_facts)


# 6. Officially verified false registration -> NOT_ELIGIBLE
def test_officially_verified_false_registration_returns_not_eligible():
    engine = DeterministicEligibilityEngine()
    rec = _registration_rule_record()
    case = CaseStateData(
        case_id="c-off-false",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        person_details=PersonAndFamilyDetails(is_registered=False),
        known_facts={
            "is_registered": FactRecord(
                field_name="is_registered",
                value=False,
                source=VerificationSource.OFFICIALLY_VERIFIED,
            )
        },
    )
    result = engine.assess(
        case_state=case,
        record=rec,
        evidence=_verified_evidence(rec),
        rules=_registration_rule(),
    )
    assert result.status == EligibilityStatus.NOT_ELIGIBLE
    assert "Fisherman must be registered" in result.explanation


# 7. Unknown registration -> MORE_INFORMATION_REQUIRED
def test_unknown_registration_returns_more_information_required():
    engine = DeterministicEligibilityEngine()
    rec = _registration_rule_record()
    case = CaseStateData(
        case_id="c-unk-reg",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        known_facts={
            "is_registered": FactRecord(
                field_name="is_registered",
                value="unknown",
                source=VerificationSource.FAMILY_REPORTED,
            )
        },
    )
    result = engine.assess(
        case_state=case,
        record=rec,
        evidence=_verified_evidence(rec),
        rules=_registration_rule(),
    )
    assert result.status == EligibilityStatus.MORE_INFORMATION_REQUIRED
    assert any("is_registered" in f for f in result.missing_facts)


# 8. Conflicting registration -> UNCLEAR_HUMAN_VERIFICATION_REQUIRED
def test_conflicting_registration_returns_unclear():
    engine = DeterministicEligibilityEngine()
    rec = _registration_rule_record()
    case = CaseStateData(
        case_id="c-conf-reg",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        known_facts={
            "is_registered": FactRecord(
                field_name="is_registered",
                value=True,
                source=VerificationSource.OFFICIALLY_VERIFIED,
            )
        },
        conflicting_information=[
            ConflictRecord(
                field_name="is_registered",
                previous_value=True,
                new_value=False,
            )
        ],
    )
    result = engine.assess(
        case_state=case,
        record=rec,
        evidence=_verified_evidence(rec),
        rules=_registration_rule(),
    )
    assert result.status == EligibilityStatus.UNCLEAR_HUMAN_VERIFICATION_REQUIRED
    assert any("is_registered" in f for f in result.conflicting_facts)


# 9. Cache entry with verified parent record but zero verified individual claims -> NOT cached
@pytest.mark.asyncio
async def test_verified_parent_without_verified_claims_is_not_cached():
    repo = InMemoryKnowledgeRepository()
    rec = KnowledgeRecordData(
        id="rec-parent-only",
        scheme_or_procedure_name="AP Fishermen Relief",
        department="AP Fisheries Department",
        description="Fishermen death relief.",
        benefit_amount="Rs. 5,00,000",
        official_source_url="https://fisheries.ap.gov.in/schemes/relief",
        go_or_document_reference="G.O.Ms.No.12",
        last_verified_date="2026-12-20",
        jurisdiction=JurisdictionScope.ANDHRA_PRADESH_SPECIFIC,
        verification_status=VerificationStatus.VERIFIED,
        claims=[
            # Unsupported claim -> EvidenceVerifier keeps this NEEDS_VERIFICATION
            ClaimEvidence(
                claim_id="cl-unsup",
                claim_type="benefit_amount",
                claim_value="Rs. 5,00,000",
                chunk_id="ch-1",
                supporting_excerpt="General fisheries circular without amount.",
                official_source_url="https://fisheries.ap.gov.in/schemes/relief",
                verification_status=VerificationStatus.NEEDS_VERIFICATION,
                verified_at="",
            )
        ],
    )
    saved = await repo.upsert_record(rec)
    await repo.replace_chunks(
        saved.id,
        [
            KnowledgeChunkData(
                id="ch-1",
                knowledge_record_id=saved.id,
                chunk_index=0,
                content="General fisheries circular without amount.",
                source_url=saved.official_source_url,
                content_hash="h-parent-only",
            )
        ],
    )

    pipeline = GovernmentResearchPipeline(
        knowledge_repo=repo,
        verifier=EvidenceVerifier(),
    )
    case = CaseStateData(
        case_id="c-cache-parent-only",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        known_facts={
            "happened_at_sea": FactRecord(field_name="happened_at_sea", value=True),
        },
    )

    bundle = await pipeline.investigate(
        user_text="మాకు ఏమైనా government assistance డబ్బులు వస్తాయా?",
        case_state=case,
    )
    assert bundle.triggered is True
    assert bundle.has_verified_claims is False
    assert bundle.verified_claim_types == []
    # Must NOT be stored in the verified research cache
    assert len(pipeline._cache) == 0


# End-to-end CaseUnderstandingAgent check: override fires on unverified benefit amount
@pytest.mark.asyncio
async def test_agent_overrides_hallucinated_benefit_amount_in_voice_turn():
    mock_client = _make_mock_client(
        extracted_json={
            "incident_category": "fisherman_death",
            "happened_at_sea": True,
        },
        reply_text="మీకు ₹10 లక్షల సహాయం వస్తుంది.",
    )
    agent = CaseUnderstandingAgent(api_key="mock-key")
    agent._client = mock_client
    case = CaseStateData(
        case_id="c-agent-ben",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        known_facts={
            "happened_at_sea": FactRecord(field_name="happened_at_sea", value=True),
        },
    )
    _, stream = await agent.process_turn(
        user_text="మాకు డబ్బులు ఎంత వస్తాయి?",
        case_state=case,
        history=[],
        cancel_event=asyncio.Event(),
    )
    chunks = [c async for c in stream]
    full_reply = "".join(chunks)
    assert "₹10" not in full_reply
    assert VERIFICATION_NEEDED_TE in full_reply
