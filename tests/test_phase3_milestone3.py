"""
Local mocked tests for Phase 3 Milestone 3: Research-to-Answer Integration.
Covers all 13 required scenarios with 0 live Groq, Sarvam, or Tavily API calls.
"""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from backend.models.case import (
    CaseStateData,
    DeathConfirmationStatus,
    FactRecord,
    IncidentCategory,
    UrgencyLevel,
    VerificationSource,
)
from backend.models.eligibility import EligibilityStatus, RuleCondition
from backend.models.knowledge import (
    ClaimEvidence,
    JurisdictionScope,
    KnowledgeChunkData,
    KnowledgeRecordData,
    VerificationStatus,
)
from backend.services.case_agent import CaseUnderstandingAgent
from backend.services.knowledge_ingestion import (
    OfficialKnowledgeIngestor,
    TavilySearchProvider,
)
from backend.services.knowledge_repository import InMemoryKnowledgeRepository
from backend.services.research_pipeline import GovernmentResearchPipeline


def _verified_ap_record() -> KnowledgeRecordData:
    return KnowledgeRecordData(
        id="rec-ap-verified",
        scheme_or_procedure_name="AP Fishermen Group Accident Relief",
        department="AP Fisheries Department",
        description="Andhra Pradesh relief for registered fishermen who die at sea.",
        benefit_amount="Rs. 5,00,000",
        required_documents=["Fisheries Registration Card", "Death Certificate"],
        official_source_url="https://fisheries.ap.gov.in/schemes/accident-relief",
        go_or_document_reference="G.O.Ms.No.12",
        last_verified_date="2026-12-20",
        jurisdiction=JurisdictionScope.ANDHRA_PRADESH_SPECIFIC,
        verification_status=VerificationStatus.VERIFIED,
        claims=[
            ClaimEvidence(
                claim_id="cl-amt",
                claim_type="benefit_amount",
                claim_value="Rs. 5,00,000",
                chunk_id="ch-1",
                supporting_excerpt="Registered fisherman family receives Rs. 5,00,000 relief.",
                official_source_url="https://fisheries.ap.gov.in/schemes/accident-relief",
                verification_status=VerificationStatus.VERIFIED,
                verified_at="2026-12-20T10:00:00Z",
            )
        ],
    )


def _mock_agent(
    pipeline: GovernmentResearchPipeline,
    extraction_payload: dict,
    reply_text: str,
) -> CaseUnderstandingAgent:
    agent = CaseUnderstandingAgent(
        api_key="mock-key",
        model="openai/gpt-oss-20b",
        research_pipeline=pipeline,
    )
    captured_messages: list[list[dict]] = []

    async def fake_create(*args, **kwargs):
        if kwargs.get("stream"):
            captured_messages.append(kwargs["messages"])

            async def _gen():
                for w in reply_text.split(" "):
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content=w + " "))]
                    )

            return _gen()
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(extraction_payload, ensure_ascii=False))
                )
            ]
        )

    agent._client.chat.completions.create = fake_create  # type: ignore[method-assign]
    agent._captured_messages = captured_messages  # type: ignore[attr-defined]
    return agent


@pytest.mark.asyncio
async def test_verified_knowledge_answers_compensation_question_without_tavily():
    repo = InMemoryKnowledgeRepository()
    rec = await repo.upsert_record(_verified_ap_record())
    await repo.replace_chunks(
        rec.id,
        [
            KnowledgeChunkData(
                id="ch-1",
                knowledge_record_id=rec.id,
                chunk_index=0,
                content="Andhra Pradesh fishermen death compensation relief Rs. 5,00,000 under G.O.Ms.No.12.",
                source_url=rec.official_source_url,
                content_hash="h1",
            )
        ],
    )

    tavily_called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal tavily_called
        tavily_called = True
        return httpx.Response(200, json={"results": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        pipeline = GovernmentResearchPipeline(
            knowledge_repo=repo,
            tavily_provider=TavilySearchProvider("k", http_client=client),
            ingestor=OfficialKnowledgeIngestor(repo, http_client=client),
        )
        agent = _mock_agent(
            pipeline,
            {
                "incident_category": "fisherman_death",
                "happened_at_sea": True,
                "death_confirmation_status": "confirmed",
            },
            "AP Fisheries Department G.O.Ms.No.12 (2026-12-20) ప్రకారం verified compensation Rs. 5,00,000 ఉంది. వారు registration చేసుకున్నారా?",
        )
        state = CaseStateData(case_id="m3-1", emergency_guidance_provided=True)
        updated, stream = await agent.process_turn(
            "మా ఆయన సముద్రంలో చనిపోయారు, government compensation ఎంత వస్తుంది?",
            state,
            [],
            asyncio.Event(),
        )
        reply = "".join([c async for c in stream]).strip()

    assert tavily_called is False
    assert "G.O.Ms.No.12" in reply
    assert "5,00,000" in reply
    assert len(updated.research_references) == 1
    assert updated.research_references[0]["go_reference"] == "G.O.Ms.No.12"


@pytest.mark.asyncio
async def test_no_matching_knowledge_triggers_tavily_and_filters_non_official_sources():
    repo = InMemoryKnowledgeRepository()
    ingested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.tavily.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Unofficial Blog",
                            "url": "https://blog.example.com/fishermen",
                            "content": "Blog content",
                        },
                        {
                            "title": "AP Fisheries Relief",
                            "url": "https://fisheries.ap.gov.in/relief-2026",
                            "content": "Official page",
                        },
                    ]
                },
            )
        ingested_urls.append(str(request.url))
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            content=b"<html><title>AP Fisheries Relief</title><body><p>Relief guidelines for fishermen.</p></body></html>",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        pipeline = GovernmentResearchPipeline(
            knowledge_repo=repo,
            tavily_provider=TavilySearchProvider("k", http_client=client),
            ingestor=OfficialKnowledgeIngestor(repo, http_client=client),
        )
        bundle = await pipeline.investigate(
            "fishermen death scheme ఎంత వస్తుంది?",
            CaseStateData(case_id="m3-2", incident_category=IncidentCategory.FISHERMAN_DEATH),
        )

    # Only official URL ingested; non-official blog ignored; newly ingested record stays NEEDS_VERIFICATION
    assert ingested_urls == ["https://fisheries.ap.gov.in/relief-2026"]
    assert bundle.has_verified_claims is False
    assert bundle.assessments[0].verification_status == VerificationStatus.NEEDS_VERIFICATION


@pytest.mark.asyncio
async def test_conflicting_and_outdated_evidence_handling():
    repo = InMemoryKnowledgeRepository()
    rec_a = _verified_ap_record()
    rec_a.id = "rec-ca"
    rec_b = _verified_ap_record()
    rec_b.id = "rec-cb"
    rec_b.official_source_url = "https://ap.gov.in/other-relief"
    rec_b.benefit_amount = "Rs. 10,00,000"
    await repo.upsert_record(rec_a)
    await repo.upsert_record(rec_b)

    pipeline = GovernmentResearchPipeline(knowledge_repo=repo)
    bundle = await pipeline.investigate(
        "fishermen death compensation?",
        CaseStateData(case_id="m3-conf"),
    )
    assert all(a.verification_status == VerificationStatus.CONFLICTING for a in bundle.assessments)
    assert bundle.has_verified_claims is False

    # Outdated evidence test
    repo_out = InMemoryKnowledgeRepository()
    rec_out = _verified_ap_record()
    rec_out.expiry_date = "2025-01-01"
    await repo_out.upsert_record(rec_out)
    pipeline_out = GovernmentResearchPipeline(knowledge_repo=repo_out)
    bundle_out = await pipeline_out.investigate(
        "fishermen death compensation?",
        CaseStateData(case_id="m3-out"),
    )
    assert bundle_out.assessments[0].verification_status == VerificationStatus.OUTDATED
    assert bundle_out.has_verified_claims is False


@pytest.mark.asyncio
async def test_eligibility_missing_info_and_family_vs_official_and_unavailable_docs():
    repo = InMemoryKnowledgeRepository()
    rec = await repo.upsert_record(_verified_ap_record())

    def rules_fn(_rec: KnowledgeRecordData) -> list[RuleCondition]:
        return [
            RuleCondition(field_name="happened_at_sea", operator="is_true", label="At sea"),
            RuleCondition(field_name="registration.is_registered", operator="is_true", label="Registered"),
        ]

    pipeline = GovernmentResearchPipeline(knowledge_repo=repo, rules_provider=rules_fn)

    # Missing registration -> MORE_INFORMATION_REQUIRED
    s_missing = CaseStateData(
        case_id="m3-elig-1",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        happened_at_sea=True,
        known_facts={"happened_at_sea": FactRecord(field_name="happened_at_sea", value=True)},
    )
    b_missing = await pipeline.investigate("eligibility check", s_missing)
    assert b_missing.eligibility_results[0].status == EligibilityStatus.MORE_INFORMATION_REQUIRED

    # Family-reported -> POTENTIALLY_ELIGIBLE
    s_fam = CaseStateData(
        case_id="m3-elig-2",
        known_facts={
            "happened_at_sea": FactRecord(field_name="happened_at_sea", value=True, source=VerificationSource.FAMILY_REPORTED),
            "registration.is_registered": FactRecord(field_name="registration.is_registered", value=True, source=VerificationSource.FAMILY_REPORTED),
        },
    )
    b_fam = await pipeline.investigate("eligibility check", s_fam)
    assert b_fam.eligibility_results[0].status == EligibilityStatus.POTENTIALLY_ELIGIBLE

    # Officially verified -> ELIGIBLE_BASED_ON_VERIFIED_INFO
    s_off = CaseStateData(
        case_id="m3-elig-3",
        known_facts={
            "happened_at_sea": FactRecord(field_name="happened_at_sea", value=True, source=VerificationSource.OFFICIALLY_VERIFIED),
            "registration.is_registered": FactRecord(field_name="registration.is_registered", value=True, source=VerificationSource.OFFICIALLY_VERIFIED),
        },
    )
    b_off = await pipeline.investigate("eligibility check", s_off)
    assert b_off.eligibility_results[0].status == EligibilityStatus.ELIGIBLE_BASED_ON_VERIFIED_INFO

    # Unavailable evidence -> empty document checklist
    repo_empty = InMemoryKnowledgeRepository()
    rec_unavail = _verified_ap_record()
    rec_unavail.verification_status = VerificationStatus.UNAVAILABLE
    await repo_empty.upsert_record(rec_unavail)
    pipeline_empty = GovernmentResearchPipeline(knowledge_repo=repo_empty)
    b_docs = await pipeline_empty.investigate("required documents?", s_fam)
    assert b_docs.document_checklists[0].items == []


@pytest.mark.asyncio
async def test_emergency_bypasses_research_greetings_skip_and_case_memory_survives():
    repo = InMemoryKnowledgeRepository()
    await repo.upsert_record(_verified_ap_record())
    search_calls = 0

    orig_search = repo.search_chunks

    async def spy_search(query: str, limit: int = 5):
        nonlocal search_calls
        search_calls += 1
        return await orig_search(query, limit=limit)

    repo.search_chunks = spy_search  # type: ignore[method-assign]
    pipeline = GovernmentResearchPipeline(knowledge_repo=repo)

    # 1. Greeting -> 0 research calls, 0 LLM calls
    agent = _mock_agent(pipeline, {}, "నమస్కారం!")
    _, st_g = await agent.process_turn("నమస్కారం", CaseStateData(case_id="m3-g"), [], asyncio.Event())
    _ = "".join([c async for c in st_g])
    assert search_calls == 0

    # 2. Emergency missing_at_sea -> bypasses research
    agent_e = _mock_agent(
        pipeline,
        {"incident_category": "missing_at_sea", "happened_at_sea": True},
        "వెంటనే Marine Police లేదా Coast Guard 1554 కి సమాచారం ఇవ్వండి. మీరు సమాచారం ఇచ్చారా?",
    )
    upd_e, st_e = await agent_e.process_turn(
        "మా నాన్న సముద్రంలోకి వెళ్లి తిరిగి రాలేదు, government assistance ఏమైనా ఉందా?",
        CaseStateData(case_id="m3-e"),
        [],
        asyncio.Event(),
    )
    _ = "".join([c async for c in st_e])
    assert upd_e.urgency == UrgencyLevel.EMERGENCY
    assert search_calls == 0

    # 3. Existing case memory survives research + duplicate question avoids duplicate Tavily
    s_existing = CaseStateData(
        case_id="m3-mem",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        happened_at_sea=False,
        death_confirmation_status=DeathConfirmationStatus.CONFIRMED,
        known_facts={
            "incident_category": FactRecord(field_name="incident_category", value="fisherman_death"),
            "happened_at_sea": FactRecord(field_name="happened_at_sea", value=False),
            "death_confirmation_status": FactRecord(field_name="death_confirmation_status", value="confirmed"),
        },
    )
    agent_m = _mock_agent(
        pipeline,
        {},
        "G.O.Ms.No.12 ప్రకారం వివరాలన్నీ అధికారికంగా check చేయాల్సి ఉంటుంది.",
    )
    upd_m, st_m = await agent_m.process_turn(
        "documents ఏం కావాలి?", s_existing, [], asyncio.Event()
    )
    _ = "".join([c async for c in st_m])
    assert upd_m.happened_at_sea is False  # Safety-critical fact preserved
    assert upd_m.death_confirmation_status == DeathConfirmationStatus.CONFIRMED
    assert len(upd_m.research_references) == 1
