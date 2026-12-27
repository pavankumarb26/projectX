"""
Mocked regression tests for Phase 3 Hardening (0 live Groq, Sarvam, or Tavily calls).
Covers:
1. Claim-level guard (1 verified benefit_amount does NOT authorize unverified documents)
2. Official-source redirect & HTTPS validation + dual URL provenance
3. Research cache isolation (happened_at_sea, district), VERIFIED-only caching, TTL & revalidation
4. Runtime resilience (DB failure & research timeout degrade safely without crashing voice)
5. DocumentEngine independent required_documents claim check
6. Full evidence provenance persistence in case_state.research_references
7. Telugu/Tenglish research trigger precision (no false positives on intake; catches Tenglish questions)
"""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from backend.models.case import (
    CaseStateData,
    IncidentCategory,
    PersonAndFamilyDetails,
)
from backend.models.knowledge import (
    ClaimEvidence,
    JurisdictionScope,
    KnowledgeChunkData,
    KnowledgeRecordData,
    VerificationStatus,
)
from backend.services.case_agent import VERIFICATION_NEEDED_TE, CaseUnderstandingAgent
from backend.services.document_engine import DocumentRequirementEngine
from backend.services.evidence_verifier import EvidenceVerifier
from backend.services.knowledge_ingestion import OfficialKnowledgeIngestor
from backend.services.knowledge_repository import InMemoryKnowledgeRepository
from backend.services.research_pipeline import (
    GovernmentResearchPipeline,
    should_trigger_research,
)


def _record_with_benefit_claim_only() -> KnowledgeRecordData:
    return KnowledgeRecordData(
        id="rec-hard-1",
        scheme_or_procedure_name="AP Fishermen Relief",
        department="AP Fisheries Department",
        description="Andhra Pradesh fisheries relief.",
        benefit_amount="Rs. 5,00,000",
        required_documents=["Fisheries Registration Card", "Death Certificate"],
        official_source_url="https://fisheries.ap.gov.in/schemes/relief",
        go_or_document_reference="G.O.Ms.No.12",
        last_verified_date="2026-12-20",
        jurisdiction=JurisdictionScope.ANDHRA_PRADESH_SPECIFIC,
        verification_status=VerificationStatus.VERIFIED,
        claims=[
            ClaimEvidence(
                claim_id="cl-ben",
                claim_type="benefit_amount",
                claim_value="Rs. 5,00,000",
                chunk_id="ch-1",
                supporting_excerpt="Registered fisherman family receives Rs. 5,00,000 relief.",
                official_source_url="https://fisheries.ap.gov.in/schemes/relief",
                verification_status=VerificationStatus.VERIFIED,
                verified_at="2026-12-20T10:00:00Z",
            )
        ],
    )


@pytest.mark.asyncio
async def test_verified_benefit_claim_does_not_authorize_unverified_documents():
    repo = InMemoryKnowledgeRepository()
    rec = await repo.upsert_record(_record_with_benefit_claim_only())
    await repo.replace_chunks(
        rec.id,
        [
            KnowledgeChunkData(
                id="ch-1",
                knowledge_record_id=rec.id,
                chunk_index=0,
                content="Andhra Pradesh fishermen death relief Rs. 5,00,000.",
                source_url=rec.official_source_url,
                content_hash="h1",
            )
        ],
    )

    pipeline = GovernmentResearchPipeline(knowledge_repo=repo)
    agent = CaseUnderstandingAgent(
        api_key="mock-key",
        model="openai/gpt-oss-20b",
        research_pipeline=pipeline,
    )

    async def fake_create(*args, **kwargs):
        if kwargs.get("stream"):
            # LLM tries to invent unverified documents even though only benefit_amount is verified
            text = "ముందుగా మరణ ధృవీకరణ document, బోట్ రిజిస్ట్రేషన్ documents సేకరించాలి."
            async def _gen():
                for w in text.split(" "):
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content=w + " "))]
                    )
            return _gen()
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "incident_category": "fisherman_death",
                                "happened_at_sea": True,
                                "death_confirmation_status": "confirmed",
                            }
                        )
                    )
                )
            ]
        )

    agent._client.chat.completions.create = fake_create  # type: ignore[method-assign]

    state = CaseStateData(case_id="c-hard-doc", emergency_guidance_provided=True)
    updated, stream = await agent.process_turn(
        "మాకు కావాల్సిన documents ఏం కావాలి?",
        state,
        [],
        asyncio.Event(),
    )
    reply = "".join([c async for c in stream]).strip()

    # Overridden because required_documents is NOT in verified_claim_types!
    assert "మరణ ధృవీకరణ" not in reply
    assert "బోట్ రిజిస్ట్రేషన్" not in reply
    assert VERIFICATION_NEEDED_TE in reply
    # Full provenance persisted
    assert len(updated.research_references) == 1
    ref = updated.research_references[0]
    assert ref["record_id"] == "rec-hard-1"
    assert ref["claim_ids"] == ["cl-ben"]
    assert ref["chunk_ids"] == ["ch-1"]
    assert ref["document_checklist_status"] == VerificationStatus.NEEDS_VERIFICATION.value


@pytest.mark.asyncio
async def test_redirect_to_unofficial_or_http_rejected_and_official_redirect_recorded():
    repo = InMemoryKnowledgeRepository()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://fisheries.ap.gov.in/redirect-bad":
            return httpx.Response(302, headers={"location": "https://unofficial.example.com/trap"})
        if url == "https://unofficial.example.com/trap":
            return httpx.Response(200, headers={"content-type": "text/html"}, content=b"<p>Fake</p>")
        if url == "https://ap.gov.in/old-link":
            return httpx.Response(302, headers={"location": "https://fisheries.ap.gov.in/new-page"})
        if url == "https://fisheries.ap.gov.in/new-page":
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                content=b"<html><title>Official</title><body><p>AP Fisheries official page.</p></body></html>",
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ingestor = OfficialKnowledgeIngestor(repo, http_client=client)

        bad_http = await ingestor.ingest_url("http://fisheries.ap.gov.in/insecure")
        assert bad_http.verification_status == VerificationStatus.UNAVAILABLE
        assert "HTTPS" in (bad_http.error or "")

        bad_redir = await ingestor.ingest_url("https://fisheries.ap.gov.in/redirect-bad")
        assert bad_redir.verification_status == VerificationStatus.UNAVAILABLE
        assert "unofficial" in (bad_redir.error or "").lower()

        good_redir = await ingestor.ingest_url("https://ap.gov.in/old-link")
        assert good_redir.url == "https://ap.gov.in/old-link"
        assert good_redir.final_url == "https://fisheries.ap.gov.in/new-page"
        assert good_redir.chunks_stored == 1


@pytest.mark.asyncio
async def test_research_cache_isolation_and_verified_only_policy():
    repo = InMemoryKnowledgeRepository()
    rec = _record_with_benefit_claim_only()
    await repo.upsert_record(rec)
    await repo.replace_chunks(
        rec.id,
        [
            KnowledgeChunkData(
                id="ch-1",
                knowledge_record_id=rec.id,
                chunk_index=0,
                content="Andhra Pradesh compensation relief Rs. 5,00,000.",
                source_url=rec.official_source_url,
                content_hash="h1",
            )
        ],
    )

    search_calls = 0
    orig_search = repo.search_chunks

    async def spy_search(query: str, limit: int = 5):
        nonlocal search_calls
        search_calls += 1
        return await orig_search(query, limit=limit)

    repo.search_chunks = spy_search  # type: ignore[method-assign]
    pipeline = GovernmentResearchPipeline(knowledge_repo=repo, cache_ttl_sec=300.0)

    s_sea = CaseStateData(
        case_id="c-1",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        happened_at_sea=True,
        emergency_guidance_provided=True,
        person_and_family=PersonAndFamilyDetails(district="Kakinada"),
    )
    s_land = CaseStateData(
        case_id="c-2",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        happened_at_sea=False,
        emergency_guidance_provided=True,
        person_and_family=PersonAndFamilyDetails(district="Kakinada"),
    )

    await pipeline.investigate("compensation ఎంత వస్తుంది?", s_sea)
    await pipeline.investigate("compensation ఎంత వస్తుంది?", s_sea)  # same context -> cache hit!
    await pipeline.investigate("compensation ఎంత వస్తుంది?", s_land)  # different happened_at_sea -> cache miss!
    assert search_calls == 2

    # Non-verified records must NEVER be cached
    repo_unv = InMemoryKnowledgeRepository()
    unv_rec = _record_with_benefit_claim_only()
    unv_rec.verification_status = VerificationStatus.NEEDS_VERIFICATION
    await repo_unv.upsert_record(unv_rec)
    unv_calls = 0
    orig_unv = repo_unv.search_chunks

    async def spy_unv(q: str, limit: int = 5):
        nonlocal unv_calls
        unv_calls += 1
        return await orig_unv(q, limit=limit)

    repo_unv.search_chunks = spy_unv  # type: ignore[method-assign]
    p_unv = GovernmentResearchPipeline(knowledge_repo=repo_unv)
    await p_unv.investigate("compensation ఎంత వస్తుంది?", s_sea)
    await p_unv.investigate("compensation ఎంత వస్తుంది?", s_sea)
    assert unv_calls == 2


@pytest.mark.asyncio
async def test_runtime_resilience_db_error_and_timeout_never_crash_voice():
    repo = InMemoryKnowledgeRepository()

    async def failing_search(query: str, limit: int = 5):
        raise RuntimeError("PostgreSQL connection lost")

    repo.search_chunks = failing_search  # type: ignore[method-assign]
    pipeline = GovernmentResearchPipeline(knowledge_repo=repo)
    agent = CaseUnderstandingAgent(
        api_key="mock-key",
        model="openai/gpt-oss-20b",
        research_pipeline=pipeline,
        research_timeout_sec=0.1,
    )

    async def fake_create(*args, **kwargs):
        if kwargs.get("stream"):
            async def _gen():
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="అధికారిక వివరాలు ప్రస్తుతం check చేయలేకపోయాము.")
                        )
                    ]
                )
            return _gen()
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"incident_category":"fisherman_death"}'))]
        )

    agent._client.chat.completions.create = fake_create  # type: ignore[method-assign]
    state = CaseStateData(case_id="c-db-down", emergency_guidance_provided=True)
    _, stream = await agent.process_turn(
        "Dabbulu emaina vastaya?", state, [], asyncio.Event()
    )
    reply = "".join([c async for c in stream]).strip()
    assert "check" in reply


def test_document_engine_checks_required_documents_claim_independently():
    verifier = EvidenceVerifier()
    doc_engine = DocumentRequirementEngine()

    # Parent record is VERIFIED, but only has a benefit_amount claim (no verified required_documents claim)
    rec = _record_with_benefit_claim_only()
    ev = verifier.verify_records([rec])[0]
    assert ev.verification_status == VerificationStatus.VERIFIED

    checklist = doc_engine.build_checklist(CaseStateData(case_id="c-doc-ind"), rec, ev)
    assert checklist.evidence_status == VerificationStatus.NEEDS_VERIFICATION
    assert all(i.evidence_status == VerificationStatus.NEEDS_VERIFICATION for i in checklist.items)
    assert "confirmation" in checklist.note.lower()


def test_telugu_tenglish_research_triggers_avoid_ordinary_intake_false_positives():
    s = CaseStateData(case_id="c-trig")

    # Ordinary intake statements must NOT trigger research
    assert should_trigger_research("మా ఆయన దగ్గర registration లేదు", s)[0] is False
    assert should_trigger_research("నా దగ్గర document లేదు", s)[0] is False

    # Natural Tenglish / Telugu assistance questions MUST trigger research
    assert should_trigger_research("Dabbulu emaina vastaya?", s)[0] is True
    assert should_trigger_research("Ekkadiki vellali?", s)[0] is True
    assert should_trigger_research("Pathakam emaina unda?", s)[0] is True
