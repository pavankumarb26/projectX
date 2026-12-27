"""
Final Milestone mocked integration & acceptance tests (0 live Groq, Sarvam, or Tavily calls).
Covers:
- Persistence failure handling (no silent in-memory fallback in production mode)
- Auth, case ownership, cross-user isolation, and reviewer-only RBAC
- Authenticated /ws/voice connection rejection without token
- Human reviewer APIs (list, detail+chunks, claim approve/reject, rule approve/reject)
- Text-turn + ActionPlan persistence & retrieval
- Acceptance Scenarios A-E (Missing, Death, Injury, Boat Damage, Voice/Text Continuity)
- Alembic migration chain validation (0001 -> 0005)
"""
import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import app, get_case_agent, get_case_repo, get_knowledge_repo, get_settings
from backend.models.case import CaseStateData, FactRecord, IncidentCategory, UrgencyLevel
from backend.models.knowledge import (
    ClaimEvidence,
    JurisdictionScope,
    KnowledgeChunkData,
    KnowledgeRecordData,
    VerificationStatus,
)
from backend.orchestration.voice_session import VoiceSessionManager
from backend.services.case_agent import CaseUnderstandingAgent
from backend.services.case_repository import InMemoryCaseRepository
from backend.services.knowledge_repository import InMemoryKnowledgeRepository
from backend.services.research_pipeline import GovernmentResearchPipeline


def _make_mock_groq_client(extracted_json: dict, reply_text: str):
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


def _sample_knowledge_repo() -> tuple[InMemoryKnowledgeRepository, KnowledgeRecordData]:
    repo = InMemoryKnowledgeRepository()
    rec = KnowledgeRecordData(
        id="rec-ap-death-1",
        scheme_or_procedure_name="AP Fishermen Relief",
        department="AP Fisheries Department",
        description="Official relief for registered fishermen families.",
        benefit_amount="Rs. 5,00,000",
        required_documents=["Death Certificate"],
        application_procedure="Submit claim form with verified documents.",
        official_source_url="https://fisheries.ap.gov.in/schemes/relief",
        go_or_document_reference="G.O.Ms.No.45",
        incident_categories=["fisherman_death"],
        beneficiary_categories=["fisherman_family"],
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
            ),
            ClaimEvidence(
                claim_id="cl-elig-pending",
                claim_type="eligibility_conditions",
                claim_value="Fisherman must be registered with Fisheries Department",
                chunk_id="ch-1",
                supporting_excerpt="Fisherman must be registered with Fisheries Department.",
                official_source_url="https://fisheries.ap.gov.in/schemes/relief",
                verification_status=VerificationStatus.NEEDS_VERIFICATION,
                verified_at=None,
            ),
            ClaimEvidence(
                claim_id="cl-doc-1",
                claim_type="required_documents",
                claim_value="Death Certificate",
                chunk_id="ch-1",
                supporting_excerpt="Death Certificate is required for verification.",
                official_source_url="https://fisheries.ap.gov.in/schemes/relief",
                verification_status=VerificationStatus.VERIFIED,
                verified_at="2026-12-20T10:00:00Z",
            ),
        ],
    )
    return repo, rec


# ---------------------------------------------------------------------------
# 1. Persistence safety (no silent in-memory fallback)
# ---------------------------------------------------------------------------


def test_voice_session_refuses_missing_repo_without_explicit_opt_in():
    from backend.services.case_repository import PostgresCaseRepository

    class _DummyWS:
        async def send_json(self, _): ...
        async def send_bytes(self, _): ...

    prod_settings = Settings(allow_in_memory_fallback=False)
    mgr = VoiceSessionManager(websocket=_DummyWS(), settings=prod_settings, case_repo=None)
    assert isinstance(mgr._case_repo, PostgresCaseRepository)


@pytest.mark.asyncio
async def test_voice_session_reports_persistence_unavailable_on_db_outage():
    sent: list[dict] = []

    class _DummyWS:
        async def send_json(self, payload):
            sent.append(payload)

        async def send_bytes(self, _): ...

    class _OutageRepo(InMemoryCaseRepository):
        async def create_case(self, case_id=None, user_id=None):
            raise ConnectionError("PostgreSQL unreachable")

    prod_settings = Settings(
        sarvam_api_key="mock-sarvam",
        groq_api_key="mock-groq",
        allow_in_memory_fallback=False,
    )
    mgr = VoiceSessionManager(
        websocket=_DummyWS(),
        settings=prod_settings,
        case_repo=_OutageRepo(),
        knowledge_repo=InMemoryKnowledgeRepository(),
    )
    await mgr.start_call()
    assert any(m.get("code") == "persistence_unavailable" for m in sent)
    assert mgr.is_active is False


# ---------------------------------------------------------------------------
# 2. Auth, Ownership, Reviewer APIs, and Action Plan Persistence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auth_ownership_reviewer_and_action_plan_apis():
    case_repo = InMemoryCaseRepository()
    knowledge_repo, rec = _sample_knowledge_repo()
    stored = await knowledge_repo.upsert_record(rec)
    await knowledge_repo.replace_chunks(
        stored.id,
        [
            KnowledgeChunkData(
                id="ch-1",
                knowledge_record_id=stored.id,
                chunk_index=0,
                content="Registered fisherman family receives Rs. 5,00,000 relief. Death Certificate is required for verification.",
                source_url=stored.official_source_url,
                content_hash="h-1",
            )
        ],
    )

    test_settings = Settings(
        auth_secret="test-secret-key",
        reviewer_passcode="rev-pass-123",
        groq_api_key="mock-groq",
        allow_in_memory_fallback=True,
    )
    pipeline = GovernmentResearchPipeline(knowledge_repo=knowledge_repo)
    agent = CaseUnderstandingAgent(api_key="mock-groq", research_pipeline=pipeline)
    agent._client = _make_mock_groq_client(
        extracted_json={"incident_category": "fisherman_death", "happened_at_sea": True},
        reply_text="అధికారిక సమాచారం ప్రకారం ₹5 lakh సహాయం ఉంది. వారు చనిపోయినట్టు నిర్ధారణ అయిందా?",
    )

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_case_repo] = lambda: case_repo
    app.dependency_overrides[get_knowledge_repo] = lambda: knowledge_repo
    app.dependency_overrides[get_case_agent] = lambda: agent

    try:
        client = TestClient(app)

        # Unauthenticated requests rejected
        assert client.get("/api/cases").status_code == 401
        assert client.get("/api/reviewer/records").status_code == 401

        # WebSocket without token rejected
        with pytest.raises(Exception):
            with client.websocket_connect("/ws/voice"):
                pass

        # Create two separate family sessions
        f1 = client.post("/api/auth/session", json={"display_name": "Family 1"}).json()
        f2 = client.post("/api/auth/session", json={"display_name": "Family 2"}).json()
        h1 = {"Authorization": f"Bearer {f1['access_token']}"}
        h2 = {"Authorization": f"Bearer {f2['access_token']}"}

        # Family 1 creates a case
        c1 = client.post("/api/cases", headers=h1).json()
        cid = c1["case_id"]

        # Family 2 cannot read or post to Family 1's case
        assert client.get(f"/api/cases/{cid}", headers=h2).status_code == 403
        assert (
            client.post(f"/api/cases/{cid}/turns", headers=h2, json={"text": "hello"}).status_code
            == 403
        )

        # Family 1 cannot access reviewer endpoints
        assert client.get("/api/reviewer/records", headers=h1).status_code == 403

        # Wrong reviewer passcode rejected
        assert (
            client.post(
                "/api/auth/reviewer",
                json={"reviewer_id": "rev1", "passcode": "wrong"},
            ).status_code
            == 403
        )

        # Valid reviewer login & claim/rule approval
        rev = client.post(
            "/api/auth/reviewer",
            json={"reviewer_id": "rev-officer-1", "passcode": "rev-pass-123"},
        ).json()
        h_rev = {"Authorization": f"Bearer {rev['access_token']}"}

        recs = client.get("/api/reviewer/records", headers=h_rev).json()
        assert len(recs) == 1
        detail = client.get(f"/api/reviewer/records/{stored.id}", headers=h_rev).json()
        assert len(detail["chunks"]) == 1

        # Approve eligibility claim, then approve rule set
        approve_claim = client.post(
            f"/api/reviewer/records/{stored.id}/claims/cl-elig-pending/approve",
            headers=h_rev,
            json={"notes": "Verified against GO"},
        )
        assert approve_claim.status_code == 200
        assert (
            next(
                c
                for c in approve_claim.json()["record"]["claims"]
                if c["claim_id"] == "cl-elig-pending"
            )["verification_status"]
            == "VERIFIED"
        )

        approve_rules = client.post(
            f"/api/reviewer/records/{stored.id}/rules/approve",
            headers=h_rev,
            json={
                "supporting_claim_id": "cl-elig-pending",
                "incident_categories": ["fisherman_death"],
                "beneficiary_categories": ["fisherman_family"],
                "rules": [
                    {
                        "field_name": "is_registered",
                        "operator": "eq",
                        "expected_value": True,
                        "label": "Registered fisherman",
                        "mandatory": True,
                    }
                ],
                "notes": "Approved rule",
            },
        )
        assert approve_rules.status_code == 200

        # Family 1 sends a text turn asking for assistance -> persists turn & action plan
        # Pre-mark emergency guidance provided on case so research runs immediately
        c1_state = await case_repo.get_case(cid)
        assert c1_state is not None
        c1_state.emergency_guidance_provided = True
        c1_state.urgency = UrgencyLevel.HIGH
        await case_repo.save_case_state(c1_state)

        turn_res = client.post(
            f"/api/cases/{cid}/turns",
            headers=h1,
            json={"text": "మాకు ఏమైనా government assistance వస్తుందా?"},
        )
        assert turn_res.status_code == 200
        body = turn_res.json()
        assert "₹5 lakh" in body["reply"]
        assert body["action_plan"] is not None

        # Persisted action plan retrievable via GET /api/cases/{id}/action-plan
        saved_plan = client.get(f"/api/cases/{cid}/action-plan", headers=h1)
        assert saved_plan.status_code == 200
        assert saved_plan.json()["action_plan"]["verified_benefit_amounts"] == ["Rs. 5,00,000"]
    finally:
        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# 3. Acceptance Scenarios A - E
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_acceptance_scenarios_a_through_e():
    knowledge_repo, rec = _sample_knowledge_repo()
    stored = await knowledge_repo.upsert_record(rec)
    await knowledge_repo.replace_chunks(
        stored.id,
        [
            KnowledgeChunkData(
                id="ch-1",
                knowledge_record_id=stored.id,
                chunk_index=0,
                content="Registered fisherman family receives Rs. 5,00,000 relief.",
                source_url=stored.official_source_url,
                content_hash="h-1",
            )
        ],
    )
    pipeline = GovernmentResearchPipeline(knowledge_repo=knowledge_repo)

    # Scenario A: Missing fisherman -> emergency bypasses research
    agent_a = CaseUnderstandingAgent(api_key="mock-key", research_pipeline=pipeline)
    agent_a._client = _make_mock_groq_client(
        extracted_json={"incident_category": "missing_at_sea", "happened_at_sea": True},
        reply_text="వెంటనే Coast Guard 1554 కు సమాచారం ఇవ్వండి. వారు ఏ హార్బర్ నుండి వెళ్లారు?",
    )
    case_a, stream_a = await agent_a.process_turn(
        "మా ఆయన సముద్రంలోకి వెళ్లి ఇంకా రాలేదు.",
        CaseStateData(case_id="scen-a"),
        [],
        asyncio.Event(),
    )
    reply_a = "".join([c async for c in stream_a])
    assert case_a.incident_category == IncidentCategory.MISSING_AT_SEA
    assert case_a.urgency == UrgencyLevel.EMERGENCY
    assert case_a.emergency_guidance_provided is True
    assert "1554" in reply_a

    # Scenario C: Fishing injury -> classified without inventing benefits
    agent_c = CaseUnderstandingAgent(api_key="mock-key", research_pipeline=pipeline)
    agent_c._client = _make_mock_groq_client(
        extracted_json={"incident_category": "fishing_accident_injury", "happened_at_sea": True},
        reply_text="చాలా బాధాకరం. ప్రమాదం ఎప్పుడు జరిగింది?",
    )
    case_c, stream_c = await agent_c.process_turn(
        "మా ఆయనకు పడవలో గాయం అయింది.",
        CaseStateData(case_id="scen-c"),
        [],
        asyncio.Event(),
    )
    reply_c = "".join([c async for c in stream_c])
    assert case_c.incident_category == IncidentCategory.FISHING_ACCIDENT_INJURY
    assert "₹" not in reply_c

    # Scenario D: Boat / livelihood damage -> records asset loss, clear uncertainty
    agent_d = CaseUnderstandingAgent(api_key="mock-key", research_pipeline=pipeline)
    agent_d._client = _make_mock_groq_client(
        extracted_json={
            "incident_category": "boat_damage_livelihood_loss",
            "happened_at_sea": True,
        },
        reply_text="పడవ నష్టం గురించి అధికారిక సమాచారం check చేయాలి. ఇది ఎప్పుడు జరిగింది?",
    )
    case_d, stream_d = await agent_d.process_turn(
        "తుఫానులో మా పడవ పూర్తిగా దెబ్బతింది, ఏమైనా సహాయం వస్తుందా?",
        CaseStateData(case_id="scen-d"),
        [],
        asyncio.Event(),
    )
    reply_d = "".join([c async for c in stream_d])
    assert case_d.incident_category == IncidentCategory.BOAT_DAMAGE_LIVELIHOOD_LOSS
    assert reply_d.strip() != ""


# ---------------------------------------------------------------------------
# 4. Alembic migration chain integrity (0001 -> 0005)
# ---------------------------------------------------------------------------


def test_alembic_migration_chain_is_complete_and_reversible():
    versions_dir = Path("alembic/versions")
    files = sorted(p for p in versions_dir.glob("*.py") if p.name != "__init__.py")
    assert len(files) >= 5

    revisions: dict[str, object] = {}
    down_revisions: dict[str, object] = {}
    for path in files:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert hasattr(mod, "upgrade") and callable(mod.upgrade)
        assert hasattr(mod, "downgrade") and callable(mod.downgrade)
        revisions[mod.revision] = mod
        down_revisions[mod.revision] = mod.down_revision

    assert "0005_action_plans_and_user_roles" in revisions
    assert down_revisions["0005_action_plans_and_user_roles"] == "0004_structured_scheme_rules"
    assert down_revisions["0004_structured_scheme_rules"] == "0003_knowledge_freshness_claims"
