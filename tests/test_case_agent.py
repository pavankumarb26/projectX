import httpx
import pytest
from groq import RateLimitError

from backend.models.case import (
    CaseStateData,
    DeathConfirmationStatus,
    IncidentCategory,
    UrgencyLevel,
    VerificationSource,
)
from backend.services.case_agent import (
    CaseUnderstandingAgent,
    ExtractedTurnUpdate,
    apply_extracted_update,
)
from backend.services.llm_service import RATE_LIMIT_FALLBACK_TE
from backend.services.case_repository import InMemoryCaseRepository
from backend.services.research_interface import (
    PHASE_3_RESEARCH_TOOLS,
    request_scheme_research,
)


def test_fisherman_death_question_progression_and_source_tracking():
    state = CaseStateData(case_id="case-1")
    u1 = ExtractedTurnUpdate(incident_category=IncidentCategory.FISHERMAN_DEATH)
    s1 = apply_extracted_update(state, u1)

    assert s1.incident_category == IncidentCategory.FISHERMAN_DEATH
    assert s1.urgency == UrgencyLevel.HIGH
    assert s1.next_question_key == "death_confirmation_status"
    assert (
        s1.known_facts["incident_category"].source == VerificationSource.FAMILY_REPORTED
    )

    u2 = ExtractedTurnUpdate(
        death_confirmation_status=DeathConfirmationStatus.BODY_RECOVERED
    )
    s2 = apply_extracted_update(s1, u2)
    assert s2.next_question_key == "happened_at_sea"

    u3 = ExtractedTurnUpdate(happened_at_sea=True)
    s3 = apply_extracted_update(s2, u3)
    assert s3.next_question_key == "incident_date"


def test_missing_at_sea_sets_emergency_urgency():
    state = CaseStateData(case_id="case-2")
    s1 = apply_extracted_update(
        state, ExtractedTurnUpdate(incident_category=IncidentCategory.MISSING_AT_SEA)
    )
    assert s1.urgency == UrgencyLevel.EMERGENCY
    assert s1.next_question_key == "authorities_notified"


def test_unknown_registration_not_reasked():
    state = CaseStateData(case_id="case-3")
    s1 = apply_extracted_update(
        state,
        ExtractedTurnUpdate(
            incident_category=IncidentCategory.FISHERMAN_DEATH,
            happened_at_sea=True,
            death_confirmation_status=DeathConfirmationStatus.CONFIRMED,
            incident_date="2026-12-25",
            incident_location="Visakhapatnam",
            authorities_notified=True,
            district="Visakhapatnam",
        ),
    )
    assert s1.next_question_key == "registration.is_registered"

    s2 = apply_extracted_update(s1, ExtractedTurnUpdate(is_registered="unknown"))
    assert s2.registration.is_registered == "unknown"
    assert "registration.is_registered" in s2.known_facts
    assert s2.next_question_key == "documents_available"


def test_conflict_detection_flags_next_question():
    state = CaseStateData(case_id="case-4")
    s1 = apply_extracted_update(
        state,
        ExtractedTurnUpdate(
            incident_category=IncidentCategory.FISHERMAN_DEATH,
            happened_at_sea=True,
        ),
    )
    s2 = apply_extracted_update(s1, ExtractedTurnUpdate(happened_at_sea=False))

    assert len(s2.conflicting_information) == 1
    c = s2.conflicting_information[0]
    assert c.field_name == "happened_at_sea"
    assert c.previous_value is True
    assert c.new_value is False
    assert s2.next_question_key == "resolve_conflict:happened_at_sea"


def test_phase_3_research_tools_do_not_fabricate_data():
    assert len(PHASE_3_RESEARCH_TOOLS) == 5
    res = request_scheme_research.invoke(
        {"incident_category": "fisherman_death", "district": "Visakhapatnam"}
    )
    assert res["status"] == "pending_phase_3_verification"


@pytest.mark.asyncio
async def test_case_repository_persistence_and_resume():
    repo = InMemoryCaseRepository()
    created = await repo.create_case("case-persist-1")
    updated = apply_extracted_update(
        created,
        ExtractedTurnUpdate(
            incident_category=IncidentCategory.FISHERMAN_DEATH,
            happened_at_sea=True,
            incident_location="Kakinada",
        ),
    )
    await repo.append_turn(
        case_id=created.case_id,
        session_id="sess-1",
        user_text="మా ఆయన సముద్రంలో చనిపోయారు, కాకినాడ దగ్గర.",
        assistant_text="చాలా బాధాకరం అండీ.",
        updated_state=updated,
    )

    loaded = await repo.get_case("case-persist-1")
    history = await repo.get_case_history("case-persist-1")
    assert loaded is not None
    assert loaded.incident_location == "Kakinada"
    assert "happened_at_sea" in loaded.known_facts
    assert len(history) == 2


@pytest.mark.asyncio
async def test_rate_limit_429_handled_gracefully_without_retry():
    agent = CaseUnderstandingAgent(api_key="test-key", model="openai/gpt-oss-20b")
    assert agent._client is not None
    assert agent._client.max_retries == 0

    call_count = 0

    async def fake_create(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        resp = httpx.Response(429, request=req)
        raise RateLimitError("rate limit exceeded", response=resp, body=None)

    agent._client.chat.completions.create = fake_create  # type: ignore[method-assign]

    import asyncio
    state = CaseStateData(case_id="case-429")
    updated, stream = await agent.process_turn(
        user_text="మా ఆయన సముద్రంలో చనిపోయారు.",
        case_state=state,
        history=[],
        cancel_event=asyncio.Event(),
    )
    chunks = [c async for c in stream]
    assert "".join(chunks) == RATE_LIMIT_FALLBACK_TE
    assert call_count == 1  # No second Groq call or retry loop on 429
