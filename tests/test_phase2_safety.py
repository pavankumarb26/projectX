"""
Local mocked tests for Phase 2 Conversation Intelligence & Incident Safety.
Does NOT call live Groq or Sarvam APIs (zero API credits consumed).
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from backend.models.case import (
    CaseStateData,
    DeathConfirmationStatus,
    IncidentCategory,
    UrgencyLevel,
    VerificationSource,
)
from backend.models.voice import ConversationTurn
from backend.services.case_agent import (
    CaseUnderstandingAgent,
    ExtractedTurnUpdate,
    apply_extracted_update,
    is_ambiguous_location,
    is_unknown_reply,
)
from backend.services.llm_service import SYSTEM_PROMPT, sanitize_voice_text


def _mock_agent(extraction_payloads: list[dict], reply_texts: list[str]) -> CaseUnderstandingAgent:
    """Create a CaseUnderstandingAgent with mocked AsyncGroq responses (0 API calls)."""
    agent = CaseUnderstandingAgent(api_key="mock-key", model="openai/gpt-oss-20b")
    extract_iter = iter(extraction_payloads)
    reply_iter = iter(reply_texts)

    async def fake_create(*args, **kwargs):
        if kwargs.get("stream"):
            text = next(reply_iter)

            async def _gen():
                for part in text.split(" "):
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content=part + " "))]
                    )

            return _gen()

        payload = next(extract_iter)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))
                )
            ]
        )

    agent._client.chat.completions.create = fake_create  # type: ignore[method-assign]
    return agent


def test_confirmed_death_remains_family_reported_and_prioritizes_safety():
    s0 = CaseStateData(case_id="c-confirmed")
    s1 = apply_extracted_update(
        s0,
        ExtractedTurnUpdate(
            incident_category=IncidentCategory.FISHERMAN_DEATH,
            death_confirmation_status=DeathConfirmationStatus.BODY_RECOVERED,
            happened_at_sea=True,
        ),
    )
    assert s1.death_confirmation_status == DeathConfirmationStatus.BODY_RECOVERED
    assert s1.known_facts["death_confirmation_status"].source == VerificationSource.FAMILY_REPORTED
    assert s1.next_question_key == "incident_date"


def test_missing_fisherman_sets_emergency_and_prioritizes_authorities():
    s0 = CaseStateData(case_id="c-missing")
    s1 = apply_extracted_update(
        s0,
        ExtractedTurnUpdate(
            incident_category=IncidentCategory.MISSING_AT_SEA,
            death_confirmation_status=DeathConfirmationStatus.MISSING_PRESUMED_ALIVE,
            happened_at_sea=True,
        ),
    )
    assert s1.urgency == UrgencyLevel.EMERGENCY
    assert s1.death_confirmation_status != DeathConfirmationStatus.CONFIRMED
    assert s1.next_question_key == "authorities_notified"


def test_unconfirmed_death_is_emergency_and_asks_confirmation_first():
    s0 = CaseStateData(case_id="c-unconfirmed")
    s1 = apply_extracted_update(
        s0,
        ExtractedTurnUpdate(
            incident_category=IncidentCategory.FISHERMAN_DEATH,
            death_confirmation_status=DeathConfirmationStatus.UNCONFIRMED,
            happened_at_sea=True,
            incident_date="yesterday",
        ),
    )
    assert s1.urgency == UrgencyLevel.EMERGENCY
    assert s1.next_question_key == "death_confirmation_status"


def test_accident_with_unknown_condition_asks_condition_first():
    s0 = CaseStateData(case_id="c-acc-unknown")
    s1 = apply_extracted_update(
        s0,
        ExtractedTurnUpdate(
            incident_category=IncidentCategory.FISHING_ACCIDENT_INJURY,
            death_confirmation_status=DeathConfirmationStatus.UNCONFIRMED,
            happened_at_sea=True,
        ),
    )
    assert s1.urgency == UrgencyLevel.EMERGENCY
    assert s1.next_question_key == "death_confirmation_status"


def test_ambiguous_location_detected_and_flagged_for_clarification():
    assert is_ambiguous_location("Visakhapatnam")
    assert is_ambiguous_location("విశాఖపట్నం")
    s0 = CaseStateData(case_id="c-ambig")
    s1 = apply_extracted_update(
        s0,
        ExtractedTurnUpdate(
            incident_category=IncidentCategory.FISHERMAN_DEATH,
            death_confirmation_status=DeathConfirmationStatus.CONFIRMED,
            happened_at_sea=True,
            incident_date="2026-12-25",
            incident_location="Visakhapatnam",
            authorities_notified=True,
            district="Visakhapatnam",
            is_registered=True,
            documents_available=["Aadhaar"],
        ),
    )
    assert s1.next_question_key == "incident_location"
    assert "Visakhapatnam" in (s1.next_question_reason or "")


def test_unknown_registration_and_nakela_telustundi_not_repeated():
    assert is_unknown_reply("నాకెలా తెలుస్తుంది?")
    assert is_unknown_reply("గుర్తులేదు")
    assert is_unknown_reply("I don't know")

    s0 = CaseStateData(case_id="c-unknown-reg")
    s1 = apply_extracted_update(
        s0,
        ExtractedTurnUpdate(
            incident_category=IncidentCategory.FISHERMAN_DEATH,
            death_confirmation_status=DeathConfirmationStatus.CONFIRMED,
            happened_at_sea=True,
            incident_date="2026-12-25",
            incident_location="Kakinada Harbour",
            authorities_notified=True,
            district="Kakinada",
        ),
    )
    assert s1.next_question_key == "registration.is_registered"

    # User says "నాకెలా తెలుస్తుంది?" without explicitly setting is_registered in JSON
    s2 = apply_extracted_update(
        s1,
        ExtractedTurnUpdate(user_does_not_know_last_question=True),
        user_text="నాకెలా తెలుస్తుంది?",
    )
    assert s2.registration.is_registered == "unknown"
    assert s2.known_facts["registration.is_registered"].value == "unknown"
    assert s2.next_question_key == "documents_available"
    assert "registration.is_registered" not in s2.missing_information


def test_out_of_order_information_skips_answered_questions():
    s0 = CaseStateData(case_id="c-ooo")
    # User provides category, confirmation, sea, date, location, and registration all at once
    s1 = apply_extracted_update(
        s0,
        ExtractedTurnUpdate(
            incident_category=IncidentCategory.FISHERMAN_DEATH,
            death_confirmation_status=DeathConfirmationStatus.BODY_RECOVERED,
            happened_at_sea=True,
            incident_date="మొన్న",
            incident_location="నిజాంపట్నం హార్బర్",
            is_registered=True,
        ),
    )
    assert "incident_date" not in s1.missing_information
    assert "incident_location" not in s1.missing_information
    assert "registration.is_registered" not in s1.missing_information
    assert s1.next_question_key == "authorities_notified"


@pytest.mark.asyncio
async def test_mocked_telugu_tenglish_flow_no_repeated_questions():
    agent = _mock_agent(
        extraction_payloads=[
            {
                "incident_category": "fisherman_death",
                "death_confirmation_status": "confirmed",
                "happened_at_sea": True,
                "incident_location": "Machilipatnam Harbour",
            },
            {
                "user_does_not_know_last_question": True,
            },
        ],
        reply_texts=[
            "చాలా బాధాకరం. ఇది ఎప్పుడు జరిగింది?",
            "పర్లేదు, దాని గురించి తర్వాత మనం check చేద్దాం. పోలీసులకు సమాచారం ఇచ్చారా?",
        ],
    )

    state = CaseStateData(case_id="c-mock-flow")
    history: list[ConversationTurn] = []

    state1, stream1 = await agent.process_turn(
        "Sir, maa husband sea lo boat meeda chanipoyaru, Machilipatnam harbour daggara.",
        state,
        history,
        asyncio.Event(),
    )
    reply1 = "".join([c async for c in stream1]).strip()
    assert state1.next_question_key == "incident_date"
    assert "ఎప్పుడు జరిగింది" in reply1

    history.extend([
        ConversationTurn(role="user", content="..."),
        ConversationTurn(role="assistant", content=reply1),
    ])

    state2, stream2 = await agent.process_turn(
        "నాకెలా తెలుస్తుంది?",
        state1,
        history,
        asyncio.Event(),
    )
    reply2 = "".join([c async for c in stream2]).strip()
    assert state2.known_facts["incident_date"].value == "unknown"
    assert state2.next_question_key == "authorities_notified"
    assert "ఎప్పుడు జరిగింది" not in reply2


def test_no_unsupported_government_instructions_in_prompt_and_sanitizer():
    assert "Aadhaar alone is sufficient" in SYSTEM_PROMPT
    assert "NEVER invent document requirements" in SYSTEM_PROMPT
    assert "Do NOT repeat \"అండీ\"" in SYSTEM_PROMPT
    assert sanitize_voice_text("ఇది ఎప్పుడెప్పుడు జరిగింది?") == "ఇది ఎప్పుడు జరిగింది?"
