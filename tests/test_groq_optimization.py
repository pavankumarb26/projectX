"""
Mocked tests for Groq API request optimization (0 live Groq or Sarvam API calls).
Covers:
- Greeting with no active case (0 LLM calls)
- Greeting during an active case (1 LLM call, case preserved)
- Unknown answer with pending question (1 LLM call)
- Unknown answer without pending question (2 LLM calls)
- Duplicate transcript within same session (deduplicated)
- Identical speech in separate sessions (both processed)
- Emergency guidance token budget (420 vs 320) & long Telugu response
- Case memory preservation
- Groq 429 fallback
- Fact-bearing turn call count & compact prompt/history budget (2 LLM calls)
"""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from groq import RateLimitError

from backend.config import Settings
from backend.models.case import (
    CaseStateData,
    DeathConfirmationStatus,
    FactRecord,
    IncidentCategory,
    UrgencyLevel,
    VerificationSource,
)
from backend.models.voice import ConversationTurn
from backend.orchestration.voice_session import VoiceSessionManager
from backend.services.case_agent import GREETING_REPLY_TE, CaseUnderstandingAgent
from backend.services.llm_service import RATE_LIMIT_FALLBACK_TE
from backend.services.sarvam_stt import STTEvent


def _attach_spy_groq(
    agent: CaseUnderstandingAgent,
    extraction_payload: dict | None = None,
    reply_text: str = "సరే అండీ, ఇది ఎప్పుడు జరిగింది?",
):
    calls: list[dict] = []

    async def fake_create(*args, **kwargs):
        calls.append(kwargs)
        if kwargs.get("stream"):
            async def _gen():
                for word in reply_text.split(" "):
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content=word + " "))]
                    )
            return _gen()
        payload = extraction_payload or {}
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))
                )
            ]
        )

    agent._client.chat.completions.create = fake_create  # type: ignore[method-assign]
    return calls


@pytest.mark.asyncio
async def test_greeting_with_no_active_case_uses_zero_llm_calls():
    agent = CaseUnderstandingAgent(api_key="mock-key", model="openai/gpt-oss-20b")
    calls = _attach_spy_groq(agent)

    state = CaseStateData(case_id="c-greet-empty")
    updated, stream = await agent.process_turn("నమస్కారం", state, [], asyncio.Event())
    reply = "".join([c async for c in stream]).strip()

    assert len(calls) == 0
    assert reply == GREETING_REPLY_TE
    assert updated.incident_category == IncidentCategory.UNKNOWN


@pytest.mark.asyncio
async def test_greeting_during_active_case_uses_one_call_and_preserves_state():
    agent = CaseUnderstandingAgent(api_key="mock-key", model="openai/gpt-oss-20b")
    calls = _attach_spy_groq(
        agent,
        reply_text="నమస్కారం! మీ కేసు వివరాలు నా దగ్గర ఉన్నాయి. ఇది ఎప్పుడు జరిగింది?",
    )

    state = CaseStateData(
        case_id="c-greet-active",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        urgency=UrgencyLevel.HIGH,
        known_facts={
            "incident_category": FactRecord(
                field_name="incident_category",
                value="fisherman_death",
                source=VerificationSource.FAMILY_REPORTED,
            )
        },
        next_question_key="incident_date",
    )
    history = [
        ConversationTurn(role="user", content="మా ఆయన చనిపోయారు."),
        ConversationTurn(role="assistant", content="చాలా బాధాకరం. ఇది ఎప్పుడు జరిగింది?"),
    ]

    updated, stream = await agent.process_turn("హలో", state, history, asyncio.Event())
    reply = "".join([c async for c in stream]).strip()

    assert len(calls) == 1
    assert calls[0]["stream"] is True
    assert updated.incident_category == IncidentCategory.FISHERMAN_DEATH
    assert "incident_category" in updated.known_facts
    assert "ఎప్పుడు జరిగింది" in reply


@pytest.mark.asyncio
async def test_unknown_answer_with_pending_question_uses_one_llm_call():
    agent = CaseUnderstandingAgent(api_key="mock-key", model="openai/gpt-oss-20b")
    calls = _attach_spy_groq(
        agent,
        reply_text="పర్లేదు, తర్వాత మనం check చేద్దాం. పోలీసులకు సమాచారం ఇచ్చారా?",
    )

    state = CaseStateData(
        case_id="c-unk-pending",
        incident_category=IncidentCategory.FISHERMAN_DEATH,
        death_confirmation_status=DeathConfirmationStatus.CONFIRMED,
        happened_at_sea=True,
        known_facts={
            "incident_category": FactRecord(field_name="incident_category", value="fisherman_death"),
            "death_confirmation_status": FactRecord(field_name="death_confirmation_status", value="confirmed"),
            "happened_at_sea": FactRecord(field_name="happened_at_sea", value=True),
        },
        next_question_key="incident_date",
    )

    updated, stream = await agent.process_turn("నాకెలా తెలుస్తుంది?", state, [], asyncio.Event())
    _ = "".join([c async for c in stream])

    assert len(calls) == 1
    assert calls[0]["stream"] is True
    assert updated.known_facts["incident_date"].value == "unknown"
    assert updated.next_question_key == "incident_location"


@pytest.mark.asyncio
async def test_unknown_answer_without_pending_question_uses_two_llm_calls():
    agent = CaseUnderstandingAgent(api_key="mock-key", model="openai/gpt-oss-20b")
    calls = _attach_spy_groq(
        agent,
        extraction_payload={},
        reply_text="పర్లేదు, ఏం జరిగిందో చిన్నగా చెప్పగలరా?",
    )

    state = CaseStateData(
        case_id="c-unk-none",
        incident_category=IncidentCategory.UNKNOWN,
        next_question_key="incident_category",
    )

    _, stream = await agent.process_turn("తెలియదు", state, [], asyncio.Event())
    _ = "".join([c async for c in stream])

    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 480
    assert calls[1]["stream"] is True


@pytest.mark.asyncio
async def test_duplicate_transcript_same_session_vs_separate_sessions():
    settings = Settings(
        sarvam_api_key="k",
        groq_api_key="k",
        duplicate_transcript_window_sec=5.0,
    )

    ws1 = MagicMock()
    ws1.send_json = AsyncMock()
    ws1.send_bytes = AsyncMock()
    s1 = VoiceSessionManager(websocket=ws1, settings=settings)
    s1.is_active = True
    s1._start_response_turn = AsyncMock()  # type: ignore[method-assign]

    await s1._on_stt_event(STTEvent(kind="final_transcript", text="నమస్కారం"))
    await s1._on_stt_event(STTEvent(kind="final_transcript", text="నమస్కారం"))
    assert s1._start_response_turn.await_count == 1

    # Separate session with identical speech must NOT be deduplicated
    ws2 = MagicMock()
    ws2.send_json = AsyncMock()
    ws2.send_bytes = AsyncMock()
    s2 = VoiceSessionManager(websocket=ws2, settings=settings)
    s2.is_active = True
    s2._start_response_turn = AsyncMock()  # type: ignore[method-assign]

    await s2._on_stt_event(STTEvent(kind="final_transcript", text="నమస్కారం"))
    assert s2._start_response_turn.await_count == 1


@pytest.mark.asyncio
async def test_emergency_guidance_uses_higher_token_budget_and_streams_full_telugu():
    long_emergency = (
        "చాలా బాధాకరం, మీరు కంగారు పడకండి. "
        "వెంటనే Marine Police, Coast Guard 1554, లేదా దగ్గరలోని Fisheries Officer కు సమాచారం ఇవ్వండి. "
        "సమాచారం ఇచ్చాక చెప్పండి, వారు ఏ హార్బర్ నుండి వెళ్లారు?"
    )
    agent = CaseUnderstandingAgent(api_key="mock-key", model="openai/gpt-oss-20b")
    calls = _attach_spy_groq(
        agent,
        extraction_payload={"incident_category": "missing_at_sea", "happened_at_sea": True},
        reply_text=long_emergency,
    )

    state = CaseStateData(case_id="c-emerg")
    updated, stream = await agent.process_turn(
        "మా నాన్న సముద్రంలోకి వెళ్లి ఇంకా రాలేదు.", state, [], asyncio.Event()
    )
    reply = "".join([c async for c in stream]).strip()

    assert len(calls) == 2
    assert calls[1]["max_tokens"] == 420
    assert updated.urgency == UrgencyLevel.EMERGENCY
    assert updated.emergency_guidance_provided is True
    assert "1554" in reply
    assert "ఏ హార్బర్" in reply


@pytest.mark.asyncio
async def test_fact_bearing_turn_uses_compact_history_and_budgets():
    agent = CaseUnderstandingAgent(api_key="mock-key", model="openai/gpt-oss-20b")
    calls = _attach_spy_groq(
        agent,
        extraction_payload={
            "incident_category": "fisherman_death",
            "death_confirmation_status": "confirmed",
            "happened_at_sea": True,
        },
        reply_text="చాలా బాధాకరం. ఇది ఎప్పుడు జరిగింది?",
    )

    # 8 prior turns in history -> extraction should see <=1, reply should see <=4
    history = [
        ConversationTurn(role="user" if i % 2 == 0 else "assistant", content=f"msg-{i}")
        for i in range(8)
    ]
    state = CaseStateData(case_id="c-budget")
    updated, stream = await agent.process_turn(
        "మా ఆయన సముద్రంలో చనిపోయారు.", state, history, asyncio.Event()
    )
    _ = "".join([c async for c in stream])

    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 480
    assert calls[1]["max_tokens"] == 320
    # Reply messages: 1 system + 4 history + 1 current user = 6
    assert len(calls[1]["messages"]) == 6
    assert updated.known_facts["incident_category"].value == "fisherman_death"


@pytest.mark.asyncio
async def test_rate_limit_fallback_on_reply_call():
    agent = CaseUnderstandingAgent(api_key="mock-key", model="openai/gpt-oss-20b")

    async def fake_create(*args, **kwargs):
        if kwargs.get("stream"):
            req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
            raise RateLimitError("tpm limit", response=httpx.Response(429, request=req), body=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"incident_category":"fisherman_death"}'))]
        )

    agent._client.chat.completions.create = fake_create  # type: ignore[method-assign]
    state = CaseStateData(case_id="c-429-reply")
    _, stream = await agent.process_turn("మా ఆయన చనిపోయారు.", state, [], asyncio.Event())
    reply = "".join([c async for c in stream])
    assert reply == RATE_LIMIT_FALLBACK_TE
