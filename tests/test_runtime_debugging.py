"""
Mocked end-to-end runtime debugging tests (0 live Groq, Sarvam, or Tavily API calls).
Reproduces the reported 4-turn Telugu failure and tests all 13 required scenarios.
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
from backend.orchestration.voice_session import _redact_pii_for_log
from backend.services.case_agent import (
    CANONICAL_TELUGU_QUESTIONS,
    VERIFICATION_NEEDED_TE,
    CaseUnderstandingAgent,
)


def _mock_agent_responses(
    extraction_outputs: list[str],
    reply_outputs: list[str],
) -> CaseUnderstandingAgent:
    agent = CaseUnderstandingAgent(api_key="mock-key", model="openai/gpt-oss-20b")
    ext_iter = iter(extraction_outputs)
    rep_iter = iter(reply_outputs)

    async def fake_create(*args, **kwargs):
        if kwargs.get("stream"):
            text = next(rep_iter)

            async def _gen():
                for part in text.split(" "):
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content=part + " "))]
                    )

            return _gen()

        raw = next(ext_iter)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=raw))]
        )

    agent._client.chat.completions.create = fake_create  # type: ignore[method-assign]
    return agent


@pytest.mark.asyncio
async def test_reported_4_turn_conversation_overridden_when_llm_fails_and_invents():
    """
    Reproduces the exact 4-turn conversation where LLM extraction returned invalid/empty
    JSON and LLM reply asked generic 'ఏ సహాయం కావాలి?' or invented unverified documents.
    """
    agent = _mock_agent_responses(
        extraction_outputs=[
            "{invalid json",  # Turn 1 extraction fails -> deterministic fallback catches death
            "{}",             # Turn 2 extraction empty -> preserves case state
            "{}",             # Turn 3 extraction empty -> deterministic fallback catches sea
            "{}",             # Turn 4 extraction empty
        ],
        reply_outputs=[
            "మీరు ఏ విధంగా సహాయం కోరుతున్నారు?",
            "మరి, ఏమి జరిగింది, ఏ సహాయం కావాలి?",
            "మరి, ఏ సహాయం కోరుతున్నారు?",
            "ముందుగా పోలీసు, హాస్పిటల్, సముద్ర శాఖ వద్ద నివేదిక ఇవ్వాలి. తరువాత మరణ ధృవీకరణ document, గుర్తింపు documents, బోట్ రిజిస్ట్రేషన్ documents సేకరించాలి.",
        ],
    )

    state = CaseStateData(case_id="c-repro")
    history: list[ConversationTurn] = []

    turns = [
        "మా ఆయన చనిపోయారు. ఇప్పుడు next process చేయడానికి నాకు కావాల్సిన documents ఏం కావాలి?",
        "ఇప్పుడు ఏం చేయాలో చెప్పండి, మా ఆయన చనిపోయారు.",
        "సముద్రంలో వేటకెళ్ళేటప్పుడు చనిపోయారు.",
        "మీరు చెప్పండి ఏం సహాయం చేస్తారో.",
    ]

    for user_text in turns:
        updated, stream = await agent.process_turn(
            user_text, state, history, asyncio.Event(), verified_evidence=None
        )
        reply = "".join([c async for c in stream]).strip()
        assert "ఏ సహాయం కావాలి" not in reply
        assert "ఏ విధంగా సహాయం కోరుతున్నారు" not in reply
        assert "మరణ ధృవీకరణ" not in reply
        assert "బోట్ రిజిస్ట్రేషన్" not in reply
        history.append(ConversationTurn(role="user", content=user_text))
        history.append(ConversationTurn(role="assistant", content=reply))
        state = updated

    assert state.incident_category == IncidentCategory.FISHERMAN_DEATH
    assert state.happened_at_sea is True
    assert state.death_confirmation_status == DeathConfirmationStatus.UNCONFIRMED
    assert state.known_facts["incident_category"].source == VerificationSource.FAMILY_REPORTED


@pytest.mark.asyncio
async def test_death_at_sea_sentence_classification():
    agent = _mock_agent_responses(
        extraction_outputs=["{}"],
        reply_outputs=["చాలా బాధాకరం. వారు చనిపోయినట్టు నిర్ధారణ అయిందా?"],
    )
    state = CaseStateData(case_id="c-sea-death")
    updated, stream = await agent.process_turn(
        "మా ఆయన సముద్రంలో వేటకెళ్ళేటప్పుడు చనిపోయారు.", state, [], asyncio.Event()
    )
    _ = "".join([c async for c in stream])

    assert updated.incident_category == IncidentCategory.FISHERMAN_DEATH
    assert updated.happened_at_sea is True
    assert updated.death_confirmation_status == DeathConfirmationStatus.UNCONFIRMED
    assert updated.urgency == UrgencyLevel.EMERGENCY
    assert updated.known_facts["death_confirmation_status"].source == VerificationSource.FAMILY_REPORTED


@pytest.mark.asyncio
async def test_death_at_home_not_classified_as_sea_fishing_death():
    agent = _mock_agent_responses(
        extraction_outputs=["{}"],
        reply_outputs=["చాలా బాధాకరం. వారు చనిపోయినట్టు నిర్ధారణ అయిందా?"],
    )
    state = CaseStateData(case_id="c-home-death")
    updated, stream = await agent.process_turn(
        "మా ఆయన ఇంటి దగ్గర చనిపోయారు.", state, [], asyncio.Event()
    )
    _ = "".join([c async for c in stream])

    assert updated.incident_category == IncidentCategory.FISHERMAN_DEATH
    assert updated.happened_at_sea is False
    assert updated.incident_location == "ఇంటి దగ్గర"


@pytest.mark.asyncio
async def test_missing_fisherman_stays_separate_from_death_at_sea():
    agent = _mock_agent_responses(
        extraction_outputs=["{}"],
        reply_outputs=["మీ నాన్న లేదా ఆయన గురించి Marine Police కి సమాచారం ఇచ్చారా?"],
    )
    state = CaseStateData(case_id="c-missing-sep")
    updated, stream = await agent.process_turn(
        "మా ఆయన సముద్రంలో చేపల వేటకు వెళ్లి కనిపించడం లేదు.", state, [], asyncio.Event()
    )
    _ = "".join([c async for c in stream])

    assert updated.incident_category == IncidentCategory.MISSING_AT_SEA
    assert updated.death_confirmation_status == DeathConfirmationStatus.MISSING_PRESUMED_ALIVE
    assert updated.urgency == UrgencyLevel.EMERGENCY
    assert updated.next_question_key == "authorities_notified"


@pytest.mark.asyncio
async def test_unconfirmed_death_uncertainty():
    agent = _mock_agent_responses(
        extraction_outputs=["{}"],
        reply_outputs=["కంగారు పడకండి. వారు చనిపోయినట్టు నిర్ధారణ అయిందా, లేదా ఇంకా ఆచూకీ తెలియదా?"],
    )
    state = CaseStateData(case_id="c-uncertain")
    updated, stream = await agent.process_turn(
        "మా ఆయన చనిపోయారో లేదో తెలియదు.", state, [], asyncio.Event()
    )
    _ = "".join([c async for c in stream])

    assert updated.incident_category == IncidentCategory.FISHERMAN_DEATH
    assert updated.death_confirmation_status == DeathConfirmationStatus.UNCONFIRMED
    assert updated.urgency == UrgencyLevel.EMERGENCY
    assert updated.next_question_key == "death_confirmation_status"


@pytest.mark.asyncio
async def test_body_recovered_but_official_confirmation_pending():
    agent = _mock_agent_responses(
        extraction_outputs=["{}"],
        reply_outputs=["సరే, ఇది సముద్రంలో వేటకు వెళ్ళినప్పుడు జరిగిందా?"],
    )
    state = CaseStateData(case_id="c-body-rec")
    updated, stream = await agent.process_turn(
        "బాడీ దొరికింది కానీ official confirmation ఇంకా రాలేదు.",
        state,
        [],
        asyncio.Event(),
    )
    _ = "".join([c async for c in stream])

    assert updated.death_confirmation_status == DeathConfirmationStatus.BODY_RECOVERED
    assert updated.known_facts["death_confirmation_status"].source == VerificationSource.FAMILY_REPORTED


@pytest.mark.asyncio
async def test_tenglish_mixed_speech_and_direct_doc_or_assistance_request():
    agent = _mock_agent_responses(
        extraction_outputs=["{}", "{}"],
        reply_outputs=[
            "మీరు ఏ విధంగా సహాయం కోరుతున్నారు?",  # LLM tries generic question -> overridden
            "ముందుగా పోలీసు, హాస్పిటల్, సముద్ర శాఖ వద్ద నివేదిక ఇవ్వాలి. తరువాత మరణ ధృవీకరణ document, గుర్తింపు documents, బోట్ రిజిస్ట్రేషన్ documents సేకరించాలి.",
        ],
    )
    state = CaseStateData(case_id="c-tenglish-docs")
    s1, st1 = await agent.process_turn(
        "Sir, maa husband sea lo fishing ki velli chanipoyaru, documents em kavali?",
        state,
        [],
        asyncio.Event(),
        verified_evidence=None,
    )
    r1 = "".join([c async for c in st1]).strip()
    assert VERIFICATION_NEEDED_TE in r1
    assert CANONICAL_TELUGU_QUESTIONS["death_confirmation_status"] in r1

    s2, st2 = await agent.process_turn(
        "Assistance em vastundi cheppandi?",
        s1,
        [ConversationTurn(role="user", content="..."), ConversationTurn(role="assistant", content=r1)],
        asyncio.Event(),
        verified_evidence=None,
    )
    r2 = "".join([c async for c in st2]).strip()
    assert VERIFICATION_NEEDED_TE in r2
    assert "మరణ ధృవీకరణ" not in r2
    assert s2.incident_category == IncidentCategory.FISHERMAN_DEATH


def test_pii_redaction_in_stt_logs():
    redacted = _redact_pii_for_log("నా ఫోన్ 9876543210 ఆధార్ 123456789012")
    assert "9876543210" not in redacted
    assert "123456789012" not in redacted
    assert "[REDACTED_NUM]" in redacted
