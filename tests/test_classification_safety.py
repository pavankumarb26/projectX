"""
Focused classification-safety regression tests (0 live Groq, Sarvam, or Tavily calls).
Covers:
1. Person missing, location unknown ("మా ఆయన కనిపించడం లేదు." -> NOT missing_at_sea)
2. Fisherman went fishing and has not returned (-> missing_at_sea)
3. Person confirmed missing at sea (-> missing_at_sea)
4. Death at home (-> happened_at_sea=False, never sea-related)
5. Death during a fishing trip (-> fisherman_death, happened_at_sea=True)
6. Body recovered without official confirmation (-> BODY_RECOVERED, FAMILY_REPORTED)
7. Family-reported death vs officially verified death
8. Existing case memory (death at home) followed by ambiguous fishing mention (-> happened_at_sea stays False, conflict flagged)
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
from backend.services.case_agent import CaseUnderstandingAgent


def _mock_agent(ext_outputs: list[dict], rep_outputs: list[str]) -> CaseUnderstandingAgent:
    agent = CaseUnderstandingAgent(api_key="mock-key", model="openai/gpt-oss-20b")
    e_it = iter(ext_outputs)
    r_it = iter(rep_outputs)

    async def fake_create(*args, **kwargs):
        if kwargs.get("stream"):
            text = next(r_it)

            async def _gen():
                for w in text.split(" "):
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content=w + " "))]
                    )

            return _gen()
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(next(e_it), ensure_ascii=False))
                )
            ]
        )

    agent._client.chat.completions.create = fake_create  # type: ignore[method-assign]
    return agent


@pytest.mark.asyncio
async def test_person_missing_location_unknown_not_classified_as_missing_at_sea():
    # Even if LLM guesses missing_at_sea without sea evidence, deterministic guard prevents it
    agent = _mock_agent(
        [{"incident_category": "missing_at_sea"}],
        ["వారు సముద్రంలో వేటకు వెళ్ళి కనిపించకుండా పోయారా, లేక వేరే చోట నుండి కనిపించడం లేదా?"],
    )
    state = CaseStateData(case_id="reg-missing-unknown")
    updated, stream = await agent.process_turn(
        "మా ఆయన కనిపించడం లేదు.", state, [], asyncio.Event()
    )
    reply = "".join([c async for c in stream]).strip()

    assert updated.incident_category == IncidentCategory.UNKNOWN
    assert updated.happened_at_sea is None
    assert updated.death_confirmation_status == DeathConfirmationStatus.MISSING_PRESUMED_ALIVE
    assert updated.next_question_key == "happened_at_sea"
    assert "సముద్రంలో" in reply or "వేరే చోట" in reply


@pytest.mark.asyncio
async def test_fisherman_went_fishing_not_returned_is_missing_at_sea():
    agent = _mock_agent(
        [{}],
        ["కంగారు పడకండి. Marine Police లేదా Coast Guard 1554 కి సమాచారం ఇచ్చారా?"],
    )
    state = CaseStateData(case_id="reg-fishing-missing")
    updated, stream = await agent.process_turn(
        "మా ఆయన చేపల వేటకు వెళ్లి ఇంకా తిరిగి రాలేదు.", state, [], asyncio.Event()
    )
    _ = "".join([c async for c in stream])

    assert updated.incident_category == IncidentCategory.MISSING_AT_SEA
    assert updated.happened_at_sea is True
    assert updated.death_confirmation_status == DeathConfirmationStatus.MISSING_PRESUMED_ALIVE
    assert updated.urgency == UrgencyLevel.EMERGENCY


@pytest.mark.asyncio
async def test_confirmed_missing_at_sea():
    agent = _mock_agent(
        [{"incident_category": "missing_at_sea", "happened_at_sea": True}],
        ["వెంటనే Marine Police కి సమాచారం ఇవ్వండి. మీరు సమాచారం ఇచ్చారా?"],
    )
    state = CaseStateData(case_id="reg-missing-sea")
    updated, stream = await agent.process_turn(
        "మా ఆయన సముద్రంలో కనిపించడం లేదు.", state, [], asyncio.Event()
    )
    _ = "".join([c async for c in stream])

    assert updated.incident_category == IncidentCategory.MISSING_AT_SEA
    assert updated.happened_at_sea is True
    assert updated.urgency == UrgencyLevel.EMERGENCY


@pytest.mark.asyncio
async def test_death_at_home_never_treated_as_sea_fishing_death():
    agent = _mock_agent(
        [{}],
        ["చాలా బాధాకరం. వారు చనిపోయినట్టు నిర్ధారణ అయిందా?"],
    )
    state = CaseStateData(case_id="reg-death-home")
    updated, stream = await agent.process_turn(
        "మా ఆయన ఇంటి దగ్గర చనిపోయారు.", state, [], asyncio.Event()
    )
    _ = "".join([c async for c in stream])

    assert updated.incident_category == IncidentCategory.FISHERMAN_DEATH
    assert updated.happened_at_sea is False
    assert updated.incident_location == "ఇంటి దగ్గర"


@pytest.mark.asyncio
async def test_death_during_fishing_trip():
    agent = _mock_agent(
        [{}],
        ["చాలా బాధాకరం. వారు చనిపోయినట్టు నిర్ధారణ అయిందా, లేదా ఆచూకీ తెలియదా?"],
    )
    state = CaseStateData(case_id="reg-death-fishing")
    updated, stream = await agent.process_turn(
        "మా ఆయన సముద్రంలో వేటకెళ్ళేటప్పుడు చనిపోయారు.", state, [], asyncio.Event()
    )
    _ = "".join([c async for c in stream])

    assert updated.incident_category == IncidentCategory.FISHERMAN_DEATH
    assert updated.happened_at_sea is True
    assert updated.death_confirmation_status == DeathConfirmationStatus.UNCONFIRMED


@pytest.mark.asyncio
async def test_body_recovered_without_official_confirmation_and_family_vs_official_distinction():
    agent = _mock_agent(
        [{"incident_category": "fisherman_death", "death_confirmation_status": "confirmed"}],
        ["సరే, ఇది ఎప్పుడు జరిగింది?"],
    )
    state = CaseStateData(case_id="reg-body-vs-official")
    s1, st1 = await agent.process_turn(
        "మా ఆయన బాడీ దొరికింది కానీ official confirmation ఇంకా రాలేదు.",
        state,
        [],
        asyncio.Event(),
    )
    _ = "".join([c async for c in st1])

    # Even if LLM says "confirmed", family speech is NEVER OFFICIALLY_VERIFIED
    assert s1.known_facts["death_confirmation_status"].source == VerificationSource.FAMILY_REPORTED
    assert s1.known_facts["death_confirmation_status"].source != VerificationSource.OFFICIALLY_VERIFIED


@pytest.mark.asyncio
async def test_death_at_home_not_overridden_by_later_ambiguous_fishing_mention():
    agent = _mock_agent(
        [
            {"incident_category": "fisherman_death", "happened_at_sea": False},
            {"happened_at_sea": True},  # Ambiguous later turn causes LLM to guess True
        ],
        [
            "చాలా బాధాకరం. ఇది ఎప్పుడు జరిగింది?",
            "ముందుగా ఒక విషయం clear చేయగలరా, ఈ సంఘటన ఎక్కడ జరిగింది?",
        ],
    )
    state = CaseStateData(case_id="reg-no-override")
    s1, st1 = await agent.process_turn(
        "మా ఆయన ఇంటి దగ్గర చనిపోయారు.", state, [], asyncio.Event()
    )
    r1 = "".join([c async for c in st1]).strip()
    assert s1.happened_at_sea is False

    s2, st2 = await agent.process_turn(
        "ఆయన చేపల వేట చేసేవారు అండీ.",
        s1,
        [ConversationTurn(role="user", content="..."), ConversationTurn(role="assistant", content=r1)],
        asyncio.Event(),
    )
    _ = "".join([c async for c in st2]).strip()

    assert s2.happened_at_sea is False
    assert s2.known_facts["happened_at_sea"].value is False
    assert len(s2.conflicting_information) == 1
    assert s2.next_question_key == "resolve_conflict:happened_at_sea"
