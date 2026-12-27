import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import app
from backend.models.voice import CallState
from backend.orchestration.voice_session import VoiceSessionManager
from backend.services.llm_service import VoiceLLMService, sanitize_voice_text
from backend.services.sarvam_stt import STTEvent, SarvamRealtimeSTTClient


def test_health_endpoint_does_not_expose_keys():
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "sarvam_configured" in data
    assert "groq_configured" in data
    assert "sarvam_api_key" not in data
    assert "groq_api_key" not in data


def test_stt_parse_realtime_and_legacy_messages():
    assert SarvamRealtimeSTTClient._parse_message({"event": "session.begin"}) == STTEvent(
        kind="session_begin"
    )
    assert SarvamRealtimeSTTClient._parse_message({"event": "vad.speech_start"}) == STTEvent(
        kind="speech_start"
    )
    assert SarvamRealtimeSTTClient._parse_message({"event": "vad.speech_end"}) == STTEvent(
        kind="speech_end"
    )
    partial = SarvamRealtimeSTTClient._parse_message(
        {"event": "transcript.partial", "transcript": "నమస్కా", "language_code": "te-IN"}
    )
    assert partial == STTEvent(
        kind="partial_transcript", text="నమస్కా", language="te-IN"
    )
    final = SarvamRealtimeSTTClient._parse_message(
        {"event": "transcript.final", "transcript": "నమస్కారం అండి", "language_code": "te-IN"}
    )
    assert final == STTEvent(
        kind="final_transcript", text="నమస్కారం అండి", language="te-IN"
    )
    legacy_vad = SarvamRealtimeSTTClient._parse_message(
        {"type": "events", "data": {"signal_type": "START_SPEECH"}}
    )
    assert legacy_vad == STTEvent(kind="speech_start")


def test_meaningful_transcript_filter():
    assert not VoiceLLMService.is_meaningful_transcript("")
    assert not VoiceLLMService.is_meaningful_transcript("   ")
    assert not VoiceLLMService.is_meaningful_transcript("...")
    assert not VoiceLLMService.is_meaningful_transcript("a")
    assert VoiceLLMService.is_meaningful_transcript("హలో")
    assert VoiceLLMService.is_meaningful_transcript("నమస్కారం")
    assert VoiceLLMService.is_meaningful_transcript("Namaskaram")


@pytest.mark.asyncio
async def test_missing_credentials_reported_honestly():
    ws = MagicMock()
    ws.send_json = AsyncMock()
    ws.send_bytes = AsyncMock()

    settings = Settings(sarvam_api_key="", groq_api_key="")
    session = VoiceSessionManager(websocket=ws, settings=settings)
    await session.start_call()

    assert session.state == CallState.ERROR
    sent_payloads = [call.args[0] for call in ws.send_json.call_args_list]
    assert any(
        p.get("type") == "error" and p.get("code") == "missing_sarvam_key"
        for p in sent_payloads
    )


@pytest.mark.asyncio
async def test_barge_in_cancels_active_response_and_returns_to_listening():
    ws = MagicMock()
    ws.send_json = AsyncMock()
    ws.send_bytes = AsyncMock()

    settings = Settings(sarvam_api_key="test-key", groq_api_key="test-groq")
    session = VoiceSessionManager(websocket=ws, settings=settings)
    session.is_active = True
    session.state = CallState.SPEAKING

    cancelled = asyncio.Event()

    async def fake_speaking():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    session._response_task = asyncio.create_task(fake_speaking())
    await asyncio.sleep(0)  # let task start

    await session._on_stt_event(STTEvent(kind="speech_start"))

    assert cancelled.is_set()
    assert session._response_cancel.is_set()
    assert session.state == CallState.LISTENING
    sent_payloads = [call.args[0] for call in ws.send_json.call_args_list]
    assert any(p.get("type") == "barge_in" for p in sent_payloads)


@pytest.mark.asyncio
async def test_empty_final_transcript_does_not_trigger_response():
    ws = MagicMock()
    ws.send_json = AsyncMock()
    ws.send_bytes = AsyncMock()

    settings = Settings(sarvam_api_key="test-key", groq_api_key="test-groq")
    session = VoiceSessionManager(websocket=ws, settings=settings)
    session.is_active = True
    session.state = CallState.LISTENING

    await session._on_stt_event(STTEvent(kind="final_transcript", text="   "))
    assert session._response_task is None
    assert session.state == CallState.LISTENING


def test_sanitize_voice_text_removes_markdown_and_formalisms():
    raw = "**నమస్కారం!** మీ భర్త నమోదు చేయబడినారా? అవసరమైన పత్రాలు లేకపోయినా చింతించకండి."
    cleaned = sanitize_voice_text(raw)
    assert "**" not in cleaned
    assert "నమోదు చేయబడినారా" not in cleaned
    assert "registration చేసుకున్నారా" in cleaned
    assert "documents" in cleaned
    assert "కంగారు పడకండి" in cleaned
