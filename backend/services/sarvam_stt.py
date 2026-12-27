import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Awaitable, Callable, Literal, Optional
from urllib.parse import urlencode

import websockets
from websockets.asyncio.client import ClientConnection

logger = logging.getLogger(__name__)

SARVAM_STT_REALTIME_URL = "wss://api.sarvam.ai/speech-to-text-realtime/ws"


@dataclass
class STTEvent:
    kind: Literal[
        "session_begin",
        "speech_start",
        "speech_end",
        "partial_transcript",
        "final_transcript",
        "error",
        "closed",
    ]
    text: str = ""
    language: str = ""
    message: str = ""
    is_fatal: bool = False


class SarvamRealtimeSTTClient:
    """
    Async client for Sarvam AI Realtime Streaming Speech-to-Text (Saaras v4).
    Docs: wss://api.sarvam.ai/speech-to-text-realtime/ws
    """

    def __init__(
        self,
        api_key: str,
        model: str = "saaras:v4",
        language_code: str = "te-IN",
        mode: str = "codemix",
        sample_rate: int = 16000,
        silence_duration_ms: int = 700,
        on_event: Optional[Callable[[STTEvent], Awaitable[None]]] = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.language_code = language_code
        self.mode = mode
        self.sample_rate = sample_rate
        self.silence_duration_ms = silence_duration_ms
        self.on_event = on_event

        self._ws: Optional[ClientConnection] = None
        self._recv_task: Optional[asyncio.Task] = None
        self._closing = False
        self._connected = asyncio.Event()

    def _build_url(self) -> str:
        params = {
            "model": self.model,
            "language_code": self.language_code,
            "mode": self.mode,
            "sample_rate": str(self.sample_rate),
            "input_audio_codec": "linear16",
            "endpointing": "vad",
            "vad_signals": "true",
            "high_vad_sensitivity": "true",
            "silence_duration_ms": str(self.silence_duration_ms),
        }
        return f"{SARVAM_STT_REALTIME_URL}?{urlencode(params)}"

    async def connect(self) -> None:
        if not self.api_key:
            raise ValueError("SARVAM_API_KEY is not configured")

        self._closing = False
        self._connected.clear()
        url = self._build_url()
        headers = {"Api-Subscription-Key": self.api_key}

        logger.info("Connecting to Sarvam Realtime STT: model=%s lang=%s mode=%s", self.model, self.language_code, self.mode)
        self._ws = await websockets.connect(
            url,
            additional_headers=headers,
            ping_interval=20,
            ping_timeout=10,
            max_size=2**22,
        )
        self._connected.set()
        self._recv_task = asyncio.create_task(self._receive_loop())

    async def send_audio(self, pcm_bytes: bytes) -> None:
        """Stream raw 16kHz 16-bit little-endian mono PCM audio frame."""
        if self._closing or not self._ws:
            return
        try:
            await self._ws.send(pcm_bytes)
        except websockets.exceptions.ConnectionClosed:
            logger.warning("Sarvam STT WebSocket closed while sending audio")
            self._connected.clear()

    async def flush(self) -> None:
        """Ask Sarvam STT to flush any buffered audio."""
        if self._closing or not self._ws:
            return
        try:
            await self._ws.send(json.dumps({"event": "flush"}))
        except websockets.exceptions.ConnectionClosed:
            pass

    async def close(self) -> None:
        self._closing = True
        self._connected.clear()
        if self._ws:
            try:
                await self._ws.send(json.dumps({"event": "end"}))
            except Exception:
                pass
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        if self._recv_task and not self._recv_task.done():
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
        self._recv_task = None

    async def _emit(self, event: STTEvent) -> None:
        if self.on_event:
            await self.on_event(event)

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw_msg in self._ws:
                if isinstance(raw_msg, bytes):
                    continue
                try:
                    data = json.loads(raw_msg)
                except json.JSONDecodeError:
                    logger.warning("Non-JSON message from Sarvam STT: %s", raw_msg[:200])
                    continue

                event = self._parse_message(data)
                if event:
                    await self._emit(event)
        except asyncio.CancelledError:
            raise
        except websockets.exceptions.ConnectionClosed as exc:
            if not self._closing:
                logger.warning("Sarvam STT connection closed unexpectedly: %s", exc)
                await self._emit(STTEvent(kind="closed", message=str(exc)))
        except Exception as exc:
            logger.exception("Sarvam STT receive loop error")
            await self._emit(STTEvent(kind="error", message=str(exc), is_fatal=True))

    @staticmethod
    def _parse_message(data: dict) -> Optional[STTEvent]:
        """
        Normalize Sarvam Realtime STT events.
        Supports both /speech-to-text-realtime/ws (`event` field: session.begin,
        vad.speech_start, vad.speech_end, transcript.partial, transcript.final, error)
        and legacy /speech-to-text/ws (`type`: events/data) formats.
        """
        event_name = data.get("event") or data.get("type") or ""

        if event_name == "session.begin":
            return STTEvent(kind="session_begin")

        if event_name == "vad.speech_start":
            return STTEvent(kind="speech_start")

        if event_name == "vad.speech_end":
            return STTEvent(kind="speech_end")

        if event_name == "transcript.partial":
            text = (data.get("transcript") or data.get("text") or "").strip()
            lang = data.get("language_code") or ""
            return STTEvent(kind="partial_transcript", text=text, language=lang)

        if event_name == "transcript.final":
            text = (data.get("transcript") or data.get("text") or "").strip()
            lang = data.get("language_code") or ""
            return STTEvent(kind="final_transcript", text=text, language=lang)

        if event_name == "events":
            signal = (data.get("data") or {}).get("signal_type", "")
            if signal == "START_SPEECH":
                return STTEvent(kind="speech_start")
            if signal == "END_SPEECH":
                return STTEvent(kind="speech_end")

        if event_name == "data":
            payload = data.get("data") or {}
            text = (payload.get("transcript") or "").strip()
            lang = payload.get("language_code") or ""
            if text:
                return STTEvent(kind="final_transcript", text=text, language=lang)

        if event_name == "error":
            msg = data.get("message") or (data.get("data") or {}).get("message") or "Sarvam STT error"
            is_fatal = bool(data.get("is_fatal", False))
            return STTEvent(kind="error", message=msg, is_fatal=is_fatal)

        return None
