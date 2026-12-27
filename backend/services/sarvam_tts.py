import asyncio
import base64
import json
import logging
from typing import AsyncIterator, Optional

import websockets

logger = logging.getLogger(__name__)

SARVAM_TTS_WS_URL = "wss://api.sarvam.ai/text-to-speech/ws"


class SarvamStreamingTTSClient:
    """
    Async streaming TTS client for Sarvam AI Bulbul v4 Flash.
    Docs: wss://api.sarvam.ai/text-to-speech/ws?model=bulbul:v4-flash&send_completion_event=true
    Outputs raw 16-bit PCM (linear16) chunks at 22050 Hz for gapless browser WebAudio playback.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "bulbul:v4-flash",
        language_code: str = "te-IN",
        speaker: str = "kavitha_te_conversation",
        sample_rate: int = 22050,
        pace: float = 1.0,
        temperature: float = 0.6,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.language_code = language_code
        self.speaker = speaker
        self.sample_rate = sample_rate
        self.pace = pace
        self.temperature = temperature

    async def stream_text_chunks(
        self,
        text_chunks: AsyncIterator[str],
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[bytes]:
        """
        Streams LLM text chunks into Sarvam TTS WebSocket and yields raw PCM audio bytes
        as they arrive. Stops immediately if cancel_event is set (barge-in).
        """
        if not self.api_key:
            raise ValueError("SARVAM_API_KEY is not configured")

        uri = f"{SARVAM_TTS_WS_URL}?model={self.model}&send_completion_event=true"
        headers = {"Api-Subscription-Key": self.api_key}

        async with websockets.connect(
            uri,
            additional_headers=headers,
            ping_interval=20,
            ping_timeout=10,
            max_size=2**22,
        ) as ws:
            config_msg = {
                "type": "config",
                "data": {
                    "target_language_code": self.language_code,
                    "speaker": self.speaker,
                    "pace": self.pace,
                    "temperature": self.temperature,
                    "speech_sample_rate": self.sample_rate,
                    "output_audio_codec": "linear16",
                    "enable_preprocessing": True,
                    "min_buffer_size": 30,
                },
            }
            await ws.send(json.dumps(config_msg))

            async def _send_loop() -> None:
                try:
                    async for chunk in text_chunks:
                        if cancel_event.is_set():
                            return
                        if chunk:
                            await ws.send(
                                json.dumps({"type": "text", "data": {"text": chunk}})
                            )
                    if not cancel_event.is_set():
                        await ws.send(json.dumps({"type": "flush"}))
                except websockets.exceptions.ConnectionClosed:
                    pass

            sender = asyncio.create_task(_send_loop())
            try:
                while not cancel_event.is_set():
                    try:
                        raw_msg = await asyncio.wait_for(ws.recv(), timeout=0.25)
                    except asyncio.TimeoutError:
                        continue
                    except websockets.exceptions.ConnectionClosed:
                        break

                    if isinstance(raw_msg, bytes):
                        yield raw_msg
                        continue

                    try:
                        msg = json.loads(raw_msg)
                    except json.JSONDecodeError:
                        continue

                    msg_type = msg.get("type")
                    if msg_type == "audio":
                        b64_audio = (msg.get("data") or {}).get("audio")
                        if b64_audio:
                            yield base64.b64decode(b64_audio)
                    elif msg_type == "event":
                        event_type = (msg.get("data") or {}).get("event_type")
                        if event_type in ("final", "completed"):
                            break
                    elif msg_type == "completed":
                        break
                    elif msg_type == "error":
                        err_msg = (msg.get("data") or {}).get("message") or msg.get("message") or "Sarvam TTS error"
                        raise RuntimeError(err_msg)
            finally:
                if not sender.done():
                    sender.cancel()
                    try:
                        await sender
                    except asyncio.CancelledError:
                        pass
