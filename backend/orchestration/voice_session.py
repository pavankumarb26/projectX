import asyncio
import logging
import re
import time
import uuid
from typing import Any, Optional

from fastapi import WebSocket

from backend.config import Settings
from backend.db.session import get_session_factory
from backend.models.case import CaseStateData
from backend.models.voice import CallState, ConversationTurn
from backend.services.case_agent import CaseUnderstandingAgent
from backend.services.case_repository import (
    CaseRepositoryProtocol,
    InMemoryCaseRepository,
    PostgresCaseRepository,
)
from backend.services.knowledge_ingestion import (
    OfficialKnowledgeIngestor,
    TavilySearchProvider,
)
from backend.services.knowledge_repository import PostgresKnowledgeRepository
from backend.services.llm_service import ERROR_FALLBACK_TE, VoiceLLMService
from backend.services.research_pipeline import GovernmentResearchPipeline
from backend.services.sarvam_stt import STTEvent, SarvamRealtimeSTTClient
from backend.services.sarvam_tts import SarvamStreamingTTSClient

logger = logging.getLogger(__name__)

_DIGITS_PII_RE = re.compile(r"\b\d{6,}\b")


def _redact_pii_for_log(text: str) -> str:
    """Redact phone/Aadhaar/account-like digit sequences from dev logs."""
    return _DIGITS_PII_RE.sub("[REDACTED_NUM]", text)


class VoiceSessionManager:
    """
    Manages one full-duplex real-time Telugu voice call over WebSocket:
    Browser Mic PCM -> Sarvam Realtime STT -> LangGraph CaseUnderstandingAgent -> Sarvam Streaming TTS -> Browser Audio.
    Persists structured case state and conversation turns after each turn.
    """

    def __init__(
        self,
        websocket: WebSocket,
        settings: Settings,
        case_repo: Optional[CaseRepositoryProtocol] = None,
        user_id: Optional[str] = None,
        knowledge_repo: Optional[Any] = None,
    ) -> None:
        self.ws = websocket
        self.settings = settings
        self.session_id = str(uuid.uuid4())
        self.user_id = user_id
        if case_repo is not None:
            self._case_repo: CaseRepositoryProtocol = case_repo
        elif settings.allow_in_memory_fallback:
            self._case_repo = InMemoryCaseRepository()
        else:
            self._case_repo = PostgresCaseRepository(get_session_factory())

        self.state: CallState = CallState.IDLE
        self.is_muted: bool = False
        self.is_active: bool = False

        self.case_state: CaseStateData = CaseStateData(case_id=str(uuid.uuid4()))
        self.history: list[ConversationTurn] = []
        self._current_user_turn_id: str = str(uuid.uuid4())
        self._last_partial_text: str = ""
        self._last_final_transcript: str = ""
        self._last_final_transcript_ts: float = 0.0

        self._stt: Optional[SarvamRealtimeSTTClient] = None
        self._tts = SarvamStreamingTTSClient(
            api_key=settings.sarvam_api_key,
            model=settings.sarvam_tts_model,
            language_code=settings.sarvam_tts_language,
            speaker=settings.sarvam_tts_speaker,
        )
        k_repo = knowledge_repo or PostgresKnowledgeRepository(get_session_factory())
        tavily = (
            TavilySearchProvider(
                api_key=settings.tavily_api_key,
                timeout=settings.tavily_timeout_sec,
            )
            if settings.tavily_api_key
            else None
        )
        ingestor = OfficialKnowledgeIngestor(
            repository=k_repo,
            timeout=settings.ingestion_timeout_sec,
        )
        research_pipeline = GovernmentResearchPipeline(
            knowledge_repo=k_repo,
            tavily_provider=tavily,
            ingestor=ingestor,
        )
        self._case_agent = CaseUnderstandingAgent(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            research_pipeline=research_pipeline,
            research_timeout_sec=settings.research_timeout_sec,
        )

        self._response_task: Optional[asyncio.Task] = None
        self._response_cancel: asyncio.Event = asyncio.Event()
        self._response_lock: asyncio.Lock = asyncio.Lock()
        self._ws_send_lock: asyncio.Lock = asyncio.Lock()
        self._reconnect_task: Optional[asyncio.Task] = None

    async def _send_json(self, payload: dict) -> None:
        async with self._ws_send_lock:
            try:
                await self.ws.send_json(payload)
            except Exception:
                pass

    async def _send_bytes(self, data: bytes) -> None:
        async with self._ws_send_lock:
            try:
                await self.ws.send_bytes(data)
            except Exception:
                pass

    async def _set_state(self, new_state: CallState) -> None:
        if self.state == new_state:
            return
        self.state = new_state
        await self._send_json({"type": "state", "state": new_state.value})

    async def start_call(self, case_id: Optional[str] = None) -> None:
        if not self.settings.has_sarvam_key():
            await self._set_state(CallState.ERROR)
            await self._send_json(
                {
                    "type": "error",
                    "code": "missing_sarvam_key",
                    "message": "SARVAM_API_KEY is not configured on the backend. Add it to .env to enable real-time Telugu voice.",
                    "recoverable": False,
                }
            )
            return

        if not self.settings.has_groq_key():
            await self._set_state(CallState.ERROR)
            await self._send_json(
                {
                    "type": "error",
                    "code": "missing_groq_key",
                    "message": "GROQ_API_KEY is not configured on the backend. Add it to .env to enable conversational AI.",
                    "recoverable": False,
                }
            )
            return

        await self._set_state(CallState.CONNECTING)
        try:
            await self._init_or_resume_case(case_id)
            await self._connect_stt()
            self.is_active = True
            await self._set_state(CallState.LISTENING)
            await self._send_json(
                {
                    "type": "session_ready",
                    "session_id": self.session_id,
                    "case_id": self.case_state.case_id,
                }
            )
        except PermissionError as exc:
            logger.warning("Unauthorized case resume attempt: %s", exc)
            await self._set_state(CallState.ERROR)
            await self._send_json(
                {
                    "type": "error",
                    "code": "case_access_denied",
                    "message": str(exc),
                    "recoverable": False,
                }
            )
        except ConnectionError as exc:
            logger.error("Persistent database unavailable: %s", exc)
            await self._set_state(CallState.ERROR)
            await self._send_json(
                {
                    "type": "error",
                    "code": "persistence_unavailable",
                    "message": "Database is currently unavailable. Cannot start or resume a persistent case.",
                    "recoverable": False,
                }
            )
        except Exception as exc:
            logger.exception("Failed to start voice call")
            await self._set_state(CallState.ERROR)
            await self._send_json(
                {
                    "type": "error",
                    "code": "stt_connect_failed",
                    "message": f"Could not start voice session: {exc}",
                    "recoverable": True,
                }
            )

    async def _init_or_resume_case(self, case_id: Optional[str]) -> None:
        try:
            if case_id:
                existing = await self._case_repo.get_case(case_id)
                if existing:
                    if self.user_id is not None and hasattr(self._case_repo, "get_case_owner"):
                        owner_id = await self._case_repo.get_case_owner(case_id)
                        if owner_id is not None and owner_id != self.user_id:
                            raise PermissionError("You do not have permission to access this case.")
                    self.case_state = existing
                    self.history = await self._case_repo.get_case_history(case_id)
                    await self._case_repo.start_conversation(case_id, self.session_id)
                    logger.info("Resumed case %s with %d prior messages", case_id, len(self.history))
                    return
            if self.user_id is not None and hasattr(self._case_repo, "create_case"):
                try:
                    self.case_state = await self._case_repo.create_case(
                        case_id=case_id, user_id=self.user_id
                    )
                except TypeError:
                    self.case_state = await self._case_repo.create_case(case_id=case_id)
            else:
                self.case_state = await self._case_repo.create_case(case_id=case_id)
            await self._case_repo.start_conversation(self.case_state.case_id, self.session_id)
        except PermissionError:
            raise
        except Exception as exc:
            if not self.settings.allow_in_memory_fallback:
                raise ConnectionError(
                    f"Persistent case storage unavailable: {exc}"
                ) from exc
            logger.warning(
                "Case repository unavailable (%s); allow_in_memory_fallback=True, using session-local memory.",
                exc,
            )
            self._case_repo = InMemoryCaseRepository()
            self.case_state = await self._case_repo.create_case(case_id=case_id)
            await self._case_repo.start_conversation(self.case_state.case_id, self.session_id)

    async def _connect_stt(self) -> None:
        if self._stt:
            await self._stt.close()
        self._stt = SarvamRealtimeSTTClient(
            api_key=self.settings.sarvam_api_key,
            model=self.settings.sarvam_stt_model,
            language_code=self.settings.sarvam_stt_language,
            mode=self.settings.sarvam_stt_mode,
            sample_rate=16000,
            silence_duration_ms=700,
            on_event=self._on_stt_event,
        )
        await self._stt.connect()

    async def handle_audio_frame(self, pcm_bytes: bytes) -> None:
        if not self.is_active or self.is_muted or not self._stt:
            return
        await self._stt.send_audio(pcm_bytes)

    async def handle_control(self, msg: dict) -> None:
        msg_type = msg.get("type")
        if msg_type == "start_call":
            await self.start_call(case_id=msg.get("case_id"))
        elif msg_type == "end_call":
            await self.end_call()
        elif msg_type == "mute":
            self.is_muted = bool(msg.get("muted", False))
            await self._send_json({"type": "muted", "muted": self.is_muted})
        elif msg_type == "barge_in":
            await self.trigger_barge_in(reason="client_vad")
        elif msg_type == "ping":
            await self._send_json({"type": "pong"})

    async def trigger_barge_in(self, reason: str = "user_speech_detected") -> None:
        """Immediately stop any active LLM/TTS response when the user interrupts."""
        if self.state not in (CallState.THINKING, CallState.SPEAKING):
            return

        logger.info("Barge-in triggered (%s) in session %s", reason, self.session_id)
        self._response_cancel.set()
        if self._response_task and not self._response_task.done():
            self._response_task.cancel()
            try:
                await self._response_task
            except asyncio.CancelledError:
                pass
        self._response_task = None

        await self._send_json({"type": "barge_in", "reason": reason})
        if self.is_active:
            await self._set_state(CallState.LISTENING)

    async def _on_stt_event(self, event: STTEvent) -> None:
        if not self.is_active:
            return

        if event.kind == "speech_start":
            if self.state in (CallState.THINKING, CallState.SPEAKING):
                await self.trigger_barge_in(reason="sarvam_vad_speech_start")
            else:
                await self._set_state(CallState.LISTENING)

        elif event.kind == "partial_transcript":
            if event.text and event.text != self._last_partial_text:
                self._last_partial_text = event.text
                await self._send_json(
                    {
                        "type": "transcript",
                        "role": "user",
                        "text": event.text,
                        "is_final": False,
                        "turn_id": self._current_user_turn_id,
                    }
                )

        elif event.kind == "final_transcript":
            self._last_partial_text = ""
            turn_id = self._current_user_turn_id
            self._current_user_turn_id = str(uuid.uuid4())

            if not VoiceLLMService.is_meaningful_transcript(event.text):
                logger.debug("Ignoring empty/non-meaningful transcript: %r", event.text)
                return

            cleaned_text = event.text.strip()
            logger.info(
                "Final STT transcript (session=%s lang=%s len=%d): %s",
                self.session_id,
                event.language or "unknown",
                len(cleaned_text),
                _redact_pii_for_log(cleaned_text),
            )
            now = time.monotonic()
            if (
                cleaned_text == self._last_final_transcript
                and (now - self._last_final_transcript_ts)
                <= self.settings.duplicate_transcript_window_sec
            ):
                logger.debug(
                    "Ignoring duplicate consecutive transcript within %.1fs window: %r",
                    self.settings.duplicate_transcript_window_sec,
                    cleaned_text,
                )
                return
            self._last_final_transcript = cleaned_text
            self._last_final_transcript_ts = now

            await self._send_json(
                {
                    "type": "transcript",
                    "role": "user",
                    "text": event.text,
                    "is_final": True,
                    "turn_id": turn_id,
                }
            )
            await self._start_response_turn(event.text)

        elif event.kind == "error":
            logger.error("STT error: %s (fatal=%s)", event.message, event.is_fatal)
            await self._send_json(
                {
                    "type": "error",
                    "code": "stt_error",
                    "message": event.message,
                    "recoverable": not event.is_fatal,
                }
            )
            if event.is_fatal:
                await self._attempt_stt_reconnect()

        elif event.kind == "closed":
            if self.is_active:
                await self._attempt_stt_reconnect()

    async def _attempt_stt_reconnect(self) -> None:
        if not self.is_active:
            return
        if self._reconnect_task and not self._reconnect_task.done():
            return

        async def _reconnect() -> None:
            await self._set_state(CallState.RECONNECTING)
            for delay in (0.5, 1.5, 3.0):
                if not self.is_active:
                    return
                try:
                    await asyncio.sleep(delay)
                    await self._connect_stt()
                    await self._set_state(CallState.LISTENING)
                    logger.info("Reconnected Sarvam STT for session %s", self.session_id)
                    return
                except Exception as exc:
                    logger.warning("STT reconnect attempt failed: %s", exc)

            await self._set_state(CallState.ERROR)
            await self._send_json(
                {
                    "type": "error",
                    "code": "stt_reconnect_failed",
                    "message": "Lost connection to speech recognition service. Please restart the call.",
                    "recoverable": False,
                }
            )

        self._reconnect_task = asyncio.create_task(_reconnect())

    async def _start_response_turn(self, user_text: str) -> None:
        self._response_cancel.set()
        if self._response_task and not self._response_task.done():
            self._response_task.cancel()
            try:
                await self._response_task
            except asyncio.CancelledError:
                pass

        self._response_cancel = asyncio.Event()
        cancel_event = self._response_cancel
        self._response_task = asyncio.create_task(
            self._run_response_pipeline(user_text, cancel_event)
        )

    async def _run_response_pipeline(
        self,
        user_text: str,
        cancel_event: asyncio.Event,
    ) -> None:
        async with self._response_lock:
            if cancel_event.is_set() or not self.is_active:
                return

            assistant_turn_id = str(uuid.uuid4())
            await self._set_state(CallState.THINKING)

            collected_chunks: list[str] = []
            tts_started = False
            updated_case = self.case_state

            try:
                updated_case, reply_stream = await self._case_agent.process_turn(
                    user_text=user_text,
                    case_state=self.case_state,
                    history=self.history,
                    cancel_event=cancel_event,
                )
            except Exception as exc:
                logger.exception("Case understanding error")
                async def _fallback_stream():
                    yield ERROR_FALLBACK_TE
                reply_stream = _fallback_stream()
                await self._send_json(
                    {
                        "type": "error",
                        "code": "llm_error",
                        "message": f"AI response error: {exc}",
                        "recoverable": True,
                    }
                )

            async def _text_generator():
                nonlocal tts_started
                try:
                    async for sentence_chunk in reply_stream:
                        if cancel_event.is_set():
                            return
                        collected_chunks.append(sentence_chunk)
                        if not tts_started:
                            tts_started = True
                            await self._set_state(CallState.SPEAKING)
                            await self._send_json(
                                {
                                    "type": "tts_start",
                                    "turn_id": assistant_turn_id,
                                    "sample_rate": 22050,
                                    "codec": "linear16",
                                }
                            )
                        await self._send_json(
                            {
                                "type": "transcript",
                                "role": "assistant",
                                "text": "".join(collected_chunks).strip(),
                                "is_final": False,
                                "turn_id": assistant_turn_id,
                            }
                        )
                        yield sentence_chunk
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.exception("LLM streaming error")
                    if not cancel_event.is_set() and not collected_chunks:
                        collected_chunks.append(ERROR_FALLBACK_TE)
                        if not tts_started:
                            tts_started = True
                            await self._set_state(CallState.SPEAKING)
                            await self._send_json(
                                {
                                    "type": "tts_start",
                                    "turn_id": assistant_turn_id,
                                    "sample_rate": 22050,
                                    "codec": "linear16",
                                }
                            )
                        yield ERROR_FALLBACK_TE
                    else:
                        await self._send_json(
                            {
                                "type": "error",
                                "code": "llm_error",
                                "message": f"AI response error: {exc}",
                                "recoverable": True,
                            }
                        )

            try:
                async for pcm_chunk in self._tts.stream_text_chunks(
                    _text_generator(), cancel_event=cancel_event
                ):
                    if cancel_event.is_set() or not self.is_active:
                        break
                    await self._send_bytes(pcm_chunk)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Sarvam TTS streaming error")
                await self._send_json(
                    {
                        "type": "error",
                        "code": "tts_error",
                        "message": f"Speech synthesis error: {exc}",
                        "recoverable": True,
                    }
                )
            finally:
                full_reply = "".join(collected_chunks).strip()
                if full_reply and not cancel_event.is_set():
                    self.case_state = updated_case
                    self.history.append(
                        ConversationTurn(role="user", content=user_text)
                    )
                    self.history.append(
                        ConversationTurn(role="assistant", content=full_reply)
                    )
                    persisted_ok = False
                    try:
                        await self._case_repo.append_turn(
                            case_id=self.case_state.case_id,
                            session_id=self.session_id,
                            user_text=user_text,
                            assistant_text=full_reply,
                            updated_state=self.case_state,
                        )
                        persisted_ok = True
                    except Exception as exc:
                        logger.error("Failed to persist turn to case repository: %s", exc)
                        await self._send_json(
                            {
                                "type": "error",
                                "code": "persistence_failed",
                                "message": "Could not save this turn to persistent storage.",
                                "recoverable": True,
                            }
                        )

                    plan = self._case_agent.last_action_plans.pop(
                        self.case_state.case_id, None
                    )
                    if plan is not None:
                        if persisted_ok and hasattr(self._case_repo, "save_action_plan"):
                            try:
                                await self._case_repo.save_action_plan(
                                    case_id=self.case_state.case_id,
                                    plan=plan,
                                    provenance=self.case_state.research_references,
                                )
                            except Exception as exc:
                                logger.warning("Failed to persist action plan: %s", exc)
                        await self._send_json(
                            {
                                "type": "action_plan",
                                "action_plan": plan.model_dump(mode="json"),
                            }
                        )

                    await self._send_json(
                        {
                            "type": "transcript",
                            "role": "assistant",
                            "text": full_reply,
                            "is_final": True,
                            "turn_id": assistant_turn_id,
                        }
                    )
                    await self._send_json(
                        {
                            "type": "case_state",
                            "case": self.case_state.model_dump(mode="json"),
                        }
                    )
                if tts_started:
                    await self._send_json(
                        {"type": "tts_end", "turn_id": assistant_turn_id}
                    )
                if self.is_active and not cancel_event.is_set():
                    await self._set_state(CallState.LISTENING)

    async def end_call(self) -> None:
        self.is_active = False
        self._response_cancel.set()

        if self._reconnect_task and not self._reconnect_task.done():
            self._reconnect_task.cancel()
            try:
                await self._reconnect_task
            except asyncio.CancelledError:
                pass

        if self._response_task and not self._response_task.done():
            self._response_task.cancel()
            try:
                await self._response_task
            except asyncio.CancelledError:
                pass

        if self._stt:
            await self._stt.close()
            self._stt = None

        try:
            await self._case_repo.end_conversation(self.session_id)
        except Exception:
            pass

        await self._set_state(CallState.ENDED)
