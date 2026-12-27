from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel, Field


class CallState(str, Enum):
    IDLE = "idle"
    CONNECTING = "connecting"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    RECONNECTING = "reconnecting"
    ENDED = "ended"
    ERROR = "error"


class TranscriptMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    text: str
    is_final: bool = True
    turn_id: str = ""


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class HealthStatus(BaseModel):
    status: str
    sarvam_configured: bool
    groq_configured: bool
    stt_model: str
    tts_model: str
    llm_model: str
