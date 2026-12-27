import asyncio
import logging
import re
from typing import AsyncIterator, TypedDict

from groq import AsyncGroq, RateLimitError
from langgraph.graph import END, START, StateGraph

from backend.models.voice import ConversationTurn

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are Matsya Aasara AI (మత్స్య ఆసరా), a warm, patient Telugu voice assistant for fishermen's families in Andhra Pradesh.

LANGUAGE & TONE:
- Use simple, everyday spoken Andhra Telugu mixed with familiar English words (Fisheries Department, registration, documents, boat, ration card, death certificate, hospital, police, insurance, pension, application).
- Do NOT repeat "అండీ" in every sentence—use it sparingly. Avoid bookish Telugu ("నమోదు చేయబడినారా", "పత్రాలు", "చింతించకండి", "ఎప్పుడెప్పుడు జరిగింది").
- Keep replies short (1-2 spoken sentences). No markdown, bullet lists, or emojis.

CONVERSATION RULES:
- Ask ONLY ONE question at a time. Never re-ask facts already in KNOWN FACTS.
- Never ask "మీకు ఏ పథకం కావాలి?"—understand the situation first.
- Acknowledge pain/worry briefly first. If the user says "తెలియదు", "గుర్తులేదు", or "నాకెలా తెలుస్తుంది?", reassure them ("పర్లేదు, తర్వాత మనం check చేద్దాం") and ask the next question.

ACCURACY & SAFETY RULES:
- Never assume a family-reported death is officially confirmed/verified; never assume death in missing-at-sea cases.
- NEVER invent document requirements, registration verification procedures (never say Aadhaar alone is sufficient), office responsibilities, scheme names, benefit amounts, eligibility rules, deadlines, or application procedures.
- If a procedure/eligibility is unverified, say clearly it needs official checking ("అధికారికంగా check చేసి చెప్తాను")."""

UNCLEAR_RESPONSE_TE = "క్షమించండి అండీ, మీ మాట సరిగ్గా వినిపించలేదు. దయచేసి మళ్ళీ చెప్తారా?"
ERROR_FALLBACK_TE = "క్షమించండి అండీ, చిన్న సాంకేతిక సమస్య వచ్చింది. దయచేసి మళ్ళీ చెప్తారా?"
RATE_LIMIT_FALLBACK_TE = "క్షమించండి అండీ, ప్రస్తుతం సేవలో ఎక్కువ రద్దీ ఉంది. దయచేసి కొద్దిసేపటి తర్వాత మళ్ళీ ప్రయత్నించండి."

SENTENCE_BOUNDARY_RE = re.compile(r"([.!?।\n]+|\s{2,})")
MARKDOWN_RE = re.compile(r"[*_`#>•]+")
LIST_PREFIX_RE = re.compile(r"^\s*\d+[.)]\s*", re.MULTILINE)

# Deterministic cleanup for any formal textbook phrases if the LLM slips
FORMAL_TO_SPOKEN_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("నమోదు చేయబడినారా", "registration చేసుకున్నారా"),
    ("నమోదు చేసుకున్నారా", "registration చేసుకున్నారా"),
    ("దరఖాస్తు చేయవచ్చు", "apply చేసుకోవచ్చు"),
    ("దరఖాస్తు చేసుకోవచ్చు", "apply చేసుకోవచ్చు"),
    ("సంప్రదించారు", "మాట్లాడారు"),
    ("సంతోషంగా కలుసుకున్నాం", "మంచిదండీ"),
    ("అవసరమైన పత్రాలు", "documents"),
    ("పత్రాలు", "documents"),
    ("పత్రం", "document"),
    ("చింతించకండి", "కంగారు పడకండి"),
    ("మరణ సర్టిఫేట్", "death certificate"),
    ("పొందడానికి", "తీసుకోవడానికి"),
    ("ఎప్పుడెప్పుడు జరిగింది", "ఎప్పుడు జరిగింది"),
)


def sanitize_voice_text(text: str) -> str:
    """
    Ensures spoken Telugu/Tenglish output is clean, free of markdown/formatting,
    and free of overly formal textbook phrases before both TTS and subtitles.
    """
    cleaned = MARKDOWN_RE.sub("", text)
    cleaned = LIST_PREFIX_RE.sub("", cleaned)
    for formal, spoken in FORMAL_TO_SPOKEN_REPLACEMENTS:
        cleaned = cleaned.replace(formal, spoken)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class AgentState(TypedDict):
    history: list[dict[str, str]]
    user_text: str
    prepared_messages: list[dict[str, str]]


def _prepare_messages_node(state: AgentState) -> AgentState:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in state["history"][-16:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": state["user_text"]})
    return {**state, "prepared_messages": messages}


def _build_conversation_graph():
    """
    LangGraph state graph for Phase 1 conversation preparation.
    Structured so Phase 2+ can insert incident classification, info-gap tracking,
    and scheme retrieval nodes seamlessly.
    """
    graph = StateGraph(AgentState)
    graph.add_node("prepare_messages", _prepare_messages_node)
    graph.add_edge(START, "prepare_messages")
    graph.add_edge("prepare_messages", END)
    return graph.compile()


class VoiceLLMService:
    def __init__(self, api_key: str, model: str = "openai/gpt-oss-20b") -> None:
        self.api_key = api_key
        self.model = model
        self._client = AsyncGroq(api_key=api_key, max_retries=0) if api_key else None
        self._graph = _build_conversation_graph()

    @staticmethod
    def is_meaningful_transcript(text: str) -> bool:
        cleaned = text.strip()
        if not cleaned or len(cleaned) < 2:
            return False
        if not any(ch.isalnum() for ch in cleaned):
            return False
        return True

    async def stream_reply_sentences(
        self,
        user_text: str,
        history: list[ConversationTurn],
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[str]:
        """
        Runs LangGraph state preparation and streams Groq LLM response
        in natural sentence/clause chunks for low-latency TTS synthesis.
        Both TTS and live subtitles consume these exact sanitized chunks.
        """
        if not self.is_meaningful_transcript(user_text):
            yield UNCLEAR_RESPONSE_TE
            return

        if not self._client:
            raise ValueError("GROQ_API_KEY is not configured")

        graph_input: AgentState = {
            "history": [{"role": t.role, "content": t.content} for t in history],
            "user_text": user_text.strip(),
            "prepared_messages": [],
        }
        result = await self._graph.ainvoke(graph_input)
        messages = result["prepared_messages"]

        try:
            stream = await self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=0.35,
                max_tokens=320,
                stream=True,
            )
        except RateLimitError as exc:
            logger.warning("Groq rate limit reached (%s): %s", self.model, exc)
            yield RATE_LIMIT_FALLBACK_TE
            return

        buffer = ""
        emitted_any = False

        async for chunk in stream:
            if cancel_event.is_set():
                return
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if not delta:
                continue
            buffer += delta

            if SENTENCE_BOUNDARY_RE.search(buffer):
                to_emit = sanitize_voice_text(buffer)
                if to_emit:
                    emitted_any = True
                    yield to_emit + " "
                buffer = ""
            elif len(buffer) >= 85 and " " in buffer:
                head, tail = buffer.rsplit(" ", 1)
                to_emit = sanitize_voice_text(head)
                if to_emit:
                    emitted_any = True
                    yield to_emit + " "
                buffer = tail

        if not cancel_event.is_set():
            tail = sanitize_voice_text(buffer)
            if tail:
                emitted_any = True
                yield tail
            elif not emitted_any:
                yield UNCLEAR_RESPONSE_TE
