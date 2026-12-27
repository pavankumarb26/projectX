import asyncio
import json
import logging
import re
from typing import Any, AsyncIterator, Literal, Optional, TypedDict

from groq import AsyncGroq, RateLimitError
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, field_validator

from backend.models.case import (
    CaseStateData,
    CaseStatus,
    ConflictRecord,
    DeathConfirmationStatus,
    FactRecord,
    IncidentCategory,
    UrgencyLevel,
    VerificationSource,
)
from backend.models.voice import ConversationTurn
from backend.services.llm_service import (
    RATE_LIMIT_FALLBACK_TE,
    SENTENCE_BOUNDARY_RE,
    SYSTEM_PROMPT,
    UNCLEAR_RESPONSE_TE,
    VoiceLLMService,
    sanitize_voice_text,
)
from backend.services.evidence_verifier import _extract_normalized_numbers
from backend.services.research_pipeline import GovernmentResearchPipeline

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = """You extract structured facts from a Telugu/Tenglish conversation with a fisherman's family in Andhra Pradesh.
Return ONLY valid JSON matching the schema. Never invent facts not stated by the user.
If the user only greets ("నమస్కారం", "హలో", "hello"), set is_greeting_only=true and leave all other fields null/empty.

Unknown answers:
- If the user says "నాకెలా తెలుస్తుంది?", "తెలియదు", "గుర్తులేదు", "I don't know", or "teliyadu" to the last question, set user_does_not_know_last_question=true.
- If they specifically don't know registration, also set is_registered="unknown".

Death vs Missing vs Unknown Condition (CRITICAL):
- Set death_confirmation_status="confirmed" or "body_recovered" ONLY if the user clearly states death is confirmed (body recovered, doctor/police confirmed, or funeral happened).
- Set death_confirmation_status="unconfirmed" if the family only suspects death without confirmation, or an accident happened and the fisherman's condition is unknown.
- Set death_confirmation_status="missing_presumed_alive" if the fisherman went to sea and has not returned (category="missing_at_sea").

Categories:
- fisherman_death: fisherman death is reported or suspected
- missing_at_sea: fisherman went to sea and has not returned / missing
- fishing_accident_injury: fisherman injured in boat/sea accident (or accident reported with unknown condition)
- permanent_disability: permanent disability from fishing
- boat_damage_livelihood_loss: boat/net damaged, storm loss, livelihood loss
- other_welfare_enquiry: other welfare enquiry"""


class ExtractedTurnUpdate(BaseModel):
    is_greeting_only: bool = False
    incident_category: Optional[IncidentCategory] = None
    happened_at_sea: Optional[bool] = None
    death_confirmation_status: Optional[DeathConfirmationStatus] = None
    incident_date: Optional[str] = None
    incident_location: Optional[str] = None
    incident_circumstances: Optional[str] = None
    caller_name: Optional[str] = None
    caller_relation: Optional[str] = None
    affected_person_name: Optional[str] = None
    village: Optional[str] = None
    district: Optional[str] = None
    is_registered: Optional[bool | Literal["unknown"]] = None
    authorities_notified: Optional[bool] = None
    documents_available: list[str] = Field(default_factory=list)
    assistance_requirements: list[str] = Field(default_factory=list)
    is_severe_medical_emergency: bool = False
    user_does_not_know_last_question: bool = False

    @field_validator("documents_available", "assistance_requirements", mode="before")
    @classmethod
    def _coerce_to_list(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return [v] if v.strip() else []
        return v

    @field_validator(
        "is_greeting_only",
        "is_severe_medical_emergency",
        "user_does_not_know_last_question",
        mode="before",
    )
    @classmethod
    def _none_to_false(cls, v: Any) -> bool:
        return False if v is None else v

    @field_validator("death_confirmation_status", mode="before")
    @classmethod
    def _coerce_death_status(cls, v: Any) -> Optional[DeathConfirmationStatus]:
        if v is None or v == "":
            return None
        if isinstance(v, DeathConfirmationStatus):
            return v
        if isinstance(v, str):
            norm = v.strip().lower()
            if norm in ("unknown", "unclear"):
                return DeathConfirmationStatus.UNCONFIRMED
            try:
                return DeathConfirmationStatus(norm)
            except ValueError:
                return None
        return None


QUESTION_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "incident_category": (
        "Understand what happened to the fisherman or family.",
        "Ask gently what incident happened (death, missing at sea, injury, or boat damage) without asking what help they want.",
    ),
    "happened_at_sea": (
        "Clarify whether the incident happened at sea while fishing or elsewhere.",
        "Ask whether it happened at sea during fishing or somewhere else.",
    ),
    "death_confirmation_status": (
        "Clarify whether death is confirmed and whether the body was recovered.",
        "Gently ask if the death is confirmed and whether the body was recovered.",
    ),
    "incident_date": (
        "Identify when the incident happened.",
        "Ask when this incident happened.",
    ),
    "incident_location": (
        "Identify where the incident happened (coast, harbour, village, or hospital).",
        "Ask where this happened (near which coast, harbour, or village).",
    ),
    "registration.is_registered": (
        "Check if the fisherman is registered with the Fisheries Department.",
        "Ask if the fisherman has registration with the Fisheries Department.",
    ),
    "authorities_notified": (
        "Check if police, Marine Police, or Coast Guard were informed.",
        "Ask whether police, Marine Police, or Coast Guard have been informed yet.",
    ),
    "documents_available": (
        "Identify which documents the family currently has.",
        "Ask what documents they currently have (like Aadhaar, fisheries card, or ration card).",
    ),
    "person_and_family.district": (
        "Identify the family's district or village for local office guidance.",
        "Ask which village and district they are calling from.",
    ),
    "incident_circumstances": (
        "Understand the specific details of their request.",
        "Ask for a few more details about what happened.",
    ),
}

CATEGORY_QUESTION_ORDER: dict[IncidentCategory, list[str]] = {
    IncidentCategory.UNKNOWN: ["incident_category"],
    IncidentCategory.MISSING_AT_SEA: [
        "authorities_notified",
        "incident_date",
        "incident_location",
        "person_and_family.district",
        "registration.is_registered",
    ],
    IncidentCategory.FISHERMAN_DEATH: [
        "death_confirmation_status",
        "happened_at_sea",
        "incident_date",
        "incident_location",
        "authorities_notified",
        "person_and_family.district",
        "registration.is_registered",
        "documents_available",
    ],
    IncidentCategory.FISHING_ACCIDENT_INJURY: [
        "happened_at_sea",
        "incident_location",
        "incident_date",
        "registration.is_registered",
        "authorities_notified",
        "documents_available",
        "person_and_family.district",
    ],
    IncidentCategory.PERMANENT_DISABILITY: [
        "happened_at_sea",
        "incident_date",
        "incident_location",
        "registration.is_registered",
        "documents_available",
        "person_and_family.district",
    ],
    IncidentCategory.BOAT_DAMAGE_LIVELIHOOD_LOSS: [
        "incident_date",
        "incident_location",
        "registration.is_registered",
        "authorities_notified",
        "documents_available",
        "person_and_family.district",
    ],
    IncidentCategory.OTHER_WELFARE_ENQUIRY: [
        "incident_circumstances",
        "registration.is_registered",
        "person_and_family.district",
    ],
}


CANONICAL_TELUGU_QUESTIONS: dict[str, str] = {
    "incident_category": "చెప్పండి, ఇంట్లో ఏం జరిగిందో కొంచెం వివరంగా చెప్తారా?",
    "death_confirmation_status": "వారు చనిపోయినట్టు నిర్ధారణ అయిందా, లేదా ఇంకా ఆచూకీ తెలియదా?",
    "happened_at_sea": "ఇది సముద్రంలో వేటకు వెళ్ళినప్పుడు జరిగిందా, లేక వేరే చోట జరిగిందా?",
    "incident_date": "ఇది ఎప్పుడు జరిగింది?",
    "incident_location": "ఇది ఏ తీరానికి లేదా హార్బర్‌కి దగ్గరగా జరిగింది?",
    "authorities_notified": "పోలీసులకు లేదా Marine Police కి సమాచారం ఇచ్చారా?",
    "person_and_family.district": "మీరు ఏ గ్రామం లేదా జిల్లా నుండి మాట్లాడుతున్నారు?",
    "registration.is_registered": "ఆయన Fisheries Department దగ్గర registration చేసుకున్నారా?",
    "documents_available": "ప్రస్తుతం మీ దగ్గర ఏమైనా documents ఉన్నాయా?",
    "incident_circumstances": "అసలు ఏం జరిగిందో కొంచెం వివరంగా చెప్తారా?",
}

VERIFICATION_NEEDED_TE = "అధికారికంగా ఏ documents కావాలి, ఏ department లో process చేయాలో కేసు వివరాలు తీసుకున్నాక check చేసి చెప్తాను."

FORBIDDEN_GENERIC_PHRASES = (
    "ఏ విధంగా సహాయం కోరుతున్నారు",
    "ఏ సహాయం కావాలి",
    "ఏమి జరిగింది, ఏ సహాయం",
    "ఏ సేవ లేదా సాయం",
    "ఏ సహాయం చేస్తారో",
)

UNVERIFIED_DOC_MARKERS = (
    "మరణ ధృవీకరణ",
    "బోట్ రిజిస్ట్రేషన్",
    "గుర్తింపు documents",
    "death certificate",
    "post mortem",
    "fir copy",
)

UNVERIFIED_PROC_MARKERS = (
    "నివేదిక ఇవ్వాలి",
    "దరఖాస్తు చేయ",
    "apply చేయ",
    "submit చేయ",
)

UNVERIFIED_AUTH_MARKERS = (
    "సముద్ర శాఖ",
    "పోలీసు, హాస్పిటల్",
    "fisheries office",
    "fisheries department వద్ద",
    "sachivalayam",
    "మండల ఆఫీస్",
    "mro office",
)

UNVERIFIED_ELIGIBILITY_MARKERS = (
    "ఖచ్చితంగా అర్హులు",
    "అర్హత ఉంది",
    "మీకు వస్తుంది",
    "definitely eligible",
    "eligible for sure",
)

MONETARY_AMOUNT_RE = re.compile(
    r"(?:₹\s*\d[\d,]*(?:\.\d+)?|\b(?:rs\.?|inr)\s*\d[\d,]*(?:\.\d+)?|\b\d+(?:\.\d+)?\s*(?:lakh|lakhs|crore|crores|thousand|లక్ష|లక్షల|లక్షలు|కోటి|కోట్ల|వేలు|రూపాయలు))",
    re.IGNORECASE,
)
SAFE_HELPLINE_NUMBERS = {"1554", "108", "100", "112"}


def _extract_deterministic_signals(
    user_text: str,
    parsed: ExtractedTurnUpdate,
    current_state: CaseStateData,
) -> ExtractedTurnUpdate:
    """
    Context-aware deterministic fallback for Telugu/Tenglish sentences when LLM
    extraction returns empty/invalid JSON or misses clear incident signals.
    Uses full-sentence negation/context checks, never isolated keywords.
    """
    text = user_text.strip()
    low = text.lower()
    out = parsed.model_copy(deep=True)

    # Full-sentence location / sea-vs-land checks (check explicit land/negation before sea)
    land_cues = ("ఇంటి దగ్గర", "ఇంట్లో", "at home", "on land", "ఇంటి వద్ద")
    sea_negated = ("సముద్రంలో కాదు", "not at sea")
    sea_cues = ("సముద్రంలో", "వేటకెళ్ళేటప్పుడు", "వేటకు", "sea lo", "at sea", "fishing")

    if any(c in low for c in land_cues) or any(c in low for c in sea_negated):
        if out.happened_at_sea is None:
            out.happened_at_sea = False
        if not out.incident_location and any(c in low for c in land_cues):
            out.incident_location = "ఇంటి దగ్గర"
    elif any(c in low for c in sea_cues):
        if out.happened_at_sea is None:
            out.happened_at_sea = True

    # Missing at sea (separate from death-at-sea)
    missing_cues = (
        "కనిపించడం లేదు",
        "తిరిగి రాలేదు",
        "ఆచూకీ లేదు",
        "missing",
        "kanipinchadam ledu",
        "tirigi raledu",
    )
    uncertain_death_cues = (
        "చనిపోయారో లేదో",
        "బతికి ఉన్నారో లేదో",
        "chanipoyaro ledo",
    )
    death_cues = ("చనిపోయారు", "మరణించారు", "చనిపోయాడు", "chanipoyaru", "died")
    body_recovered_cues = ("బాడీ దొరికింది", "మృతదేహం దొరికింది", "body dorikindi", "body recovered")

    if any(c in low for c in uncertain_death_cues):
        if out.incident_category is None and current_state.incident_category == IncidentCategory.UNKNOWN:
            out.incident_category = IncidentCategory.FISHERMAN_DEATH
        if out.death_confirmation_status is None:
            out.death_confirmation_status = DeathConfirmationStatus.UNCONFIRMED
    elif any(c in low for c in missing_cues) and not any(c in low for c in death_cues):
        has_sea_evidence = (
            out.happened_at_sea is True
            or current_state.happened_at_sea is True
            or any(
                c in low
                for c in ("సముద్రంలో", "వేటకు", "వేటకెళ్ళేటప్పుడు", "బోటులో", "sea", "fishing", "boat")
            )
        )
        if out.death_confirmation_status is None:
            out.death_confirmation_status = DeathConfirmationStatus.MISSING_PRESUMED_ALIVE
        if has_sea_evidence:
            if out.incident_category is None:
                out.incident_category = IncidentCategory.MISSING_AT_SEA
            if out.happened_at_sea is None:
                out.happened_at_sea = True
        else:
            # Missing person with unknown location: do NOT assume missing_at_sea
            if out.incident_category == IncidentCategory.MISSING_AT_SEA:
                out.incident_category = None
            if not out.incident_circumstances:
                out.incident_circumstances = "Person reported missing; location unknown"
    elif any(c in low for c in death_cues):
        if out.incident_category is None:
            out.incident_category = IncidentCategory.FISHERMAN_DEATH
        if any(c in low for c in body_recovered_cues):
            if out.death_confirmation_status is None:
                out.death_confirmation_status = DeathConfirmationStatus.BODY_RECOVERED
        elif out.death_confirmation_status is None:
            # Family reported death without explicit confirmation/body recovery -> unconfirmed until clarified
            out.death_confirmation_status = DeathConfirmationStatus.UNCONFIRMED
    elif any(c in low for c in body_recovered_cues):
        if out.death_confirmation_status is None:
            out.death_confirmation_status = DeathConfirmationStatus.BODY_RECOVERED

    return out


def _reply_violates_guards(
    text: str,
    case_state: CaseStateData,
    verified_claims_by_type: dict[str, list[Any]],
    confirmed_eligible: bool = False,
) -> bool:
    low = text.lower()
    if case_state.incident_category != IncidentCategory.UNKNOWN:
        if any(p in text for p in FORBIDDEN_GENERIC_PHRASES):
            return True

    # 1. Benefit amount: check monetary/currency mentions independently
    if MONETARY_AMOUNT_RE.search(text):
        mentioned_nums = {
            n for n in _extract_normalized_numbers(text) if n not in SAFE_HELPLINE_NUMBERS
        }
        verified_benefit_claims = verified_claims_by_type.get("benefit_amount", [])
        if not verified_benefit_claims:
            return True
        allowed_nums: set[str] = set()
        for cl in verified_benefit_claims:
            if isinstance(cl, dict):
                val_str = str(cl.get("claim_value", ""))
            elif hasattr(cl, "claim_value"):
                val_str = str(getattr(cl, "claim_value", ""))
            else:
                val_str = str(cl)
            allowed_nums |= _extract_normalized_numbers(val_str)
        if mentioned_nums and not mentioned_nums.issubset(allowed_nums):
            return True

    # 2. Required documents: independent check
    if "required_documents" not in verified_claims_by_type:
        if any(m in low for m in UNVERIFIED_DOC_MARKERS):
            return True

    # 3. Application procedure: independent check (does NOT authorize authority)
    if "application_procedure" not in verified_claims_by_type:
        if any(m in low for m in UNVERIFIED_PROC_MARKERS):
            return True

    # 4. Responsible authority: independent check (does NOT authorize procedure)
    # Allow emergency safety guidance (Coast Guard 1554 / Marine Police) during EMERGENCY.
    is_emergency_guidance = case_state.urgency == UrgencyLevel.EMERGENCY and any(
        k in low for k in ("1554", "108", "coast guard", "marine police")
    )
    if "responsible_authority" not in verified_claims_by_type and not is_emergency_guidance:
        if any(m in low for m in UNVERIFIED_AUTH_MARKERS):
            return True

    # 5. Eligibility conditions: never claim definitive eligibility unless confirmed_eligible
    if "eligibility_conditions" not in verified_claims_by_type or not confirmed_eligible:
        if any(m in low for m in UNVERIFIED_ELIGIBILITY_MARKERS):
            return True

    return False


def _build_override_reply(
    user_text: str,
    case_state: CaseStateData,
    verified_claims_by_type: dict[str, list[Any]],
) -> str:
    low = user_text.lower()
    asked_for_docs_or_help = any(
        w in low
        for w in (
            "document",
            "సహాయం",
            "process",
            "ఏం చేయాలో",
            "help",
            "assistance",
            "dabbulu",
            "డబ్బులు",
            "ఎంత",
            "eligible",
            "అర్హత",
            "ekkada",
            "ఎక్కడికి",
        )
    )
    q_key = case_state.next_question_key or "incident_category"
    if q_key.startswith("resolve_conflict:"):
        question = "ముందుగా ఒక విషయం clear చేయగలరా, ఈ సంఘటన ఎక్కడ జరిగింది?"
    else:
        question = CANONICAL_TELUGU_QUESTIONS.get(
            q_key, CANONICAL_TELUGU_QUESTIONS["incident_category"]
        )

    verified_types = set(verified_claims_by_type.keys())
    if not verified_types and asked_for_docs_or_help:
        return f"{VERIFICATION_NEEDED_TE} {question}"
    if (
        "required_documents" not in verified_types
        and any(w in low for w in ("document", "documents"))
    ):
        return f"{VERIFICATION_NEEDED_TE} {question}"
    if (
        "benefit_amount" not in verified_types
        and any(w in low for w in ("dabbulu", "డబ్బులు", "ఎంత", "amount", "compensation"))
    ):
        return f"{VERIFICATION_NEEDED_TE} {question}"
    if asked_for_docs_or_help:
        return f"{VERIFICATION_NEEDED_TE} {question}"
    return question


def _record_fact(
    state: CaseStateData,
    field_key: str,
    new_value: Any,
    track_conflict: bool = True,
) -> None:
    """
    Store family-reported fact and detect conflicts if a previously
    recorded value meaningfully differs.
    """
    if new_value is None or new_value == "" or new_value == []:
        return

    existing = state.known_facts.get(field_key)
    if existing is not None and track_conflict:
        if isinstance(existing.value, str) and isinstance(new_value, str):
            prev_norm = existing.value.strip().lower()
            new_norm = new_value.strip().lower()
            # Refining generic "sea" / "సముద్రంలో" -> specific coast/city is not a conflict
            is_refinement = (
                prev_norm in ("sea", "at sea", "ocean", "సముద్రంలో", "సముద్రం")
                and prev_norm != new_norm
            )
            same = (prev_norm == new_norm) or is_refinement
        else:
            same = existing.value == new_value
        if not same and existing.value != "unknown":
            state.conflicting_information.append(
                ConflictRecord(
                    field_name=field_key,
                    previous_value=existing.value,
                    new_value=new_value,
                    source=VerificationSource.FAMILY_REPORTED,
                )
            )

    state.known_facts[field_key] = FactRecord(
        field_name=field_key,
        value=new_value,
        source=VerificationSource.FAMILY_REPORTED,
        confidence="medium",
    )


UNKNOWN_REPLY_PHRASES = (
    "నాకెలా తెలుస్తుంది",
    "తెలియదు",
    "గుర్తులేదు",
    "i don't know",
    "i dont know",
    "don't know",
    "dont know",
    "teliyadu",
    "gurtuledu",
    "no idea",
)

AMBIGUOUS_LOCATIONS = {
    "visakhapatnam",
    "vizag",
    "విశాఖపట్నం",
    "kakinada",
    "కాకినాడ",
    "machilipatnam",
    "మచిలీపట్నం",
    "srikakulam",
    "శ్రీకాకుళం",
    "nellore",
    "నెల్లూరు",
    "bapatla",
    "బాపట్ల",
    "sea",
    "సముద్రంలో",
}


GREETING_PHRASES = {
    "హలో",
    "నమస్కారం",
    "నమస్కారం అండీ",
    "నమస్తే",
    "hello",
    "hi",
    "hey",
    "namaskaram",
    "namaste",
}

GREETING_REPLY_TE = "నమస్కారం! మత్స్య ఆసరా కు స్వాగతం. చెప్పండి, మీకు ఏ విషయంలో సహాయం కావాలి?"


def is_greeting_only(text: str) -> bool:
    norm = re.sub(r"[.!?,।\s]+", " ", text.strip().lower()).strip()
    return norm in GREETING_PHRASES


def is_unknown_reply(text: str) -> bool:
    norm = text.strip().lower()
    return any(p in norm for p in UNKNOWN_REPLY_PHRASES)


def is_ambiguous_location(loc: Optional[str]) -> bool:
    if not loc:
        return False
    return loc.strip().lower() in AMBIGUOUS_LOCATIONS


def apply_extracted_update(
    case_state: CaseStateData,
    update: ExtractedTurnUpdate,
    user_text: str = "",
) -> CaseStateData:
    """Deterministically merge extracted facts into CaseStateData and recompute gaps."""
    state = case_state.model_copy(deep=True)

    # Handle "I don't know" / "నాకెలా తెలుస్తుంది?" for the previously asked field
    last_asked = state.next_question_key
    if (
        (update.user_does_not_know_last_question or is_unknown_reply(user_text))
        and last_asked
        and last_asked != "incident_category"
        and not last_asked.startswith("resolve_conflict:")
        and last_asked not in state.known_facts
    ):
        state.known_facts[last_asked] = FactRecord(
            field_name=last_asked,
            value="unknown",
            source=VerificationSource.FAMILY_REPORTED,
            confidence="medium",
            notes="Family did not know; investigate officially later.",
        )
        if last_asked == "registration.is_registered":
            state.registration.is_registered = "unknown"

    if update.incident_category and update.incident_category != IncidentCategory.UNKNOWN:
        if (
            state.incident_category != IncidentCategory.UNKNOWN
            and state.incident_category != update.incident_category
        ):
            prev_cat = state.incident_category
            _record_fact(state, "incident_category", update.incident_category.value)
            state.known_facts["incident_category"].value = prev_cat.value
            state.incident_category = prev_cat
        else:
            state.known_facts["incident_category"] = FactRecord(
                field_name="incident_category",
                value=update.incident_category.value,
                source=VerificationSource.FAMILY_REPORTED,
            )
            state.incident_category = update.incident_category

    if update.happened_at_sea is not None:
        if (
            state.happened_at_sea is not None
            and state.happened_at_sea != update.happened_at_sea
        ):
            prev_sea = state.happened_at_sea
            _record_fact(state, "happened_at_sea", update.happened_at_sea)
            state.known_facts["happened_at_sea"].value = prev_sea
            state.happened_at_sea = prev_sea
        else:
            _record_fact(state, "happened_at_sea", update.happened_at_sea)
            state.happened_at_sea = update.happened_at_sea

    if (
        update.death_confirmation_status is not None
        and update.death_confirmation_status != DeathConfirmationStatus.NOT_APPLICABLE
    ):
        if (
            state.death_confirmation_status != DeathConfirmationStatus.NOT_APPLICABLE
            and state.death_confirmation_status != update.death_confirmation_status
        ):
            prev_dcs = state.death_confirmation_status
            _record_fact(
                state, "death_confirmation_status", update.death_confirmation_status.value
            )
            state.known_facts["death_confirmation_status"].value = prev_dcs.value
            state.death_confirmation_status = prev_dcs
        else:
            _record_fact(
                state, "death_confirmation_status", update.death_confirmation_status.value
            )
            state.death_confirmation_status = update.death_confirmation_status

    if update.incident_date:
        _record_fact(state, "incident_date", update.incident_date)
        state.incident_date = update.incident_date

    if update.incident_location:
        _record_fact(state, "incident_location", update.incident_location)
        state.incident_location = update.incident_location

    if update.incident_circumstances:
        _record_fact(
            state,
            "incident_circumstances",
            update.incident_circumstances,
            track_conflict=False,
        )
        state.incident_circumstances = update.incident_circumstances

    if update.caller_name:
        _record_fact(state, "person_and_family.caller_name", update.caller_name)
        state.person_and_family.caller_name = update.caller_name

    if update.caller_relation:
        _record_fact(state, "person_and_family.caller_relation", update.caller_relation)
        state.person_and_family.caller_relation = update.caller_relation

    if update.affected_person_name:
        _record_fact(
            state, "person_and_family.affected_person_name", update.affected_person_name
        )
        state.person_and_family.affected_person_name = update.affected_person_name

    if update.village:
        _record_fact(state, "person_and_family.village", update.village)
        state.person_and_family.village = update.village

    if update.district:
        _record_fact(state, "person_and_family.district", update.district)
        state.person_and_family.district = update.district

    if update.is_registered is not None:
        _record_fact(state, "registration.is_registered", update.is_registered)
        state.registration.is_registered = update.is_registered

    if update.authorities_notified is not None:
        _record_fact(state, "authorities_notified", update.authorities_notified)
        state.authorities_notified = update.authorities_notified

    if update.documents_available:
        merged_docs = list(dict.fromkeys([*state.documents_available, *update.documents_available]))
        state.documents_available = merged_docs
        _record_fact(state, "documents_available", merged_docs)

    if update.assistance_requirements:
        merged_req = list(
            dict.fromkeys([*state.assistance_requirements, *update.assistance_requirements])
        )
        state.assistance_requirements = merged_req

    # Urgency classification
    if state.incident_category == IncidentCategory.MISSING_AT_SEA:
        state.urgency = UrgencyLevel.EMERGENCY
    elif state.death_confirmation_status == DeathConfirmationStatus.UNCONFIRMED:
        state.urgency = UrgencyLevel.EMERGENCY
    elif (
        state.incident_category == IncidentCategory.FISHING_ACCIDENT_INJURY
        and update.is_severe_medical_emergency
    ):
        state.urgency = UrgencyLevel.EMERGENCY
    elif state.incident_category == IncidentCategory.FISHERMAN_DEATH:
        state.urgency = UrgencyLevel.HIGH

    # Recompute missing information and next question deterministically
    required_order = list(
        CATEGORY_QUESTION_ORDER.get(state.incident_category, ["incident_category"])
    )
    if (
        state.incident_category == IncidentCategory.FISHING_ACCIDENT_INJURY
        and state.death_confirmation_status == DeathConfirmationStatus.UNCONFIRMED
        and "death_confirmation_status" not in required_order
    ):
        required_order.insert(0, "death_confirmation_status")

    missing: list[str] = []
    for key in required_order:
        fact = state.known_facts.get(key)
        if fact is None:
            missing.append(key)
        elif (
            key == "death_confirmation_status"
            and fact.value == DeathConfirmationStatus.UNCONFIRMED.value
            and "Family did not know" not in fact.notes
        ):
            # Keep unconfirmed death/condition prioritized for clarification unless user already said unknown
            missing.append(key)
    state.missing_information = missing

    unresolved_conflicts = [c for c in state.conflicting_information if not c.resolved]
    if unresolved_conflicts:
        c = unresolved_conflicts[0]
        state.next_question_key = f"resolve_conflict:{c.field_name}"
        state.next_question_reason = (
            f"Clarify conflicting {c.field_name}: previously '{c.previous_value}', now '{c.new_value}'."
        )
    elif (
        state.incident_category == IncidentCategory.UNKNOWN
        and state.death_confirmation_status == DeathConfirmationStatus.MISSING_PRESUMED_ALIVE
        and state.happened_at_sea is None
    ):
        state.urgency = UrgencyLevel.HIGH
        state.next_question_key = "happened_at_sea"
        state.next_question_reason = (
            "Clarify where and under what circumstances the person went missing (at sea/fishing or elsewhere)."
        )
    elif missing:
        next_key = missing[0]
        state.next_question_key = next_key
        state.next_question_reason = QUESTION_DESCRIPTIONS.get(
            next_key, ("Gather missing case detail.", "")
        )[0]
    elif is_ambiguous_location(state.incident_location) and "incident_location_detail" not in state.known_facts:
        state.next_question_key = "incident_location"
        state.next_question_reason = (
            f"Clarify specific harbour, coast, or village for '{state.incident_location}'."
        )
    else:
        state.next_question_key = None
        state.next_question_reason = "Core intake facts collected; ready for Phase 3 verification."
        if state.case_status == CaseStatus.INTAKE_IN_PROGRESS:
            state.case_status = CaseStatus.READY_FOR_RESEARCH

    return state


class CaseGraphState(TypedDict):
    case_state: CaseStateData
    history: list[dict[str, str]]
    user_text: str
    verified_evidence: list[dict[str, Any]]
    verified_claim_types: list[str]
    verified_claims_by_type: dict[str, list[Any]]
    confirmed_eligible: bool
    research_context: str
    has_verified_claims: bool
    action_plan: Optional[Any]
    extracted: Optional[dict[str, Any]]
    updated_case_state: Optional[CaseStateData]
    prepared_messages: list[dict[str, str]]
    rate_limited: bool


class CaseUnderstandingAgent:
    """
    Phase 2/3 LangGraph orchestrator:
    extract_and_classify -> update_case_memory -> research_knowledge -> prepare_reply
    """

    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-oss-20b",
        research_pipeline: Optional[GovernmentResearchPipeline] = None,
        research_timeout_sec: float = 10.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self._client = AsyncGroq(api_key=api_key, max_retries=0) if api_key else None
        self._research_pipeline = research_pipeline
        self._research_timeout_sec = research_timeout_sec
        self.last_action_plans: dict[str, Any] = {}
        self._graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(CaseGraphState)
        graph.add_node("extract_and_classify", self._extract_and_classify_node)
        graph.add_node("update_case_memory", self._update_case_memory_node)
        graph.add_node("research_knowledge", self._research_knowledge_node)
        graph.add_node("prepare_reply", self._prepare_reply_node)

        graph.add_edge(START, "extract_and_classify")
        graph.add_edge("extract_and_classify", "update_case_memory")
        graph.add_edge("update_case_memory", "research_knowledge")
        graph.add_edge("research_knowledge", "prepare_reply")
        graph.add_edge("prepare_reply", END)
        return graph.compile()

    async def _extract_and_classify_node(self, state: CaseGraphState) -> CaseGraphState:
        if not self._client:
            return {
                **state,
                "extracted": ExtractedTurnUpdate().model_dump(),
                "rate_limited": False,
            }

        user_text = state["user_text"]
        last_asked = state["case_state"].next_question_key

        if is_greeting_only(user_text):
            return {
                **state,
                "extracted": ExtractedTurnUpdate(is_greeting_only=True).model_dump(),
                "rate_limited": False,
            }

        if (
            is_unknown_reply(user_text)
            and last_asked
            and last_asked != "incident_category"
            and not last_asked.startswith("resolve_conflict:")
        ):
            return {
                **state,
                "extracted": ExtractedTurnUpdate(
                    user_does_not_know_last_question=True
                ).model_dump(),
                "rate_limited": False,
            }

        case_summary = {
            "category": state["case_state"].incident_category.value,
            "known": {
                k: v.value for k, v in state["case_state"].known_facts.items()
            },
            "last_asked": last_asked,
        }
        last_turn = state["history"][-1:]
        prompt_user = (
            f"State: {json.dumps(case_summary, ensure_ascii=False)}\n"
            f"Prev: {json.dumps(last_turn, ensure_ascii=False)}\n"
            f"User: {user_text}"
        )

        try:
            resp = await self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_user},
                ],
                temperature=0.0,
                max_tokens=480,
            )
            raw_text = (resp.choices[0].message.content or "{}").strip()
            start_idx = raw_text.find("{")
            end_idx = raw_text.rfind("}")
            raw_json = (
                raw_text[start_idx : end_idx + 1]
                if start_idx != -1 and end_idx != -1 and end_idx >= start_idx
                else "{}"
            )
            parsed = ExtractedTurnUpdate.model_validate_json(raw_json)
            parsed = _extract_deterministic_signals(
                user_text, parsed, state["case_state"]
            )
            return {**state, "extracted": parsed.model_dump(), "rate_limited": False}
        except RateLimitError as exc:
            logger.warning("Groq rate limit reached during extraction (%s): %s", self.model, exc)
            return {
                **state,
                "extracted": ExtractedTurnUpdate().model_dump(),
                "rate_limited": True,
            }
        except Exception as exc:
            logger.warning("Fact extraction fallback due to error: %s", exc)
            parsed = _extract_deterministic_signals(
                user_text, ExtractedTurnUpdate(), state["case_state"]
            )
            return {**state, "extracted": parsed.model_dump(), "rate_limited": False}

        parsed = _extract_deterministic_signals(user_text, parsed, state["case_state"])
        return {**state, "extracted": parsed.model_dump(), "rate_limited": False}

    def _update_case_memory_node(self, state: CaseGraphState) -> CaseGraphState:
        extracted = ExtractedTurnUpdate.model_validate(state.get("extracted") or {})
        updated = apply_extracted_update(
            state["case_state"], extracted, user_text=state["user_text"]
        )
        return {**state, "updated_case_state": updated}

    async def _research_knowledge_node(self, state: CaseGraphState) -> CaseGraphState:
        updated = state["updated_case_state"] or state["case_state"]
        if state.get("rate_limited"):
            return state

        caller_evidence = state.get("verified_evidence") or []
        if caller_evidence:
            caller_by_type: dict[str, list[Any]] = {}
            for item in caller_evidence:
                for cl in item.get("verified_claims", []):
                    ct = cl.get("claim_type")
                    if ct:
                        caller_by_type.setdefault(ct, []).append(cl)
            return {
                **state,
                "verified_claim_types": sorted(caller_by_type.keys()),
                "verified_claims_by_type": caller_by_type,
                "confirmed_eligible": False,
                "has_verified_claims": bool(caller_by_type),
                "research_context": f"VERIFIED_EVIDENCE: {json.dumps(caller_evidence, ensure_ascii=False)}",
            }

        if self._research_pipeline is None:
            return {
                **state,
                "verified_claim_types": [],
                "verified_claims_by_type": {},
                "confirmed_eligible": False,
                "has_verified_claims": False,
                "research_context": "",
            }

        try:
            bundle = await asyncio.wait_for(
                self._research_pipeline.investigate(
                    user_text=state["user_text"],
                    case_state=updated,
                ),
                timeout=self._research_timeout_sec,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Research pipeline failed/timed out safely: %s", exc)
            return {
                **state,
                "verified_claim_types": [],
                "verified_claims_by_type": {},
                "confirmed_eligible": False,
                "has_verified_claims": False,
                "research_context": (
                    "RESEARCH_STATUS: UNAVAILABLE. Official government information could not be retrieved right now. "
                    "Tell the family clearly in simple Telugu that official details could not be checked right now and will need verification."
                ),
            }

        if not bundle.triggered:
            return {
                **state,
                "verified_claim_types": [],
                "verified_claims_by_type": {},
                "confirmed_eligible": False,
                "has_verified_claims": False,
                "research_context": "",
            }

        # Store full traceable research provenance without overwriting safety facts
        existing_urls = {
            r.get("official_source_url") for r in updated.research_references
        }
        for item in bundle.verified_evidence_dicts:
            if item.get("official_source_url") not in existing_urls:
                updated.research_references.append(
                    {
                        "record_id": item.get("record_id"),
                        "scheme_or_procedure_name": item.get("scheme_or_procedure_name"),
                        "official_source_url": item.get("official_source_url"),
                        "final_resolved_url": item.get("final_resolved_url"),
                        "go_reference": item.get("go_reference"),
                        "last_verified_date": item.get("last_verified_date"),
                        "verification_status": item.get("verification_status"),
                        "claim_ids": item.get("claim_ids", []),
                        "chunk_ids": item.get("chunk_ids", []),
                        "supporting_excerpts": item.get("supporting_excerpts", []),
                        "verified_at_timestamps": item.get("verified_at_timestamps", []),
                        "eligibility_status": item.get("eligibility_status"),
                        "document_checklist_status": item.get("document_checklist_status"),
                    }
                )
                existing_urls.add(item.get("official_source_url"))

        return {
            **state,
            "updated_case_state": updated,
            "verified_evidence": bundle.verified_evidence_dicts,
            "verified_claim_types": bundle.verified_claim_types,
            "verified_claims_by_type": bundle.verified_claims_by_type,
            "confirmed_eligible": bundle.confirmed_eligible,
            "research_context": bundle.llm_evidence_context,
            "has_verified_claims": bundle.has_verified_claims,
            "action_plan": bundle.action_plan,
        }

    def _prepare_reply_node(self, state: CaseGraphState) -> CaseGraphState:
        updated = state["updated_case_state"] or state["case_state"]
        known_summary = {k: v.value for k, v in updated.known_facts.items()}

        guidance_lines = [
            f"CASE CONTEXT (family-reported, not yet officially verified): category={updated.incident_category.value}, urgency={updated.urgency.value}",
            f"KNOWN FACTS (do NOT re-ask these): {json.dumps(known_summary, ensure_ascii=False)}",
        ]

        research_context = state.get("research_context") or ""
        if research_context:
            guidance_lines.append(research_context)
        else:
            guidance_lines.append(
                "VERIFIED_EVIDENCE: NONE (response-level). Do NOT list specific documents (no death certificate, Aadhaar, boat registration), department names, reporting steps, benefit amounts, or deadlines. If the user asks for documents or assistance, say clearly in simple Telugu that official details need to be checked after collecting basic case details, then ask ONLY the NEXT QUESTION."
            )

        if updated.incident_category != IncidentCategory.UNKNOWN:
            guidance_lines.append(
                "STRICT RULE: The incident is already known. NEVER ask 'ఏ సహాయం కావాలి?' or 'మీరు ఏ విధంగా సహాయం కోరుతున్నారు?'."
            )

        prev_asked = state["case_state"].next_question_key
        if (
            prev_asked
            and prev_asked in updated.known_facts
            and updated.known_facts[prev_asked].value == "unknown"
        ):
            guidance_lines.append(
                f"UNKNOWN ANSWER HANDLED: The family does not know '{prev_asked}'. Do NOT ask '{prev_asked}' again and do NOT invent any office/Aadhaar procedure. Reassure them briefly that Matsya Aasara will help check this later, then ask ONLY the single next question."
            )

        if is_ambiguous_location(updated.incident_location):
            guidance_lines.append(
                f"AMBIGUOUS LOCATION: '{updated.incident_location}' is broad. Clarify whether it happened at sea or at which harbour/village when appropriate."
            )

        if updated.urgency == UrgencyLevel.EMERGENCY and not updated.emergency_guidance_provided:
            if updated.incident_category == IncidentCategory.MISSING_AT_SEA:
                guidance_lines.append(
                    "URGENT EMERGENCY: Fisherman is missing at sea. Do NOT assume death. Immediately advise them to contact Marine Police, Coast Guard (1554), or local Fisheries Officer right now if not already done (never claim rescue has started). Then ask the single next question."
                )
            else:
                guidance_lines.append(
                    "URGENT EMERGENCY: Serious medical injury. Immediately advise getting urgent medical care / 108 ambulance if needed, then ask the single next question."
                )
            updated.emergency_guidance_provided = True
            updated.case_status = CaseStatus.EMERGENCY_GUIDANCE_GIVEN

        if updated.next_question_key:
            if updated.next_question_key.startswith("resolve_conflict:"):
                field = updated.next_question_key.split(":", 1)[1]
                guidance_lines.append(
                    f"NEXT QUESTION (ONLY ask this one): Politely clarify the conflicting information for '{field}' ({updated.next_question_reason})."
                )
            else:
                instruction = QUESTION_DESCRIPTIONS.get(
                    updated.next_question_key, ("", "Ask the next helpful question.")
                )[1]
                guidance_lines.append(
                    f"NEXT QUESTION (ONLY ask this one): {instruction}"
                )
        else:
            guidance_lines.append(
                "All initial intake details are collected. Reassure the family warmly in simple Telugu that you have noted their details and that official scheme/procedure verification is the next step (do NOT invent schemes or procedures)."
            )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT + "\n\n" + "\n".join(guidance_lines)}
        ]
        for turn in state["history"][-4:]:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": state["user_text"]})
        return {**state, "updated_case_state": updated, "prepared_messages": messages}

    async def process_turn(
        self,
        user_text: str,
        case_state: CaseStateData,
        history: list[ConversationTurn],
        cancel_event: asyncio.Event,
        verified_evidence: Optional[list[dict[str, Any]]] = None,
    ) -> tuple[CaseStateData, AsyncIterator[str]]:
        """
        Runs extract -> update_case_memory -> select_next_question,
        returning the updated CaseStateData and an async iterator of sanitized spoken Telugu chunks.
        """
        if not VoiceLLMService.is_meaningful_transcript(user_text):
            async def _unclear():
                yield UNCLEAR_RESPONSE_TE
            return case_state, _unclear()

        # Pure greeting with no active case: respond immediately with 0 Groq calls
        has_active_case = (
            case_state.incident_category != IncidentCategory.UNKNOWN
            or bool(case_state.known_facts)
            or bool(history)
        )
        if is_greeting_only(user_text) and not has_active_case:
            async def _greeting():
                yield GREETING_REPLY_TE
            return case_state, _greeting()

        if not self._client:
            raise ValueError("GROQ_API_KEY is not configured")

        evidence_list = verified_evidence or []
        graph_input: CaseGraphState = {
            "case_state": case_state,
            "history": [{"role": t.role, "content": t.content} for t in history],
            "user_text": user_text.strip(),
            "verified_evidence": evidence_list,
            "verified_claim_types": [],
            "verified_claims_by_type": {},
            "confirmed_eligible": False,
            "research_context": "",
            "has_verified_claims": bool(evidence_list),
            "action_plan": None,
            "extracted": None,
            "updated_case_state": None,
            "prepared_messages": [],
            "rate_limited": False,
        }
        result = await self._graph.ainvoke(graph_input)
        updated_case = result["updated_case_state"] or case_state
        if result.get("action_plan") is not None:
            self.last_action_plans[updated_case.case_id] = result["action_plan"]
        messages = result["prepared_messages"]
        was_rate_limited = bool(result.get("rate_limited"))
        verified_claims_by_type = result.get("verified_claims_by_type") or {}
        confirmed_eligible = bool(result.get("confirmed_eligible"))
        reply_max_tokens = (
            420 if updated_case.urgency == UrgencyLevel.EMERGENCY else 320
        )

        async def _stream_reply() -> AsyncIterator[str]:
            if was_rate_limited:
                yield RATE_LIMIT_FALLBACK_TE
                return
            try:
                stream = await self._client.chat.completions.create(  # type: ignore[union-attr]
                    model=self.model,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=0.35,
                    max_tokens=reply_max_tokens,
                    stream=True,
                )
            except RateLimitError as exc:
                logger.warning("Groq rate limit reached during reply (%s): %s", self.model, exc)
                yield RATE_LIMIT_FALLBACK_TE
                return

            buffer = ""
            emitted_any = False
            overridden = False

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
                        if _reply_violates_guards(
                            to_emit, updated_case, verified_claims_by_type, confirmed_eligible
                        ):
                            overridden = True
                            emitted_any = True
                            yield _build_override_reply(
                                user_text, updated_case, verified_claims_by_type
                            )
                            return
                        emitted_any = True
                        yield to_emit + " "
                    buffer = ""
                elif len(buffer) >= 85 and " " in buffer:
                    head, tail = buffer.rsplit(" ", 1)
                    to_emit = sanitize_voice_text(head)
                    if to_emit:
                        if _reply_violates_guards(
                            to_emit, updated_case, verified_claims_by_type, confirmed_eligible
                        ):
                            overridden = True
                            emitted_any = True
                            yield _build_override_reply(
                                user_text, updated_case, verified_claims_by_type
                            )
                            return
                        emitted_any = True
                        yield to_emit + " "
                    buffer = tail

            if not cancel_event.is_set() and not overridden:
                tail = sanitize_voice_text(buffer)
                if tail:
                    if _reply_violates_guards(
                        tail, updated_case, verified_claims_by_type, confirmed_eligible
                    ):
                        emitted_any = True
                        yield _build_override_reply(
                            user_text, updated_case, verified_claims_by_type
                        )
                        return
                    emitted_any = True
                    yield tail
                elif not emitted_any:
                    yield UNCLEAR_RESPONSE_TE

        return updated_case, _stream_reply()
