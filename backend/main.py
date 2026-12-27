import asyncio
import hmac
import json
import logging
import uuid
from typing import Any, Optional

from fastapi import Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.config import Settings, get_settings
from backend.db.session import get_session_factory
from backend.models.case import CaseStateData
from backend.models.eligibility import RuleCondition
from backend.models.voice import HealthStatus
from backend.orchestration.voice_session import VoiceSessionManager
from backend.services.auth import (
    AuthUser,
    authenticate_websocket,
    create_access_token,
    get_current_user,
    require_reviewer,
)
from backend.services.case_agent import CaseUnderstandingAgent
from backend.services.case_repository import CaseRepositoryProtocol, PostgresCaseRepository
from backend.services.knowledge_ingestion import (
    OfficialKnowledgeIngestor,
    TavilySearchProvider,
)
from backend.services.knowledge_repository import (
    KnowledgeRepositoryProtocol,
    PostgresKnowledgeRepository,
)
from backend.services.research_pipeline import GovernmentResearchPipeline
from backend.services.scheme_knowledge import HumanReviewService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

MAX_WS_AUDIO_BYTES = 65536
MAX_WS_TEXT_CHARS = 16384

settings = get_settings()

app = FastAPI(
    title="Matsya Aasara AI",
    description="Real-time Telugu voice-first assistance platform for fishermen's families in Andhra Pradesh.",
    version="0.3.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Dependency Providers (overridable in tests)
# ---------------------------------------------------------------------------


def get_case_repo() -> CaseRepositoryProtocol:
    return PostgresCaseRepository(get_session_factory())


def get_knowledge_repo() -> KnowledgeRepositoryProtocol:
    return PostgresKnowledgeRepository(get_session_factory())


def get_case_agent(
    app_settings: Settings = Depends(get_settings),
    knowledge_repo: KnowledgeRepositoryProtocol = Depends(get_knowledge_repo),
) -> CaseUnderstandingAgent:
    tavily = (
        TavilySearchProvider(
            api_key=app_settings.tavily_api_key,
            timeout=app_settings.tavily_timeout_sec,
        )
        if app_settings.tavily_api_key
        else None
    )
    ingestor = OfficialKnowledgeIngestor(
        repository=knowledge_repo,
        timeout=app_settings.ingestion_timeout_sec,
    )
    pipeline = GovernmentResearchPipeline(
        knowledge_repo=knowledge_repo,
        tavily_provider=tavily,
        ingestor=ingestor,
    )
    return CaseUnderstandingAgent(
        api_key=app_settings.groq_api_key,
        model=app_settings.groq_model,
        research_pipeline=pipeline,
        research_timeout_sec=app_settings.research_timeout_sec,
    )


async def _enforce_case_access(
    case_id: str,
    user: AuthUser,
    repo: CaseRepositoryProtocol,
) -> CaseStateData:
    case_state = await repo.get_case(case_id)
    if not case_state:
        raise HTTPException(status_code=404, detail="Case not found")
    if user.role != "reviewer":
        owner_id = await repo.get_case_owner(case_id)
        if owner_id is not None and owner_id != user.user_id:
            raise HTTPException(status_code=403, detail="Access denied for this case")
    return case_state


# ---------------------------------------------------------------------------
# Request/Response Schemas
# ---------------------------------------------------------------------------


class FamilySessionRequest(BaseModel):
    display_name: str = Field(default="Fisherman Family", max_length=120)
    phone: Optional[str] = Field(default=None, max_length=20)
    user_id: Optional[str] = Field(default=None, max_length=36)


class ReviewerLoginRequest(BaseModel):
    reviewer_id: str = Field(..., min_length=2, max_length=64)
    passcode: str = Field(..., min_length=1, max_length=128)


class TextTurnRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class ClaimReviewRequest(BaseModel):
    notes: str = Field(default="", max_length=1000)
    mark_outdated: bool = False


class RuleApproveRequest(BaseModel):
    supporting_claim_id: str = Field(..., min_length=1, max_length=128)
    incident_categories: list[str] = Field(default_factory=list)
    beneficiary_categories: list[str] = Field(default_factory=list)
    rules: list[RuleCondition] = Field(..., min_length=1)
    notes: str = Field(default="", max_length=1000)


class RuleRejectRequest(BaseModel):
    notes: str = Field(default="", max_length=1000)


# ---------------------------------------------------------------------------
# Health & Auth Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/health", response_model=HealthStatus)
async def health_check() -> HealthStatus:
    return HealthStatus(
        status="ok",
        sarvam_configured=settings.has_sarvam_key(),
        groq_configured=settings.has_groq_key(),
        stt_model=settings.sarvam_stt_model,
        tts_model=settings.sarvam_tts_model,
        llm_model=settings.groq_model,
    )


@app.post("/api/auth/session")
async def create_family_session(
    body: FamilySessionRequest,
    app_settings: Settings = Depends(get_settings),
    repo: CaseRepositoryProtocol = Depends(get_case_repo),
) -> dict[str, Any]:
    uid = (body.user_id or "").strip() or str(uuid.uuid4())
    if hasattr(repo, "ensure_user"):
        try:
            await repo.ensure_user(
                user_id=uid,
                display_name=body.display_name.strip(),
                role="family",
                phone=body.phone,
            )
        except Exception as exc:
            logger.error("Failed to persist family user: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="Persistent database unavailable for session creation.",
            )
    token = create_access_token(
        user_id=uid,
        role="family",
        secret=app_settings.auth_secret,
        display_name=body.display_name.strip(),
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "user_id": uid,
        "role": "family",
        "display_name": body.display_name.strip(),
    }


@app.post("/api/auth/reviewer")
async def login_reviewer(
    body: ReviewerLoginRequest,
    app_settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    configured = app_settings.reviewer_passcode.strip()
    if not configured or not hmac.compare_digest(body.passcode.strip(), configured):
        raise HTTPException(status_code=403, detail="Invalid reviewer credentials")
    rid = body.reviewer_id.strip()
    token = create_access_token(
        user_id=rid,
        role="reviewer",
        secret=app_settings.auth_secret,
        display_name=rid,
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "user_id": rid,
        "role": "reviewer",
        "display_name": rid,
    }


# ---------------------------------------------------------------------------
# Authenticated Case & Text Conversation Endpoints
# ---------------------------------------------------------------------------


@app.post("/api/cases", response_model=CaseStateData)
async def create_case(
    user: AuthUser = Depends(get_current_user),
    repo: CaseRepositoryProtocol = Depends(get_case_repo),
) -> CaseStateData:
    try:
        return await repo.create_case(user_id=user.user_id)
    except Exception as exc:
        logger.error("Failed to create persistent case: %s", exc)
        raise HTTPException(status_code=503, detail="Could not create persistent case.")


@app.get("/api/cases", response_model=list[CaseStateData])
async def list_cases(
    limit: int = 20,
    user: AuthUser = Depends(get_current_user),
    repo: CaseRepositoryProtocol = Depends(get_case_repo),
) -> list[CaseStateData]:
    safe_limit = max(1, min(limit, 100))
    owner_filter = None if user.role == "reviewer" else user.user_id
    return await repo.list_cases(limit=safe_limit, user_id=owner_filter)


@app.get("/api/cases/{case_id}")
async def get_case(
    case_id: str,
    user: AuthUser = Depends(get_current_user),
    repo: CaseRepositoryProtocol = Depends(get_case_repo),
) -> dict[str, Any]:
    case_state = await _enforce_case_access(case_id, user, repo)
    history = await repo.get_case_history(case_id)
    action_plan = (
        await repo.get_latest_action_plan(case_id)
        if hasattr(repo, "get_latest_action_plan")
        else None
    )
    return {
        "case": case_state.model_dump(mode="json"),
        "history": [t.model_dump(mode="json") for t in history],
        "action_plan": action_plan,
    }


@app.get("/api/cases/{case_id}/action-plan")
async def get_case_action_plan(
    case_id: str,
    user: AuthUser = Depends(get_current_user),
    repo: CaseRepositoryProtocol = Depends(get_case_repo),
) -> dict[str, Any]:
    await _enforce_case_access(case_id, user, repo)
    plan = await repo.get_latest_action_plan(case_id)
    if not plan:
        raise HTTPException(status_code=404, detail="No action plan persisted yet")
    return plan


@app.post("/api/cases/{case_id}/turns")
async def post_text_turn(
    case_id: str,
    body: TextTurnRequest,
    user: AuthUser = Depends(get_current_user),
    repo: CaseRepositoryProtocol = Depends(get_case_repo),
    agent: CaseUnderstandingAgent = Depends(get_case_agent),
) -> dict[str, Any]:
    case_state = await _enforce_case_access(case_id, user, repo)
    history = await repo.get_case_history(case_id)
    user_text = body.text.strip()

    updated_case, reply_stream = await agent.process_turn(
        user_text=user_text,
        case_state=case_state,
        history=history,
        cancel_event=asyncio.Event(),
    )
    chunks = [chunk async for chunk in reply_stream]
    full_reply = "".join(chunks).strip()

    session_id = f"text-{case_id}"
    try:
        await repo.start_conversation(case_id, session_id)
        await repo.append_turn(
            case_id=case_id,
            session_id=session_id,
            user_text=user_text,
            assistant_text=full_reply,
            updated_state=updated_case,
        )
    except Exception as exc:
        logger.error("Failed to persist text turn for case %s: %s", case_id, exc)
        raise HTTPException(
            status_code=503,
            detail="Could not save conversation turn to persistent storage.",
        )

    plan = agent.last_action_plans.pop(updated_case.case_id, None)
    persisted_plan = None
    if plan is not None and hasattr(repo, "save_action_plan"):
        persisted_plan = await repo.save_action_plan(
            case_id=case_id,
            plan=plan,
            provenance=updated_case.research_references,
        )

    return {
        "reply": full_reply,
        "case": updated_case.model_dump(mode="json"),
        "action_plan": persisted_plan,
    }


# ---------------------------------------------------------------------------
# Human Government-Knowledge Reviewer Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/reviewer/records")
async def reviewer_list_records(
    pending_only: bool = False,
    limit: int = 50,
    _reviewer: AuthUser = Depends(require_reviewer),
    knowledge_repo: KnowledgeRepositoryProtocol = Depends(get_knowledge_repo),
) -> list[dict[str, Any]]:
    records = await knowledge_repo.list_records(limit=max(1, min(limit, 100)))
    if pending_only:
        records = [
            r
            for r in records
            if any(c.verification_status.value == "NEEDS_VERIFICATION" for c in r.claims)
            or not r.claims
        ]
    return [r.model_dump(mode="json") for r in records]


@app.get("/api/reviewer/records/{record_id}")
async def reviewer_get_record(
    record_id: str,
    _reviewer: AuthUser = Depends(require_reviewer),
    knowledge_repo: KnowledgeRepositoryProtocol = Depends(get_knowledge_repo),
) -> dict[str, Any]:
    rec = await knowledge_repo.get_record_by_id(record_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Knowledge record not found")
    chunks = await knowledge_repo.get_chunks_for_record(record_id)
    return {
        "record": rec.model_dump(mode="json"),
        "chunks": [c.model_dump(mode="json") for c in chunks],
    }


@app.post("/api/reviewer/records/{record_id}/claims/{claim_id}/approve")
async def reviewer_approve_claim(
    record_id: str,
    claim_id: str,
    body: ClaimReviewRequest,
    reviewer: AuthUser = Depends(require_reviewer),
    knowledge_repo: KnowledgeRepositoryProtocol = Depends(get_knowledge_repo),
) -> dict[str, Any]:
    rec = await knowledge_repo.get_record_by_id(record_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Knowledge record not found")
    service = HumanReviewService()
    try:
        updated = service.approve_claim(
            record=rec,
            claim_id=claim_id,
            reviewer_id=reviewer.user_id,
            notes=body.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    saved = await knowledge_repo.upsert_record(updated)
    return {"record": saved.model_dump(mode="json")}


@app.post("/api/reviewer/records/{record_id}/claims/{claim_id}/reject")
async def reviewer_reject_claim(
    record_id: str,
    claim_id: str,
    body: ClaimReviewRequest,
    reviewer: AuthUser = Depends(require_reviewer),
    knowledge_repo: KnowledgeRepositoryProtocol = Depends(get_knowledge_repo),
) -> dict[str, Any]:
    rec = await knowledge_repo.get_record_by_id(record_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Knowledge record not found")
    service = HumanReviewService()
    try:
        updated = service.reject_claim(
            record=rec,
            claim_id=claim_id,
            reviewer_id=reviewer.user_id,
            notes=body.notes,
            mark_outdated=body.mark_outdated,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    saved = await knowledge_repo.upsert_record(updated)
    return {"record": saved.model_dump(mode="json")}


@app.post("/api/reviewer/records/{record_id}/rules/approve")
async def reviewer_approve_rules(
    record_id: str,
    body: RuleApproveRequest,
    reviewer: AuthUser = Depends(require_reviewer),
    knowledge_repo: KnowledgeRepositoryProtocol = Depends(get_knowledge_repo),
) -> dict[str, Any]:
    rec = await knowledge_repo.get_record_by_id(record_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Knowledge record not found")
    service = HumanReviewService()
    try:
        updated, rule_set = service.approve_rule_set(
            record=rec,
            rules=body.rules,
            incident_categories=body.incident_categories,
            beneficiary_categories=body.beneficiary_categories,
            supporting_claim_id=body.supporting_claim_id,
            reviewer_id=reviewer.user_id,
            notes=body.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    saved = await knowledge_repo.upsert_record(updated)
    return {
        "record": saved.model_dump(mode="json"),
        "rule_set": rule_set.model_dump(mode="json"),
    }


@app.post("/api/reviewer/records/{record_id}/rules/{rule_set_id}/reject")
async def reviewer_reject_rules(
    record_id: str,
    rule_set_id: str,
    body: RuleRejectRequest,
    reviewer: AuthUser = Depends(require_reviewer),
    knowledge_repo: KnowledgeRepositoryProtocol = Depends(get_knowledge_repo),
) -> dict[str, Any]:
    rec = await knowledge_repo.get_record_by_id(record_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Knowledge record not found")
    service = HumanReviewService()
    try:
        updated = service.reject_rule_set(
            record=rec,
            rule_set_id=rule_set_id,
            reviewer_id=reviewer.user_id,
            notes=body.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    saved = await knowledge_repo.upsert_record(updated)
    return {"record": saved.model_dump(mode="json")}


# ---------------------------------------------------------------------------
# Authenticated Real-Time Telugu Voice WebSocket
# ---------------------------------------------------------------------------


@app.websocket("/ws/voice")
async def voice_websocket(websocket: WebSocket) -> None:
    app_settings = get_settings()
    user = authenticate_websocket(websocket, app_settings)
    if user is None:
        await websocket.close(code=4401, reason="Authentication required")
        return

    await websocket.accept()
    session = VoiceSessionManager(
        websocket=websocket,
        settings=app_settings,
        case_repo=get_case_repo(),
        user_id=user.user_id,
    )
    logger.info(
        "Client connected to /ws/voice (session=%s user=%s)",
        session.session_id,
        user.user_id,
    )

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            raw_bytes = message.get("bytes")
            if raw_bytes is not None:
                if len(raw_bytes) > MAX_WS_AUDIO_BYTES:
                    await session._send_json(
                        {
                            "type": "error",
                            "code": "frame_too_large",
                            "message": "Audio frame exceeds maximum allowed size.",
                            "recoverable": True,
                        }
                    )
                    continue
                await session.handle_audio_frame(raw_bytes)
                continue

            raw_text = message.get("text")
            if raw_text is not None:
                if len(raw_text) > MAX_WS_TEXT_CHARS:
                    continue
                try:
                    payload = json.loads(raw_text)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    await session.handle_control(payload)
    except WebSocketDisconnect:
        logger.info("Client disconnected from /ws/voice (session=%s)", session.session_id)
    except Exception:
        logger.exception("Unhandled error in /ws/voice (session=%s)", session.session_id)
    finally:
        await session.end_call()
