import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional, Protocol

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.db.models import (
    ActionPlanORM,
    CaseFactORM,
    CaseORM,
    ConversationMessageORM,
    ConversationORM,
    UserORM,
)
from backend.models.case import CaseStateData
from backend.models.eligibility import AssistanceActionPlan
from backend.models.voice import ConversationTurn

logger = logging.getLogger(__name__)


class CaseRepositoryProtocol(Protocol):
    async def create_case(
        self, case_id: Optional[str] = None, user_id: Optional[str] = None
    ) -> CaseStateData: ...
    async def get_case(self, case_id: str) -> Optional[CaseStateData]: ...
    async def get_case_owner(self, case_id: str) -> Optional[str]: ...
    async def list_cases(
        self, limit: int = 20, user_id: Optional[str] = None
    ) -> list[CaseStateData]: ...
    async def save_case_state(self, state: CaseStateData) -> None: ...
    async def start_conversation(self, case_id: str, session_id: str) -> str: ...
    async def append_turn(
        self,
        case_id: str,
        session_id: str,
        user_text: str,
        assistant_text: str,
        updated_state: CaseStateData,
    ) -> None: ...
    async def get_case_history(self, case_id: str) -> list[ConversationTurn]: ...
    async def end_conversation(self, session_id: str) -> None: ...
    async def save_action_plan(
        self,
        case_id: str,
        plan: AssistanceActionPlan,
        provenance: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]: ...
    async def get_latest_action_plan(
        self, case_id: str
    ) -> Optional[dict[str, Any]]: ...


class PostgresCaseRepository:
    """Async PostgreSQL repository for persistent cases, facts, conversations, and action plans."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def ensure_user(
        self,
        user_id: str,
        display_name: str = "",
        role: str = "family",
        phone: Optional[str] = None,
    ) -> str:
        async with self._session_factory() as db:
            res = await db.execute(select(UserORM).where(UserORM.id == user_id))
            existing = res.scalar_one_or_none()
            if existing is None:
                db.add(
                    UserORM(
                        id=user_id,
                        display_name=display_name or None,
                        role=role,
                        phone=phone,
                    )
                )
                await db.commit()
            return user_id

    async def create_case(
        self, case_id: Optional[str] = None, user_id: Optional[str] = None
    ) -> CaseStateData:
        cid = case_id or str(uuid.uuid4())
        state = CaseStateData(case_id=cid)
        async with self._session_factory() as db:
            orm = CaseORM(
                id=cid,
                user_id=user_id,
                incident_category=state.incident_category.value,
                urgency=state.urgency.value,
                status=state.case_status.value,
                happened_at_sea=state.happened_at_sea,
                incident_date=state.incident_date,
                incident_location=state.incident_location,
                death_confirmation_status=state.death_confirmation_status.value,
                case_state_json=state.model_dump(mode="json"),
            )
            db.add(orm)
            await db.commit()
        return state

    async def get_case(self, case_id: str) -> Optional[CaseStateData]:
        async with self._session_factory() as db:
            res = await db.execute(select(CaseORM).where(CaseORM.id == case_id))
            orm = res.scalar_one_or_none()
            if not orm:
                return None
            return CaseStateData.model_validate(orm.case_state_json)

    async def get_case_owner(self, case_id: str) -> Optional[str]:
        async with self._session_factory() as db:
            res = await db.execute(select(CaseORM.user_id).where(CaseORM.id == case_id))
            return res.scalar_one_or_none()

    async def list_cases(
        self, limit: int = 20, user_id: Optional[str] = None
    ) -> list[CaseStateData]:
        async with self._session_factory() as db:
            stmt = select(CaseORM).order_by(CaseORM.updated_at.desc()).limit(limit)
            if user_id is not None:
                stmt = (
                    select(CaseORM)
                    .where(CaseORM.user_id == user_id)
                    .order_by(CaseORM.updated_at.desc())
                    .limit(limit)
                )
            res = await db.execute(stmt)
            return [
                CaseStateData.model_validate(row.case_state_json)
                for row in res.scalars().all()
            ]

    async def save_case_state(self, state: CaseStateData) -> None:
        async with self._session_factory() as db:
            await self._upsert_case_and_facts(db, state)
            await db.commit()

    async def _upsert_case_and_facts(
        self, db: AsyncSession, state: CaseStateData
    ) -> None:
        res = await db.execute(select(CaseORM).where(CaseORM.id == state.case_id))
        orm = res.scalar_one_or_none()
        payload = state.model_dump(mode="json")
        if orm is None:
            orm = CaseORM(
                id=state.case_id,
                incident_category=state.incident_category.value,
                urgency=state.urgency.value,
                status=state.case_status.value,
                happened_at_sea=state.happened_at_sea,
                incident_date=state.incident_date,
                incident_location=state.incident_location,
                death_confirmation_status=state.death_confirmation_status.value,
                case_state_json=payload,
            )
            db.add(orm)
        else:
            orm.incident_category = state.incident_category.value
            orm.urgency = state.urgency.value
            orm.status = state.case_status.value
            orm.happened_at_sea = state.happened_at_sea
            orm.incident_date = state.incident_date
            orm.incident_location = state.incident_location
            orm.death_confirmation_status = state.death_confirmation_status.value
            orm.case_state_json = payload

        # Sync normalized case_facts rows without duplicating existing fields
        existing_res = await db.execute(
            select(CaseFactORM).where(CaseFactORM.case_id == state.case_id)
        )
        existing_by_field = {
            f.field_name: f for f in existing_res.scalars().all()
        }
        conflicting_fields = {
            c.field_name for c in state.conflicting_information if not c.resolved
        }
        for field_name, fact in state.known_facts.items():
            row = existing_by_field.get(field_name)
            val_dict = {"value": fact.value, "notes": fact.notes}
            if row is None:
                db.add(
                    CaseFactORM(
                        case_id=state.case_id,
                        field_name=field_name,
                        value_json=val_dict,
                        verification_source=fact.source.value,
                        is_conflicting=field_name in conflicting_fields,
                    )
                )
            else:
                row.value_json = val_dict
                row.verification_source = fact.source.value
                row.is_conflicting = field_name in conflicting_fields

    async def start_conversation(self, case_id: str, session_id: str) -> str:
        async with self._session_factory() as db:
            res = await db.execute(
                select(ConversationORM).where(
                    ConversationORM.session_id == session_id
                )
            )
            conv = res.scalar_one_or_none()
            if conv is None:
                conv = ConversationORM(case_id=case_id, session_id=session_id)
                db.add(conv)
                await db.commit()
            return conv.id

    async def append_turn(
        self,
        case_id: str,
        session_id: str,
        user_text: str,
        assistant_text: str,
        updated_state: CaseStateData,
    ) -> None:
        async with self._session_factory() as db:
            await self._upsert_case_and_facts(db, updated_state)

            res = await db.execute(
                select(ConversationORM).where(
                    ConversationORM.session_id == session_id
                )
            )
            conv = res.scalar_one_or_none()
            if conv is None:
                conv = ConversationORM(case_id=case_id, session_id=session_id)
                db.add(conv)
                await db.flush()

            msg_res = await db.execute(
                select(ConversationMessageORM)
                .where(ConversationMessageORM.conversation_id == conv.id)
                .order_by(ConversationMessageORM.turn_index.desc())
                .limit(1)
            )
            last_msg = msg_res.scalar_one_or_none()
            next_idx = (last_msg.turn_index + 1) if last_msg else 0

            db.add(
                ConversationMessageORM(
                    conversation_id=conv.id,
                    turn_index=next_idx,
                    role="user",
                    content=user_text,
                )
            )
            db.add(
                ConversationMessageORM(
                    conversation_id=conv.id,
                    turn_index=next_idx + 1,
                    role="assistant",
                    content=assistant_text,
                )
            )
            await db.commit()

    async def get_case_history(self, case_id: str) -> list[ConversationTurn]:
        async with self._session_factory() as db:
            res = await db.execute(
                select(ConversationMessageORM)
                .join(
                    ConversationORM,
                    ConversationMessageORM.conversation_id == ConversationORM.id,
                )
                .where(ConversationORM.case_id == case_id)
                .order_by(
                    ConversationORM.started_at.asc(),
                    ConversationMessageORM.turn_index.asc(),
                )
            )
            return [
                ConversationTurn(
                    role=row.role,  # type: ignore[arg-type]
                    content=row.content,
                )
                for row in res.scalars().all()
                if row.role in ("user", "assistant")
            ]

    async def end_conversation(self, session_id: str) -> None:
        async with self._session_factory() as db:
            res = await db.execute(
                select(ConversationORM).where(
                    ConversationORM.session_id == session_id
                )
            )
            conv = res.scalar_one_or_none()
            if conv and conv.ended_at is None:
                conv.ended_at = datetime.now(timezone.utc)
                await db.commit()

    async def save_action_plan(
        self,
        case_id: str,
        plan: AssistanceActionPlan,
        provenance: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        plan_id = str(uuid.uuid4())
        scheme_refs = [
            {
                "scheme_or_procedure_name": s.scheme_or_procedure_name,
                "official_source_url": s.official_source_url,
                "go_or_document_reference": s.go_or_document_reference,
                "evidence_status": s.evidence_status.value,
            }
            for s in plan.applicable_schemes
        ]
        async with self._session_factory() as db:
            orm = ActionPlanORM(
                id=plan_id,
                case_id=case_id,
                scheme_references_json=scheme_refs,
                verified_benefits_json=list(plan.verified_benefit_amounts),
                eligibility_assessments_json=[
                    s.model_dump(mode="json") for s in plan.applicable_schemes
                ],
                document_checklists_json=[
                    c.model_dump(mode="json") for c in plan.verified_document_checklist
                ],
                recommended_actions_json=list(plan.application_preparation_steps),
                human_verification_requirements_json=list(
                    plan.human_verification_requirements
                ),
                evidence_provenance_json=list(provenance or []),
                next_recommended_action=plan.next_recommended_action,
                responsible_authority=plan.responsible_authority,
            )
            db.add(orm)
            await db.commit()
            return {
                "id": orm.id,
                "case_id": orm.case_id,
                "action_plan": plan.model_dump(mode="json"),
                "evidence_provenance": list(provenance or []),
                "created_at": orm.created_at.isoformat() if orm.created_at else None,
                "updated_at": orm.updated_at.isoformat() if orm.updated_at else None,
            }

    async def get_latest_action_plan(self, case_id: str) -> Optional[dict[str, Any]]:
        async with self._session_factory() as db:
            res = await db.execute(
                select(ActionPlanORM)
                .where(ActionPlanORM.case_id == case_id)
                .order_by(ActionPlanORM.created_at.desc())
                .limit(1)
            )
            orm = res.scalar_one_or_none()
            if orm is None:
                return None
            plan = AssistanceActionPlan(
                case_id=orm.case_id,
                applicable_schemes=list(orm.eligibility_assessments_json or []),
                verified_document_checklist=list(orm.document_checklists_json or []),
                application_preparation_steps=list(orm.recommended_actions_json or []),
                responsible_authority=orm.responsible_authority,
                verified_benefit_amounts=list(orm.verified_benefits_json or []),
                next_recommended_action=orm.next_recommended_action,
                human_verification_requirements=list(
                    orm.human_verification_requirements_json or []
                ),
            )
            return {
                "id": orm.id,
                "case_id": orm.case_id,
                "action_plan": plan.model_dump(mode="json"),
                "evidence_provenance": list(orm.evidence_provenance_json or []),
                "created_at": orm.created_at.isoformat() if orm.created_at else None,
                "updated_at": orm.updated_at.isoformat() if orm.updated_at else None,
            }


class InMemoryCaseRepository:
    """In-memory repository used ONLY for isolated unit tests or explicit local dev."""

    def __init__(self) -> None:
        self._cases: dict[str, CaseStateData] = {}
        self._owners: dict[str, Optional[str]] = {}
        self._history: dict[str, list[ConversationTurn]] = {}
        self._action_plans: dict[str, list[dict[str, Any]]] = {}

    async def ensure_user(
        self,
        user_id: str,
        display_name: str = "",
        role: str = "family",
        phone: Optional[str] = None,
    ) -> str:
        return user_id

    async def create_case(
        self, case_id: Optional[str] = None, user_id: Optional[str] = None
    ) -> CaseStateData:
        cid = case_id or str(uuid.uuid4())
        state = CaseStateData(case_id=cid)
        self._cases[cid] = state
        self._owners[cid] = user_id
        self._history.setdefault(cid, [])
        return state.model_copy(deep=True)

    async def get_case(self, case_id: str) -> Optional[CaseStateData]:
        st = self._cases.get(case_id)
        return st.model_copy(deep=True) if st else None

    async def get_case_owner(self, case_id: str) -> Optional[str]:
        return self._owners.get(case_id)

    async def list_cases(
        self, limit: int = 20, user_id: Optional[str] = None
    ) -> list[CaseStateData]:
        items = [
            st.model_copy(deep=True)
            for cid, st in self._cases.items()
            if user_id is None or self._owners.get(cid) == user_id
        ]
        return items[:limit]

    async def save_case_state(self, state: CaseStateData) -> None:
        self._cases[state.case_id] = state.model_copy(deep=True)

    async def start_conversation(self, case_id: str, session_id: str) -> str:
        self._history.setdefault(case_id, [])
        return session_id

    async def append_turn(
        self,
        case_id: str,
        session_id: str,
        user_text: str,
        assistant_text: str,
        updated_state: CaseStateData,
    ) -> None:
        self._cases[case_id] = updated_state.model_copy(deep=True)
        turns = self._history.setdefault(case_id, [])
        turns.append(ConversationTurn(role="user", content=user_text))
        turns.append(ConversationTurn(role="assistant", content=assistant_text))

    async def get_case_history(self, case_id: str) -> list[ConversationTurn]:
        return list(self._history.get(case_id, []))

    async def end_conversation(self, session_id: str) -> None:
        return None

    async def save_action_plan(
        self,
        case_id: str,
        plan: AssistanceActionPlan,
        provenance: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        record = {
            "id": str(uuid.uuid4()),
            "case_id": case_id,
            "action_plan": plan.model_dump(mode="json"),
            "evidence_provenance": list(provenance or []),
            "created_at": now,
            "updated_at": now,
        }
        self._action_plans.setdefault(case_id, []).append(record)
        return record

    async def get_latest_action_plan(self, case_id: str) -> Optional[dict[str, Any]]:
        plans = self._action_plans.get(case_id) or []
        return plans[-1] if plans else None
