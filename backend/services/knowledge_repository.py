import uuid
from typing import Optional, Protocol

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.db.models import KnowledgeChunkORM, KnowledgeRecordORM
from backend.models.knowledge import (
    ClaimEvidence,
    JurisdictionScope,
    KnowledgeChunkData,
    KnowledgeRecordData,
    VerificationStatus,
    utc_now_iso,
)


class KnowledgeRepositoryProtocol(Protocol):
    async def upsert_record(self, record: KnowledgeRecordData) -> KnowledgeRecordData: ...
    async def get_record_by_url(self, url: str) -> Optional[KnowledgeRecordData]: ...
    async def get_record_by_id(self, record_id: str) -> Optional[KnowledgeRecordData]: ...
    async def get_chunks_for_record(self, record_id: str) -> list[KnowledgeChunkData]: ...
    async def list_records(self, limit: int = 50) -> list[KnowledgeRecordData]: ...
    async def replace_chunks(
        self, record_id: str, chunks: list[KnowledgeChunkData]
    ) -> int: ...
    async def search_chunks(
        self, query: str, limit: int = 5
    ) -> list[tuple[KnowledgeChunkData, KnowledgeRecordData]]: ...


def _orm_to_record(orm: KnowledgeRecordORM) -> KnowledgeRecordData:
    return KnowledgeRecordData(
        id=orm.id,
        scheme_or_procedure_name=orm.scheme_or_procedure_name,
        department=orm.department,
        description=orm.description,
        eligibility_conditions=list(orm.eligibility_conditions or []),
        benefit_amount=orm.benefit_amount,
        required_documents=list(orm.required_documents or []),
        application_procedure=orm.application_procedure,
        responsible_authority=orm.responsible_authority,
        official_source_url=orm.official_source_url,
        final_resolved_url=orm.final_resolved_url,
        go_or_document_reference=orm.go_or_document_reference,
        incident_categories=list(orm.incident_categories or []),
        beneficiary_categories=list(orm.beneficiary_categories or []),
        publication_date=orm.publication_date,
        effective_date=orm.effective_date,
        expiry_date=orm.expiry_date,
        supersession_date=orm.supersession_date,
        superseded_by=orm.superseded_by,
        last_verified_date=orm.last_verified_date,
        jurisdiction=JurisdictionScope(orm.jurisdiction or "UNKNOWN"),
        verification_status=VerificationStatus(orm.verification_status),
        claims=[ClaimEvidence.model_validate(c) for c in (orm.claims_json or [])],
        verified_rules_sets=list(orm.verified_rules_json or []),
        source_version=orm.source_version,
        update_history=list(orm.update_history or []),
    )


class PostgresKnowledgeRepository:
    """Async PostgreSQL repository for official government knowledge & chunks."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def upsert_record(self, record: KnowledgeRecordData) -> KnowledgeRecordData:
        async with self._session_factory() as db:
            res = await db.execute(
                select(KnowledgeRecordORM).where(
                    KnowledgeRecordORM.official_source_url == record.official_source_url
                )
            )
            existing = res.scalar_one_or_none()
            if existing is None:
                orm = KnowledgeRecordORM(
                    id=record.id or str(uuid.uuid4()),
                    scheme_or_procedure_name=record.scheme_or_procedure_name,
                    department=record.department,
                    description=record.description,
                    eligibility_conditions=record.eligibility_conditions,
                    benefit_amount=record.benefit_amount,
                    required_documents=record.required_documents,
                    application_procedure=record.application_procedure,
                    responsible_authority=record.responsible_authority,
                    official_source_url=record.official_source_url,
                    final_resolved_url=record.final_resolved_url,
                    go_or_document_reference=record.go_or_document_reference,
                    incident_categories=record.incident_categories,
                    beneficiary_categories=record.beneficiary_categories,
                    publication_date=record.publication_date,
                    effective_date=record.effective_date,
                    expiry_date=record.expiry_date,
                    supersession_date=record.supersession_date,
                    superseded_by=record.superseded_by,
                    last_verified_date=record.last_verified_date,
                    jurisdiction=record.jurisdiction.value,
                    verification_status=record.verification_status.value,
                    claims_json=[c.model_dump(mode="json") for c in record.claims],
                    verified_rules_json=record.verified_rules_sets,
                    source_version=record.source_version,
                    update_history=record.update_history,
                )
                db.add(orm)
                await db.commit()
                return _orm_to_record(orm)

            history = list(existing.update_history or [])
            history.append(
                {
                    "version": existing.source_version,
                    "updated_at": utc_now_iso(),
                    "previous_status": existing.verification_status,
                }
            )
            existing.scheme_or_procedure_name = record.scheme_or_procedure_name
            existing.department = record.department
            existing.description = record.description
            existing.eligibility_conditions = record.eligibility_conditions
            existing.benefit_amount = record.benefit_amount
            existing.required_documents = record.required_documents
            existing.application_procedure = record.application_procedure
            existing.responsible_authority = record.responsible_authority
            existing.final_resolved_url = record.final_resolved_url
            existing.go_or_document_reference = record.go_or_document_reference
            existing.incident_categories = record.incident_categories
            existing.beneficiary_categories = record.beneficiary_categories
            existing.publication_date = record.publication_date
            existing.effective_date = record.effective_date
            existing.expiry_date = record.expiry_date
            existing.supersession_date = record.supersession_date
            existing.superseded_by = record.superseded_by
            existing.last_verified_date = record.last_verified_date
            existing.jurisdiction = record.jurisdiction.value
            existing.verification_status = record.verification_status.value
            existing.claims_json = [c.model_dump(mode="json") for c in record.claims]
            existing.verified_rules_json = record.verified_rules_sets
            existing.source_version = existing.source_version + 1
            existing.update_history = history
            await db.commit()
            return _orm_to_record(existing)

    async def get_record_by_url(self, url: str) -> Optional[KnowledgeRecordData]:
        async with self._session_factory() as db:
            res = await db.execute(
                select(KnowledgeRecordORM).where(
                    KnowledgeRecordORM.official_source_url == url
                )
            )
            orm = res.scalar_one_or_none()
            return _orm_to_record(orm) if orm else None

    async def get_record_by_id(self, record_id: str) -> Optional[KnowledgeRecordData]:
        async with self._session_factory() as db:
            res = await db.execute(
                select(KnowledgeRecordORM).where(KnowledgeRecordORM.id == record_id)
            )
            orm = res.scalar_one_or_none()
            return _orm_to_record(orm) if orm else None

    async def get_chunks_for_record(self, record_id: str) -> list[KnowledgeChunkData]:
        async with self._session_factory() as db:
            res = await db.execute(
                select(KnowledgeChunkORM)
                .where(KnowledgeChunkORM.knowledge_record_id == record_id)
                .order_by(KnowledgeChunkORM.chunk_index.asc())
            )
            return [
                KnowledgeChunkData(
                    id=c.id,
                    knowledge_record_id=c.knowledge_record_id,
                    chunk_index=c.chunk_index,
                    content=c.content,
                    source_url=c.source_url,
                    content_hash=c.content_hash,
                )
                for c in res.scalars().all()
            ]

    async def list_records(self, limit: int = 50) -> list[KnowledgeRecordData]:
        async with self._session_factory() as db:
            res = await db.execute(
                select(KnowledgeRecordORM)
                .order_by(KnowledgeRecordORM.updated_at.desc())
                .limit(limit)
            )
            return [_orm_to_record(r) for r in res.scalars().all()]

    async def replace_chunks(
        self, record_id: str, chunks: list[KnowledgeChunkData]
    ) -> int:
        async with self._session_factory() as db:
            await db.execute(
                delete(KnowledgeChunkORM).where(
                    KnowledgeChunkORM.knowledge_record_id == record_id
                )
            )
            for ch in chunks:
                db.add(
                    KnowledgeChunkORM(
                        id=ch.id or str(uuid.uuid4()),
                        knowledge_record_id=record_id,
                        chunk_index=ch.chunk_index,
                        content=ch.content,
                        source_url=ch.source_url,
                        content_hash=ch.content_hash,
                    )
                )
            await db.commit()
            return len(chunks)

    async def search_chunks(
        self, query: str, limit: int = 5
    ) -> list[tuple[KnowledgeChunkData, KnowledgeRecordData]]:
        async with self._session_factory() as db:
            ts_vec = func.to_tsvector("english", KnowledgeChunkORM.content)
            ts_query = func.plainto_tsquery("english", query)
            stmt = (
                select(KnowledgeChunkORM, KnowledgeRecordORM)
                .join(
                    KnowledgeRecordORM,
                    KnowledgeChunkORM.knowledge_record_id == KnowledgeRecordORM.id,
                )
                .where(ts_vec.op("@@")(ts_query))
                .limit(limit)
            )
            res = await db.execute(stmt)
            rows = res.all()
            if not rows:
                # Fallback ILIKE search for Telugu/Tenglish terms
                stmt_ilike = (
                    select(KnowledgeChunkORM, KnowledgeRecordORM)
                    .join(
                        KnowledgeRecordORM,
                        KnowledgeChunkORM.knowledge_record_id == KnowledgeRecordORM.id,
                    )
                    .where(KnowledgeChunkORM.content.ilike(f"%{query}%"))
                    .limit(limit)
                )
                rows = (await db.execute(stmt_ilike)).all()

            return [
                (
                    KnowledgeChunkData(
                        id=c.id,
                        knowledge_record_id=c.knowledge_record_id,
                        chunk_index=c.chunk_index,
                        content=c.content,
                        source_url=c.source_url,
                        content_hash=c.content_hash,
                    ),
                    _orm_to_record(r),
                )
                for c, r in rows
            ]


class InMemoryKnowledgeRepository:
    """In-memory knowledge store for isolated local unit tests."""

    def __init__(self) -> None:
        self._records_by_id: dict[str, KnowledgeRecordData] = {}
        self._id_by_url: dict[str, str] = {}
        self._chunks: dict[str, list[KnowledgeChunkData]] = {}

    async def upsert_record(self, record: KnowledgeRecordData) -> KnowledgeRecordData:
        existing_id = self._id_by_url.get(record.official_source_url)
        if existing_id and existing_id in self._records_by_id:
            prev = self._records_by_id[existing_id]
            history = list(prev.update_history)
            history.append(
                {
                    "version": prev.source_version,
                    "updated_at": utc_now_iso(),
                    "previous_status": prev.verification_status.value,
                }
            )
            updated = record.model_copy(
                update={
                    "id": existing_id,
                    "source_version": prev.source_version + 1,
                    "update_history": history,
                }
            )
            self._records_by_id[existing_id] = updated
            return updated

        rec_id = record.id or str(uuid.uuid4())
        stored = record.model_copy(update={"id": rec_id})
        self._records_by_id[rec_id] = stored
        self._id_by_url[stored.official_source_url] = rec_id
        return stored

    async def get_record_by_url(self, url: str) -> Optional[KnowledgeRecordData]:
        rec_id = self._id_by_url.get(url)
        return self._records_by_id.get(rec_id) if rec_id else None

    async def get_record_by_id(self, record_id: str) -> Optional[KnowledgeRecordData]:
        return self._records_by_id.get(record_id)

    async def get_chunks_for_record(self, record_id: str) -> list[KnowledgeChunkData]:
        return list(self._chunks.get(record_id, []))

    async def list_records(self, limit: int = 50) -> list[KnowledgeRecordData]:
        return list(self._records_by_id.values())[:limit]

    async def replace_chunks(
        self, record_id: str, chunks: list[KnowledgeChunkData]
    ) -> int:
        self._chunks[record_id] = list(chunks)
        return len(chunks)

    async def search_chunks(
        self, query: str, limit: int = 5
    ) -> list[tuple[KnowledgeChunkData, KnowledgeRecordData]]:
        terms = [t.lower() for t in query.split() if t.strip()]
        matches: list[tuple[int, KnowledgeChunkData, KnowledgeRecordData]] = []
        for rec_id, chunk_list in self._chunks.items():
            rec = self._records_by_id.get(rec_id)
            if not rec:
                continue
            for ch in chunk_list:
                text_low = ch.content.lower()
                score = sum(1 for t in terms if t in text_low)
                if score > 0:
                    matches.append((score, ch, rec))
        matches.sort(key=lambda item: item[0], reverse=True)
        return [(ch, rec) for _, ch, rec in matches[:limit]]
