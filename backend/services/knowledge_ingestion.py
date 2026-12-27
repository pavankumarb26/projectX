import hashlib
import io
import logging
import re
import uuid
from typing import Optional
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from backend.models.knowledge import (
    IngestionResult,
    KnowledgeChunkData,
    KnowledgeRecordData,
    SearchDiscoveryResult,
    VerificationStatus,
)
from backend.services.knowledge_repository import KnowledgeRepositoryProtocol

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"

PRIORITY_AP_DOMAINS = (
    "fisheries.ap.gov.in",
    "ap.gov.in",
    "nfdb.gov.in",
    "myscheme.gov.in",
    "indiacode.nic.in",
    "data.gov.in",
)


def score_official_source(url: str) -> tuple[float, bool]:
    """
    Score a URL's institutional authority.
    Prioritizes AP Fisheries, NFDB, myScheme, India Code, data.gov.in, and .gov.in/.nic.in.
    """
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return 0.0, False

    for idx, domain in enumerate(PRIORITY_AP_DOMAINS):
        if host == domain or host.endswith("." + domain):
            return round(1.0 - idx * 0.05, 2), True

    if host.endswith(".gov.in") or host.endswith(".nic.in"):
        return 0.65, True

    return 0.1, False


def extract_html_text(html_bytes: bytes) -> tuple[str, str]:
    """Extract clean readable text and title from an official HTML page."""
    soup = BeautifulSoup(html_bytes, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        tag.decompose()
    raw = soup.get_text(separator="\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines()]
    clean = "\n".join(line for line in lines if line)
    return title, clean


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract text page-by-page from an official PDF Government Order or guideline."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[str] = []
    for page in reader.pages:
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append(txt)
    return "\n\n".join(pages)


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    """Split extracted document text into overlapping chunks without losing context."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            space_idx = cleaned.rfind(" ", start + chunk_size // 2, end)
            if space_idx > start:
                end = space_idx
        part = cleaned[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks


class TavilySearchProvider:
    """
    Configurable Tavily web discovery client prioritizing official Indian/AP government domains.
    Results are strictly discovery evidence (NEEDS_VERIFICATION), never VERIFIED facts.
    """

    def __init__(
        self,
        api_key: str,
        http_client: Optional[httpx.AsyncClient] = None,
        timeout: float = 15.0,
    ) -> None:
        self.api_key = api_key
        self._http_client = http_client
        self._timeout = timeout

    async def search_official(
        self,
        query: str,
        max_results: int = 5,
        include_domains: Optional[list[str]] = None,
    ) -> list[SearchDiscoveryResult]:
        if not self.api_key:
            logger.warning("TAVILY_API_KEY is not configured; returning empty discovery results.")
            return []

        domains = include_domains or list(PRIORITY_AP_DOMAINS) + ["gov.in", "nic.in"]
        payload = {
            "api_key": self.api_key,
            "query": query,
            "search_depth": "advanced",
            "max_results": max_results,
            "include_domains": domains,
        }

        try:
            if self._http_client is not None:
                resp = await self._http_client.post(TAVILY_SEARCH_URL, json=payload, timeout=self._timeout)
            else:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    resp = await client.post(TAVILY_SEARCH_URL, json=payload)

            if resp.status_code == 429:
                logger.warning("Tavily rate limit (429) reached; skipping retries.")
                return []
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.warning("Tavily search error: %s", exc)
            return []

        results: list[SearchDiscoveryResult] = []
        for item in data.get("results", []):
            url = (item.get("url") or "").strip()
            if not url:
                continue
            score, is_official = score_official_source(url)
            results.append(
                SearchDiscoveryResult(
                    title=(item.get("title") or "").strip(),
                    url=url,
                    snippet=(item.get("content") or "").strip(),
                    authority_score=score,
                    is_official_domain=is_official,
                    verification_status=VerificationStatus.NEEDS_VERIFICATION,
                )
            )
        results.sort(key=lambda r: r.authority_score, reverse=True)
        return results


class OfficialKnowledgeIngestor:
    """
    Retrieves actual official HTML pages and PDF Government Orders via HTTPX,
    extracts text, deduplicates by SHA-256 content hash, and stores structured
    knowledge records + searchable chunks.
    """

    def __init__(
        self,
        repository: KnowledgeRepositoryProtocol,
        http_client: Optional[httpx.AsyncClient] = None,
        timeout: float = 20.0,
    ) -> None:
        self.repo = repository
        self._http_client = http_client
        self._timeout = timeout

    async def ingest_url(
        self,
        url: str,
        scheme_or_procedure_name: Optional[str] = None,
        department: str = "",
        go_or_document_reference: Optional[str] = None,
        require_https: bool = True,
    ) -> IngestionResult:
        parsed_in = urlparse(url)
        _, is_official_in = score_official_source(url)
        if require_https and parsed_in.scheme.lower() != "https":
            return IngestionResult(
                url=url,
                verification_status=VerificationStatus.UNAVAILABLE,
                error="Rejected non-HTTPS official source URL.",
            )
        if not is_official_in:
            return IngestionResult(
                url=url,
                verification_status=VerificationStatus.UNAVAILABLE,
                error="Rejected unofficial source domain.",
            )

        try:
            if self._http_client is not None:
                resp = await self._http_client.get(url, follow_redirects=True, timeout=20.0)
            else:
                async with httpx.AsyncClient(follow_redirects=True, timeout=20.0) as client:
                    resp = await client.get(url)

            if resp.status_code == 429:
                return IngestionResult(
                    url=url,
                    verification_status=VerificationStatus.UNAVAILABLE,
                    error="HTTP 429 rate limited by source server",
                )
            resp.raise_for_status()
        except Exception as exc:
            return IngestionResult(
                url=url,
                verification_status=VerificationStatus.UNAVAILABLE,
                error=str(exc),
            )

        final_url = str(resp.url) if getattr(resp, "url", None) else url
        parsed_final = urlparse(final_url)
        _, is_official_final = score_official_source(final_url)
        if require_https and parsed_final.scheme.lower() != "https":
            return IngestionResult(
                url=url,
                final_url=final_url,
                verification_status=VerificationStatus.UNAVAILABLE,
                error=f"Rejected redirect to non-HTTPS URL: {final_url}",
            )
        if not is_official_final:
            return IngestionResult(
                url=url,
                final_url=final_url,
                verification_status=VerificationStatus.UNAVAILABLE,
                error=f"Rejected redirect to unofficial domain: {final_url}",
            )

        content_type_header = (resp.headers.get("content-type") or "").lower()
        is_pdf = "application/pdf" in content_type_header or url.lower().endswith(".pdf")

        if is_pdf:
            content_type = "pdf"
            title = scheme_or_procedure_name or url.rsplit("/", 1)[-1]
            extracted_text = extract_pdf_text(resp.content)
        else:
            content_type = "html"
            html_title, extracted_text = extract_html_text(resp.content)
            title = scheme_or_procedure_name or html_title or url

        if not extracted_text.strip():
            return IngestionResult(
                url=url,
                content_type=content_type,  # type: ignore[arg-type]
                title=title,
                verification_status=VerificationStatus.UNAVAILABLE,
                error="No extractable text found in document",
            )

        doc_hash = hashlib.sha256(extracted_text.encode("utf-8")).hexdigest()
        existing = await self.repo.get_record_by_url(url)
        if existing and existing.update_history:
            last_hash = existing.update_history[-1].get("content_hash")
            if last_hash == doc_hash:
                return IngestionResult(
                    url=url,
                    content_type=content_type,  # type: ignore[arg-type]
                    title=existing.scheme_or_procedure_name,
                    extracted_chars=len(extracted_text),
                    chunks_stored=0,
                    content_hash=doc_hash,
                    deduplicated=True,
                    verification_status=existing.verification_status,
                )

        record = KnowledgeRecordData(
            id=existing.id if existing else str(uuid.uuid4()),
            scheme_or_procedure_name=title[:255],
            department=department,
            description=extracted_text[:600],
            official_source_url=url,
            final_resolved_url=final_url,
            go_or_document_reference=go_or_document_reference,
            verification_status=VerificationStatus.NEEDS_VERIFICATION,
            update_history=[
                {
                    "version": (existing.source_version + 1) if existing else 1,
                    "content_hash": doc_hash,
                    "final_resolved_url": final_url,
                }
            ],
        )
        saved_record = await self.repo.upsert_record(record)

        parts = chunk_text(extracted_text)
        chunks = [
            KnowledgeChunkData(
                id=str(uuid.uuid4()),
                knowledge_record_id=saved_record.id,
                chunk_index=idx,
                content=part,
                source_url=final_url,
                content_hash=hashlib.sha256(part.encode("utf-8")).hexdigest(),
            )
            for idx, part in enumerate(parts)
        ]
        stored_count = await self.repo.replace_chunks(saved_record.id, chunks)

        return IngestionResult(
            url=url,
            final_url=final_url,
            content_type=content_type,  # type: ignore[arg-type]
            title=saved_record.scheme_or_procedure_name,
            extracted_chars=len(extracted_text),
            chunks_stored=stored_count,
            content_hash=doc_hash,
            deduplicated=False,
            verification_status=saved_record.verification_status,
        )
