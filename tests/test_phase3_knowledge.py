"""
Local mocked tests for Phase 3 Milestone 1:
Official Knowledge Ingestion and Evidence Storage.
Zero live Tavily, Groq, or Sarvam API credits consumed.
"""
import json

import httpx
import pytest

from backend.models.knowledge import VerificationStatus
from backend.services.knowledge_ingestion import (
    OfficialKnowledgeIngestor,
    TavilySearchProvider,
    chunk_text,
    score_official_source,
)
from backend.services.knowledge_repository import InMemoryKnowledgeRepository


def _build_minimal_pdf(text: str) -> bytes:
    """Create a minimal valid single-page PDF containing the given ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_data = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream_data)} >> stream\n".encode("latin-1")
        + stream_data
        + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n".encode("latin-1"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.extend(
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(buf)


def test_official_source_prioritization():
    ap_score, ap_ok = score_official_source("https://fisheries.ap.gov.in/schemes")
    nfdb_score, nfdb_ok = score_official_source("https://nfdb.gov.in/pmmsy")
    my_score, my_ok = score_official_source("https://www.myscheme.gov.in/schemes/pmmsy")
    blog_score, blog_ok = score_official_source("https://random-blog.example.com/fishermen")

    assert ap_ok and nfdb_ok and my_ok
    assert not blog_ok
    assert ap_score > nfdb_score > my_score > blog_score


@pytest.mark.asyncio
async def test_tavily_discovery_marks_needs_verification_and_sorts_official_first():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Unofficial blog",
                        "url": "https://blog.example.com/help",
                        "content": "Some unverified summary.",
                    },
                    {
                        "title": "AP Fisheries Department",
                        "url": "https://fisheries.ap.gov.in/welfare",
                        "content": "Official Andhra Pradesh Fisheries welfare page.",
                    },
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = TavilySearchProvider(api_key="test-tavily-key", http_client=client)
        results = await provider.search_official("fishermen death assistance Andhra Pradesh")

    assert len(results) == 2
    assert results[0].url == "https://fisheries.ap.gov.in/welfare"
    assert results[0].is_official_domain is True
    assert all(r.verification_status == VerificationStatus.NEEDS_VERIFICATION for r in results)


@pytest.mark.asyncio
async def test_tavily_handles_429_gracefully_without_retry():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, json={"error": "rate limit exceeded"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = TavilySearchProvider(api_key="test-tavily-key", http_client=client)
        results = await provider.search_official("fishermen pension")

    assert results == []
    assert calls == 1


@pytest.mark.asyncio
async def test_html_ingestion_deduplication_and_search():
    html_body = b"""
    <html>
      <head><title>AP Fisheries Welfare Guidelines</title></head>
      <body>
        <nav>Home | About</nav>
        <main>
          <h1>Fishermen Accident and Death Relief</h1>
          <p>Andhra Pradesh Fisheries Department coordinates relief for registered fishermen families.</p>
        </main>
        <footer>Copyright AP Govt</footer>
      </body>
    </html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            content=html_body,
        )

    repo = InMemoryKnowledgeRepository()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ingestor = OfficialKnowledgeIngestor(repository=repo, http_client=client)
        res1 = await ingestor.ingest_url(
            "https://fisheries.ap.gov.in/welfare",
            department="AP Fisheries Department",
        )
        # Re-ingesting identical content deduplicates without duplicate chunks
        res2 = await ingestor.ingest_url(
            "https://fisheries.ap.gov.in/welfare",
            department="AP Fisheries Department",
        )

    assert res1.content_type == "html"
    assert res1.chunks_stored >= 1
    assert res1.verification_status == VerificationStatus.NEEDS_VERIFICATION
    assert res2.deduplicated is True

    hits = await repo.search_chunks("registered fishermen families")
    assert len(hits) == 1
    chunk, record = hits[0]
    assert "Andhra Pradesh Fisheries Department" in chunk.content
    assert record.official_source_url == "https://fisheries.ap.gov.in/welfare"


@pytest.mark.asyncio
async def test_pdf_go_ingestion_and_extraction():
    pdf_bytes = _build_minimal_pdf("GO Ms No 12 AP Fisheries Department Group Accident Insurance")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/pdf"},
            content=pdf_bytes,
        )

    repo = InMemoryKnowledgeRepository()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ingestor = OfficialKnowledgeIngestor(repository=repo, http_client=client)
        res = await ingestor.ingest_url(
            "https://fisheries.ap.gov.in/go/go_ms_12.pdf",
            department="AP Fisheries Department",
            go_or_document_reference="G.O.Ms.No.12",
        )

    assert res.content_type == "pdf"
    assert res.chunks_stored == 1
    assert "GO Ms No 12" in (await repo.search_chunks("Group Accident Insurance"))[0][0].content


def test_chunk_text_splits_with_overlap():
    text = " ".join(["fisheries"] * 200)
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 2
    assert all(len(c) <= 300 for c in chunks)
