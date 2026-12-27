"""
Regression tests for Phase 3 Milestone 2 final audit fixes:
1. Supersession, expiry, and timezone boundary handling.
2. Conservative claim supporting-excerpt and verified_at validation.
Zero live Groq, Sarvam, or Tavily calls.
"""
from datetime import date

from backend.models.knowledge import (
    ClaimEvidence,
    KnowledgeRecordData,
    VerificationStatus,
)
from backend.services.evidence_verifier import EvidenceVerifier


def _base_record(**kwargs) -> KnowledgeRecordData:
    defaults = dict(
        id="rec-h-1",
        scheme_or_procedure_name="AP Fishermen Relief",
        department="AP Fisheries Department",
        description="Andhra Pradesh fisheries relief scheme.",
        official_source_url="https://fisheries.ap.gov.in/schemes/relief",
        last_verified_date="2026-12-01",
        verification_status=VerificationStatus.VERIFIED,
    )
    defaults.update(kwargs)
    return KnowledgeRecordData(**defaults)


def test_supersession_future_current_past_and_missing_date():
    verifier = EvidenceVerifier()
    today = date(2026, 12, 27)

    # Future supersession_date with superseded_by -> still VERIFIED (scheduled replacement)
    future_sup = _base_record(
        id="rec-fut-sup",
        supersession_date="2027-03-01",
        superseded_by="G.O.Ms.No.99",
    )
    # Current-day supersession_date -> OUTDATED
    today_sup = _base_record(
        id="rec-today-sup",
        supersession_date="2026-12-27",
        superseded_by="G.O.Ms.No.88",
    )
    # Past supersession_date -> OUTDATED
    past_sup = _base_record(
        id="rec-past-sup",
        supersession_date="2026-10-01",
    )
    # Missing supersession_date with superseded_by populated -> NEEDS_VERIFICATION
    missing_sup_dt = _base_record(
        id="rec-miss-sup",
        supersession_date=None,
        superseded_by="G.O.Ms.No.77",
    )

    res = verifier.verify_records(
        [future_sup, today_sup, past_sup, missing_sup_dt], reference_date=today
    )
    by_id = {r.record_id: r for r in res}

    assert by_id["rec-fut-sup"].verification_status == VerificationStatus.VERIFIED
    assert any("Scheduled for supersession" in i for i in by_id["rec-fut-sup"].issues)
    assert by_id["rec-today-sup"].verification_status == VerificationStatus.OUTDATED
    assert by_id["rec-past-sup"].verification_status == VerificationStatus.OUTDATED
    assert by_id["rec-miss-sup"].verification_status == VerificationStatus.NEEDS_VERIFICATION


def test_expiry_boundaries_and_timezone_normalization():
    verifier = EvidenceVerifier()
    today = date(2026, 12, 27)

    # Future expiry -> VERIFIED
    fut_exp = _base_record(id="rec-fut-exp", expiry_date="2027-01-15")
    # Current-day expiry -> valid through expiry_date (VERIFIED)
    today_exp = _base_record(id="rec-today-exp", expiry_date="2026-12-27")
    # Timezone-aware IST timestamp "2026-12-27T02:00:00+05:30" -> UTC 2026-12-26 -> OUTDATED on 2026-12-27
    tz_past_exp = _base_record(id="rec-tz-past", expiry_date="2026-12-27T02:00:00+05:30")
    # Timezone-aware IST timestamp "2026-12-27T20:00:00+05:30" -> UTC 2026-12-27 -> still valid today
    tz_today_exp = _base_record(id="rec-tz-today", expiry_date="2026-12-27T20:00:00+05:30")

    res = verifier.verify_records(
        [fut_exp, today_exp, tz_past_exp, tz_today_exp], reference_date=today
    )
    by_id = {r.record_id: r for r in res}

    assert by_id["rec-fut-exp"].verification_status == VerificationStatus.VERIFIED
    assert by_id["rec-today-exp"].verification_status == VerificationStatus.VERIFIED
    assert by_id["rec-tz-past"].verification_status == VerificationStatus.OUTDATED
    assert by_id["rec-tz-today"].verification_status == VerificationStatus.VERIFIED


def test_claim_amount_lakh_matching_vs_unrelated_vs_50000():
    verifier = EvidenceVerifier()
    today = date(2026, 12, 27)

    claims = [
        ClaimEvidence(
            claim_id="cl-match",
            claim_type="benefit_amount",
            claim_value="₹5 lakh",
            chunk_id="ch-1",
            supporting_excerpt="Registered fisherman family receives Rs. 5,00,000 relief.",
            official_source_url="https://fisheries.ap.gov.in/schemes/relief",
            verification_status=VerificationStatus.VERIFIED,
            verified_at="2026-12-01T10:00:00Z",
        ),
        ClaimEvidence(
            claim_id="cl-unrelated",
            claim_type="benefit_amount",
            claim_value="₹5 lakh",
            chunk_id="ch-2",
            supporting_excerpt="Andhra Pradesh Fisheries Department publishes annual statistics.",
            official_source_url="https://fisheries.ap.gov.in/schemes/relief",
            verification_status=VerificationStatus.VERIFIED,
            verified_at="2026-12-01T10:00:00Z",
        ),
        ClaimEvidence(
            claim_id="cl-50k",
            claim_type="benefit_amount",
            claim_value="₹5 lakh",
            chunk_id="ch-3",
            supporting_excerpt="Boat repair subsidy up to Rs. 50,000 is provided.",
            official_source_url="https://fisheries.ap.gov.in/schemes/relief",
            verification_status=VerificationStatus.VERIFIED,
            verified_at="2026-12-01T10:00:00Z",
        ),
    ]
    rec = _base_record(claims=claims)
    ev = verifier.verify_records([rec], reference_date=today)[0]
    by_id = {c.claim_id: c for c in ev.claim_assessments}

    assert by_id["cl-match"].verification_status == VerificationStatus.VERIFIED
    assert by_id["cl-unrelated"].verification_status == VerificationStatus.NEEDS_VERIFICATION
    assert by_id["cl-50k"].verification_status == VerificationStatus.NEEDS_VERIFICATION


def test_claim_dates_documents_eligibility_and_missing_verified_at():
    verifier = EvidenceVerifier()
    today = date(2026, 12, 27)

    claims = [
        ClaimEvidence(
            claim_id="cl-date-match",
            claim_type="application_procedure",
            claim_value="Apply before 2026-12-31 at Fisheries Office",
            chunk_id="ch-d1",
            supporting_excerpt="Families must apply before 2026-12-31 at the Fisheries Office.",
            official_source_url="https://fisheries.ap.gov.in/schemes/relief",
            verification_status=VerificationStatus.VERIFIED,
            verified_at="2026-12-01T10:00:00Z",
        ),
        ClaimEvidence(
            claim_id="cl-date-mismatch",
            claim_type="application_procedure",
            claim_value="Apply before 2026-12-31 at Fisheries Office",
            chunk_id="ch-d2",
            supporting_excerpt="Families must apply before 2025-06-30 at the Fisheries Office.",
            official_source_url="https://fisheries.ap.gov.in/schemes/relief",
            verification_status=VerificationStatus.VERIFIED,
            verified_at="2026-12-01T10:00:00Z",
        ),
        ClaimEvidence(
            claim_id="cl-docs-match",
            claim_type="required_documents",
            claim_value=["Fisheries Registration Card", "Death Certificate"],
            chunk_id="ch-doc1",
            supporting_excerpt="Required: Fisheries Registration Card and Death Certificate.",
            official_source_url="https://fisheries.ap.gov.in/schemes/relief",
            verification_status=VerificationStatus.VERIFIED,
            verified_at="2026-12-01T10:00:00Z",
        ),
        ClaimEvidence(
            claim_id="cl-docs-mismatch",
            claim_type="required_documents",
            claim_value=["Fisheries Registration Card", "Legal Heir Certificate"],
            chunk_id="ch-doc2",
            supporting_excerpt="Required: Fisheries Registration Card and Death Certificate.",
            official_source_url="https://fisheries.ap.gov.in/schemes/relief",
            verification_status=VerificationStatus.VERIFIED,
            verified_at="2026-12-01T10:00:00Z",
        ),
        ClaimEvidence(
            claim_id="cl-elig-unsupported",
            claim_type="eligibility_conditions",
            claim_value="Fisherman must hold active marine fishing license",
            chunk_id="ch-e1",
            supporting_excerpt="Relief is available to coastal residents.",
            official_source_url="https://fisheries.ap.gov.in/schemes/relief",
            verification_status=VerificationStatus.VERIFIED,
            verified_at="2026-12-01T10:00:00Z",
        ),
        ClaimEvidence(
            claim_id="cl-no-verified-at",
            claim_type="responsible_authority",
            claim_value="AP Fisheries Department",
            chunk_id="ch-auth",
            supporting_excerpt="Administered by AP Fisheries Department.",
            official_source_url="https://fisheries.ap.gov.in/schemes/relief",
            verification_status=VerificationStatus.VERIFIED,
            verified_at=None,
        ),
    ]

    rec = _base_record(claims=claims)
    ev = verifier.verify_records([rec], reference_date=today)[0]
    by_id = {c.claim_id: c for c in ev.claim_assessments}

    assert by_id["cl-date-match"].verification_status == VerificationStatus.VERIFIED
    assert by_id["cl-date-mismatch"].verification_status == VerificationStatus.NEEDS_VERIFICATION
    assert by_id["cl-docs-match"].verification_status == VerificationStatus.VERIFIED
    assert by_id["cl-docs-mismatch"].verification_status == VerificationStatus.NEEDS_VERIFICATION
    assert by_id["cl-elig-unsupported"].verification_status == VerificationStatus.NEEDS_VERIFICATION
    assert by_id["cl-no-verified-at"].verification_status == VerificationStatus.NEEDS_VERIFICATION
