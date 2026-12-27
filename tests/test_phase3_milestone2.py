"""
Local mocked tests for Phase 3 Milestone 2 (Hardened):
Evidence Freshness, Claim-Level Verification, Jurisdiction, and Deterministic Eligibility / Document Engines.
Zero live Groq, Sarvam, or Tavily calls.
"""
from datetime import date

from backend.models.case import (
    CaseStateData,
    DeathConfirmationStatus,
    FactRecord,
    IncidentCategory,
    VerificationSource,
)
from backend.models.eligibility import EligibilityStatus, RuleCondition
from backend.models.knowledge import (
    ClaimEvidence,
    JurisdictionScope,
    KnowledgeRecordData,
    VerificationStatus,
)
from backend.services.case_agent import ExtractedTurnUpdate, apply_extracted_update
from backend.services.document_engine import DocumentRequirementEngine
from backend.services.eligibility_engine import DeterministicEligibilityEngine
from backend.services.evidence_verifier import EvidenceVerifier


def _ap_scheme_record(
    status: VerificationStatus = VerificationStatus.VERIFIED,
    last_verified: str | None = "2026-12-01",
    publication_date: str | None = "2024-01-15",
    effective_date: str | None = "2024-02-01",
    expiry_date: str | None = None,
    supersession_date: str | None = None,
    superseded_by: str | None = None,
    benefit: str = "Rs. 5,00,000 (documented)",
    docs: list[str] | None = None,
    claims: list[ClaimEvidence] | None = None,
) -> KnowledgeRecordData:
    return KnowledgeRecordData(
        id="rec-ap-1",
        scheme_or_procedure_name="AP Fishermen Group Accident Relief",
        department="AP Fisheries Department",
        description="Andhra Pradesh relief for registered fishermen who die during fishing at sea.",
        benefit_amount=benefit,
        required_documents=docs
        if docs is not None
        else [
            "Fisheries Department Registration Card",
            "Death Certificate",
            "FIR / Marine Police Report (if applicable)",
        ],
        official_source_url="https://fisheries.ap.gov.in/schemes/accident-relief",
        publication_date=publication_date,
        effective_date=effective_date,
        expiry_date=expiry_date,
        supersession_date=supersession_date,
        superseded_by=superseded_by,
        last_verified_date=last_verified,
        verification_status=status,
        claims=claims or [],
    )


def _sea_death_rules(include_optional: bool = False) -> list[RuleCondition]:
    rules = [
        RuleCondition(
            field_name="incident_category",
            operator="eq",
            expected_value="fisherman_death",
            label="Fisherman death",
        ),
        RuleCondition(
            field_name="happened_at_sea",
            operator="is_true",
            label="Incident happened at sea during fishing",
        ),
        RuleCondition(
            field_name="registration.is_registered",
            operator="is_true",
            label="Registered with Fisheries Department",
        ),
    ]
    if include_optional:
        rules.append(
            RuleCondition(
                field_name="person_and_family.district",
                operator="not_empty",
                label="District for local office routing",
                mandatory=False,
            )
        )
    return rules


def test_freshness_old_valid_go_vs_expired_vs_superseded_vs_missing_date():
    verifier = EvidenceVerifier(max_verification_age_days=180)
    today = date(2026, 12, 27)

    # 1. Old GO (2021) recently verified -> still VERIFIED
    old_valid_go = _ap_scheme_record(
        publication_date="2021-03-10",
        effective_date="2021-04-01",
        last_verified="2026-12-01",
    )
    old_valid_go.id = "rec-old-valid"

    # 2. Document whose last_verified_date is >180 days ago (not expired/superseded) -> NEEDS_VERIFICATION (NOT OUTDATED)
    stale_check = _ap_scheme_record(
        publication_date="2024-01-01",
        effective_date="2024-02-01",
        last_verified="2026-01-01",
    )
    stale_check.id = "rec-stale-check"

    # 3. Explicitly expired document -> OUTDATED
    expired = _ap_scheme_record(
        last_verified="2026-12-01",
        expiry_date="2026-11-30",
    )
    expired.id = "rec-expired"

    # 4. Superseded Government Order -> OUTDATED
    superseded = _ap_scheme_record(
        last_verified="2026-12-01",
        supersession_date="2026-10-01",
        superseded_by="G.O.Ms.No.45",
    )
    superseded.id = "rec-superseded"

    # 5. Missing last_verified_date -> NEEDS_VERIFICATION
    missing_date = _ap_scheme_record(last_verified=None)
    missing_date.id = "rec-missing-date"

    res = verifier.verify_records(
        [old_valid_go, stale_check, expired, superseded, missing_date],
        reference_date=today,
    )
    by_id = {r.record_id: r for r in res}

    assert by_id["rec-old-valid"].verification_status == VerificationStatus.VERIFIED
    assert by_id["rec-stale-check"].verification_status == VerificationStatus.NEEDS_VERIFICATION
    assert by_id["rec-expired"].verification_status == VerificationStatus.OUTDATED
    assert by_id["rec-superseded"].verification_status == VerificationStatus.OUTDATED
    assert by_id["rec-missing-date"].verification_status == VerificationStatus.NEEDS_VERIFICATION


def test_claim_level_verification_and_conflicts():
    verifier = EvidenceVerifier()
    today = date(2026, 12, 27)

    # Official source with 1 verified claim (with chunk+excerpt) and 1 unsupported claim (no excerpt)
    rec = _ap_scheme_record(
        claims=[
            ClaimEvidence(
                claim_id="cl-1",
                claim_type="benefit_amount",
                claim_value="Rs. 5,00,000",
                chunk_id="chunk-1",
                supporting_excerpt="Registered fishermen family receives Rs. 5,00,000 relief.",
                official_source_url="https://fisheries.ap.gov.in/schemes/accident-relief",
                verification_status=VerificationStatus.VERIFIED,
                verified_at="2026-12-01T10:00:00Z",
            ),
            ClaimEvidence(
                claim_id="cl-2",
                claim_type="application_procedure",
                claim_value="Submit online at portal",
                chunk_id=None,
                supporting_excerpt="",
                official_source_url="https://fisheries.ap.gov.in/schemes/accident-relief",
                verification_status=VerificationStatus.VERIFIED,  # Must be downgraded!
            ),
        ]
    )
    ev = verifier.verify_records([rec], reference_date=today)[0]
    claims_by_id = {c.claim_id: c for c in ev.claim_assessments}
    assert claims_by_id["cl-1"].verification_status == VerificationStatus.VERIFIED
    assert claims_by_id["cl-2"].verification_status == VerificationStatus.NEEDS_VERIFICATION

    # Conflicting benefit amounts and conflicting application procedures across two official sources
    src_a = _ap_scheme_record(benefit="Rs. 5,00,000")
    src_a.id = "rec-a"
    src_a.application_procedure = "Apply at Fisheries Development Officer"
    src_b = _ap_scheme_record(benefit="Rs. 10,00,000")
    src_b.id = "rec-b"
    src_b.official_source_url = "https://ap.gov.in/fisheries-b"
    src_b.application_procedure = "Apply via Grama Sachivalayam"

    ev_conflicts = verifier.verify_records([src_a, src_b], reference_date=today)
    assert all(e.verification_status == VerificationStatus.CONFLICTING for e in ev_conflicts)

    # Expired supporting evidence must NOT support a VERIFIED claim
    expired_rec = _ap_scheme_record(
        expiry_date="2026-01-01",
        claims=[
            ClaimEvidence(
                claim_id="cl-exp",
                claim_type="benefit_amount",
                claim_value="Rs. 5,00,000",
                chunk_id="chunk-exp",
                supporting_excerpt="Rs. 5,00,000 relief.",
                official_source_url="https://fisheries.ap.gov.in/schemes/accident-relief",
                verification_status=VerificationStatus.VERIFIED,
            )
        ],
    )
    ev_exp = verifier.verify_records([expired_rec], reference_date=today)[0]
    assert ev_exp.claim_assessments[0].verification_status == VerificationStatus.OUTDATED


def test_jurisdiction_scopes_national_ap_and_other_state():
    verifier = EvidenceVerifier()
    today = date(2026, 12, 27)

    central_national = KnowledgeRecordData(
        id="rec-nat",
        scheme_or_procedure_name="PMMSY National Insurance",
        department="NFDB",
        description="Applicable across India / all states for registered fishers.",
        official_source_url="https://nfdb.gov.in/pmmsy",
        last_verified_date="2026-12-01",
        verification_status=VerificationStatus.VERIFIED,
    )
    other_state = KnowledgeRecordData(
        id="rec-tn",
        scheme_or_procedure_name="Tamil Nadu Fishermen Relief",
        department="TN Fisheries",
        description="Applicable only in Tamil Nadu.",
        official_source_url="https://fisheries.tn.gov.in/relief",
        last_verified_date="2026-12-01",
        verification_status=VerificationStatus.VERIFIED,
    )
    central_unknown = KnowledgeRecordData(
        id="rec-unk-jur",
        scheme_or_procedure_name="NFDB Special Grant",
        department="NFDB",
        description="Fisheries infrastructure support.",
        official_source_url="https://nfdb.gov.in/grant",
        last_verified_date="2026-12-01",
        verification_status=VerificationStatus.VERIFIED,
    )

    res = verifier.verify_records(
        [central_national, other_state, central_unknown],
        reference_date=today,
    )
    by_id = {r.record_id: r for r in res}

    assert by_id["rec-nat"].jurisdiction == JurisdictionScope.NATIONAL_PAN_INDIA
    assert by_id["rec-nat"].is_ap_applicable is True
    assert by_id["rec-nat"].verification_status == VerificationStatus.VERIFIED

    assert by_id["rec-tn"].jurisdiction == JurisdictionScope.RESTRICTED_OTHER_STATE
    assert by_id["rec-tn"].is_ap_applicable is False

    assert by_id["rec-unk-jur"].jurisdiction == JurisdictionScope.UNKNOWN
    assert by_id["rec-unk-jur"].verification_status == VerificationStatus.NEEDS_VERIFICATION


def test_eligibility_and_document_engines_with_outdated_conflicting_and_optional_rules():
    verifier = EvidenceVerifier()
    elig = DeterministicEligibilityEngine()
    doc_engine = DocumentRequirementEngine()
    today = date(2026, 12, 27)

    state = CaseStateData(
        case_id="c-edge",
        documents_available=["Death Certificate"],
        known_facts={
            "incident_category": FactRecord(
                field_name="incident_category", value="fisherman_death", source=VerificationSource.OFFICIALLY_VERIFIED
            ),
            "happened_at_sea": FactRecord(
                field_name="happened_at_sea", value=True, source=VerificationSource.OFFICIALLY_VERIFIED
            ),
            "registration.is_registered": FactRecord(
                field_name="registration.is_registered", value=True, source=VerificationSource.OFFICIALLY_VERIFIED
            ),
        },
    )

    # 1. OUTDATED evidence -> UNCLEAR_HUMAN_VERIFICATION_REQUIRED & warning note on documents
    outdated_rec = _ap_scheme_record(expiry_date="2026-01-01")
    ev_out = verifier.verify_records([outdated_rec], reference_date=today)[0]
    assert elig.assess(state, outdated_rec, ev_out, _sea_death_rules()).status == EligibilityStatus.UNCLEAR_HUMAN_VERIFICATION_REQUIRED
    doc_out = doc_engine.build_checklist(state, outdated_rec, ev_out)
    assert doc_out.evidence_status == VerificationStatus.OUTDATED
    assert "outdated" in doc_out.note.lower()

    # 2. CONFLICTING evidence -> UNCLEAR_HUMAN_VERIFICATION_REQUIRED & warning note on documents
    conf_rec = _ap_scheme_record(status=VerificationStatus.CONFLICTING)
    ev_conf = verifier.verify_records([conf_rec], reference_date=today)[0]
    assert elig.assess(state, conf_rec, ev_conf, _sea_death_rules()).status == EligibilityStatus.UNCLEAR_HUMAN_VERIFICATION_REQUIRED
    doc_conf = doc_engine.build_checklist(state, conf_rec, ev_conf)
    assert doc_conf.evidence_status == VerificationStatus.CONFLICTING
    assert "conflict" in doc_conf.note.lower()

    # 3. Optional RuleCondition missing does NOT block ELIGIBLE_BASED_ON_VERIFIED_INFO
    valid_rec = _ap_scheme_record()
    ev_valid = verifier.verify_records([valid_rec], reference_date=today)[0]
    res_opt = elig.assess(state, valid_rec, ev_valid, _sea_death_rules(include_optional=True))
    assert res_opt.status == EligibilityStatus.ELIGIBLE_BASED_ON_VERIFIED_INFO


def test_eligibility_never_uses_fisherman_death_alone_and_freezes_conflicts():
    verifier = EvidenceVerifier()
    elig = DeterministicEligibilityEngine()
    rec = _ap_scheme_record()
    ev = verifier.verify_records([rec], reference_date=date(2026, 12, 27))[0]

    # Death at home -> NOT_ELIGIBLE for sea-accident scheme
    state_home = CaseStateData(
        case_id="c-home",
        known_facts={
            "incident_category": FactRecord(
                field_name="incident_category", value="fisherman_death", source=VerificationSource.OFFICIALLY_VERIFIED
            ),
            "happened_at_sea": FactRecord(
                field_name="happened_at_sea", value=False, source=VerificationSource.OFFICIALLY_VERIFIED
            ),
            "registration.is_registered": FactRecord(
                field_name="registration.is_registered", value=True, source=VerificationSource.OFFICIALLY_VERIFIED
            ),
        },
    )
    assert elig.assess(state_home, rec, ev, _sea_death_rules()).status == EligibilityStatus.NOT_ELIGIBLE

    # Conflicting safety-critical facts remain unresolved and block eligibility
    s1 = apply_extracted_update(
        CaseStateData(case_id="c-cf"),
        ExtractedTurnUpdate(
            incident_category=IncidentCategory.FISHERMAN_DEATH,
            happened_at_sea=True,
            death_confirmation_status=DeathConfirmationStatus.UNCONFIRMED,
            is_registered=True,
        ),
    )
    s2 = apply_extracted_update(
        s1,
        ExtractedTurnUpdate(happened_at_sea=False, death_confirmation_status=DeathConfirmationStatus.CONFIRMED),
    )
    assert s2.happened_at_sea is True
    assert s2.death_confirmation_status == DeathConfirmationStatus.UNCONFIRMED
    assert elig.assess(s2, rec, ev, _sea_death_rules()).status == EligibilityStatus.UNCLEAR_HUMAN_VERIFICATION_REQUIRED
