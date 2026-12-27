from datetime import date, datetime, timezone
import re
from typing import Any, Optional
from urllib.parse import urlparse

from backend.models.eligibility import EvidenceAssessment
from backend.models.knowledge import (
    ClaimEvidence,
    JurisdictionScope,
    KnowledgeRecordData,
    VerificationStatus,
)
from backend.services.knowledge_ingestion import score_official_source

CENTRAL_ONLY_DOMAINS = (
    "nfdb.gov.in",
    "myscheme.gov.in",
    "indiacode.nic.in",
    "data.gov.in",
)

OTHER_STATE_NAMES = (
    "tamil nadu",
    "kerala",
    "odisha",
    "karnataka",
    "maharashtra",
    "gujarat",
    "west bengal",
    "goa",
    "telangana",
)

_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "are",
    "was",
    "were",
    "must",
    "have",
    "has",
    "had",
    "per",
    "under",
    "into",
    "only",
    "that",
    "this",
    "all",
    "any",
    "not",
    "will",
    "can",
    "may",
    "lakh",
    "lakhs",
    "lac",
    "lacs",
    "crore",
    "crores",
    "thousand",
    "rupees",
    "inr",
}


def _parse_iso_date(val: Optional[str]) -> Optional[date]:
    """Parse ISO date or timestamp, normalizing timezone-aware timestamps to UTC date."""
    if not val:
        return None
    raw = val.strip()
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc)
        return dt.date()
    except ValueError:
        try:
            return date.fromisoformat(raw[:10])
        except ValueError:
            return None


def _extract_normalized_numbers(text: str) -> set[str]:
    """
    Extract exact numeric values from text, normalizing Indian currency units
    (lakh/crore/thousand) and comma-formatted numbers so '₹5 lakh' == '5,00,000' == '500000'
    while never matching partial substrings like '50000'.
    """
    low = text.lower()
    nums: set[str] = set()

    # Handle unit multipliers first
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(lakh|lakhs|lac|lacs|crore|crores|thousand)\b", low):
        val = float(m.group(1))
        unit = m.group(2)
        if unit.startswith("crore"):
            nums.add(str(int(round(val * 10_000_000))))
        elif unit.startswith("l"):
            nums.add(str(int(round(val * 100_000))))
        elif unit == "thousand":
            nums.add(str(int(round(val * 1_000))))

    # Remove commas in formatted numbers like 5,00,000 or 50,000
    no_commas = re.sub(r"(?<=\d),(?=\d)", "", low)
    # Remove unit-qualified numbers already converted
    stripped_units = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:lakh|lakhs|lac|lacs|crore|crores|thousand)\b",
        " ",
        no_commas,
    )
    for m in re.finditer(r"(?<![.\d])\d+(?:\.\d+)?(?![.\d])", stripped_units):
        raw_num = m.group(0)
        if "." in raw_num:
            nums.add(raw_num.rstrip("0").rstrip(".") or "0")
        else:
            nums.add(str(int(raw_num)))
    return nums


def _extract_percentages(text: str) -> set[str]:
    return {m.group(1) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%", text)}


def _extract_iso_dates(text: str) -> set[str]:
    return set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text))


def _meaningful_tokens(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9\u0c00-\u0c7f]{3,}", text.lower()))
    return {t for t in tokens if t not in _STOPWORDS and not t.isdigit()}


def _single_item_supported(item_str: str, excerpt: str) -> bool:
    """Conservatively check whether a single claim string is supported by the excerpt."""
    if not item_str.strip() or not excerpt.strip():
        return False

    claim_pcts = _extract_percentages(item_str)
    if claim_pcts and not claim_pcts.issubset(_extract_percentages(excerpt)):
        return False

    claim_dates = _extract_iso_dates(item_str)
    if claim_dates and not claim_dates.issubset(_extract_iso_dates(excerpt)):
        return False

    claim_nums = _extract_normalized_numbers(item_str)
    excerpt_nums = _extract_normalized_numbers(excerpt)
    if claim_nums and not claim_nums.issubset(excerpt_nums):
        return False

    claim_tokens = _meaningful_tokens(item_str)
    excerpt_tokens = _meaningful_tokens(excerpt)
    if claim_tokens:
        overlap = len(claim_tokens & excerpt_tokens)
        ratio = overlap / len(claim_tokens)
        if ratio < 0.7:
            return False
    elif not claim_nums and not claim_pcts and not claim_dates:
        return False

    return True


def excerpt_supports_claim(claim_value: Any, supporting_excerpt: str) -> bool:
    """
    Conservative deterministic validation that supporting_excerpt actually supports claim_value.
    False negatives are acceptable; false positives are not.
    """
    if not supporting_excerpt.strip():
        return False
    if isinstance(claim_value, list):
        if not claim_value:
            return False
        return all(_single_item_supported(str(item), supporting_excerpt) for item in claim_value)
    return _single_item_supported(str(claim_value), supporting_excerpt)


def resolve_jurisdiction(record: KnowledgeRecordData) -> tuple[JurisdictionScope, Optional[bool]]:
    """
    Explicitly classify jurisdiction into NATIONAL_PAN_INDIA, ANDHRA_PRADESH_SPECIFIC,
    RESTRICTED_OTHER_STATE, or UNKNOWN without assuming central schemes are inapplicable.
    """
    if record.jurisdiction != JurisdictionScope.UNKNOWN:
        if record.jurisdiction in (
            JurisdictionScope.ANDHRA_PRADESH_SPECIFIC,
            JurisdictionScope.NATIONAL_PAN_INDIA,
        ):
            return record.jurisdiction, True
        if record.jurisdiction == JurisdictionScope.RESTRICTED_OTHER_STATE:
            return record.jurisdiction, False

    host = (urlparse(record.official_source_url).hostname or "").lower()
    combined = f"{record.scheme_or_procedure_name} {record.department} {record.description}".lower()

    if host.endswith("ap.gov.in") or "andhra pradesh" in combined:
        return JurisdictionScope.ANDHRA_PRADESH_SPECIFIC, True

    if any(
        phrase in combined
        for phrase in ("all states", "pan-india", "throughout india", "across india", "national")
    ) and not any(st in combined for st in OTHER_STATE_NAMES):
        return JurisdictionScope.NATIONAL_PAN_INDIA, True

    if any(st in combined for st in OTHER_STATE_NAMES):
        return JurisdictionScope.RESTRICTED_OTHER_STATE, False

    if any(host == d or host.endswith("." + d) for d in CENTRAL_ONLY_DOMAINS):
        return JurisdictionScope.UNKNOWN, None

    return JurisdictionScope.UNKNOWN, None


class EvidenceVerifier:
    """
    Verifies official knowledge records and individual ClaimEvidence items for authority,
    freshness (distinguishing expiry/supersession from re-verification age), jurisdiction,
    and inter-source conflicts.
    """

    def __init__(self, max_verification_age_days: int = 180) -> None:
        self.max_verification_age_days = max_verification_age_days

    def verify_records(
        self,
        records: list[KnowledgeRecordData],
        reference_date: Optional[date] = None,
    ) -> list[EvidenceAssessment]:
        if not records:
            return []

        today = reference_date or datetime.now(timezone.utc).date()

        # Detect conflicts across records with the same normalized scheme/procedure name
        by_name: dict[str, list[KnowledgeRecordData]] = {}
        for rec in records:
            key = rec.scheme_or_procedure_name.strip().lower()
            by_name.setdefault(key, []).append(rec)

        conflicting_names: set[str] = set()
        conflicting_claim_keys: set[tuple[str, str]] = set()

        for name_key, group in by_name.items():
            if len(group) > 1:
                benefits = {
                    (g.benefit_amount or "").strip().lower()
                    for g in group
                    if g.benefit_amount
                }
                procedures = {
                    (g.application_procedure or "").strip().lower()
                    for g in group
                    if g.application_procedure
                }
                if len(benefits) > 1 or len(procedures) > 1:
                    conflicting_names.add(name_key)

                claim_vals_by_type: dict[str, set[str]] = {}
                for g in group:
                    for cl in g.claims:
                        claim_vals_by_type.setdefault(cl.claim_type, set()).add(
                            str(cl.claim_value).strip().lower()
                        )
                for c_type, vals in claim_vals_by_type.items():
                    if len(vals) > 1:
                        conflicting_claim_keys.add((name_key, c_type))

        assessments: list[EvidenceAssessment] = []
        for rec in records:
            issues: list[str] = []
            score, is_official = score_official_source(rec.official_source_url)
            jurisdiction, ap_applicable = resolve_jurisdiction(rec)
            name_key = rec.scheme_or_procedure_name.strip().lower()

            expiry_dt = _parse_iso_date(rec.expiry_date)
            supersession_dt = _parse_iso_date(rec.supersession_date)
            effective_dt = _parse_iso_date(rec.effective_date)
            verified_dt = _parse_iso_date(rec.last_verified_date)
            has_superseded_by = bool((rec.superseded_by or "").strip())

            # Expiry boundary: valid through expiry_date, OUTDATED starting expiry_date + 1 day
            is_expired = expiry_dt is not None and expiry_dt < today
            # Supersession: OUTDATED only when supersession_date <= today (or explicitly marked OUTDATED)
            is_superseded_now = supersession_dt is not None and supersession_dt <= today
            is_scheduled_supersession = supersession_dt is not None and supersession_dt > today
            is_unverified_supersession_ref = (
                supersession_dt is None
                and has_superseded_by
                and rec.verification_status != VerificationStatus.OUTDATED
            )

            if is_scheduled_supersession:
                issues.append(
                    f"Scheduled for supersession on {rec.supersession_date}"
                    f"{f' by {rec.superseded_by}' if has_superseded_by else ''}."
                )

            if rec.verification_status == VerificationStatus.UNAVAILABLE:
                status = VerificationStatus.UNAVAILABLE
                issues.append("Source marked unavailable.")
            elif (
                rec.verification_status == VerificationStatus.OUTDATED
                or is_expired
                or is_superseded_now
            ):
                status = VerificationStatus.OUTDATED
                if is_expired:
                    issues.append(f"Document expired on {rec.expiry_date}.")
                elif is_superseded_now:
                    issues.append(
                        f"Document superseded on {rec.supersession_date}"
                        f"{f' by {rec.superseded_by}' if has_superseded_by else ''}."
                    )
                else:
                    issues.append("Record explicitly marked OUTDATED.")
            elif is_unverified_supersession_ref:
                status = VerificationStatus.NEEDS_VERIFICATION
                issues.append(
                    f"superseded_by '{rec.superseded_by}' is set without supersession_date; needs verification."
                )
            elif not is_official:
                status = VerificationStatus.NEEDS_VERIFICATION
                issues.append("Non-official source domain; cannot be marked VERIFIED.")
            elif (
                name_key in conflicting_names
                or rec.verification_status == VerificationStatus.CONFLICTING
            ):
                status = VerificationStatus.CONFLICTING
                issues.append("Conflicting official records found for this scheme/procedure.")
            elif effective_dt is not None and effective_dt > today:
                status = VerificationStatus.NEEDS_VERIFICATION
                issues.append(f"Effective date {rec.effective_date} is in the future.")
            elif verified_dt is None:
                status = VerificationStatus.NEEDS_VERIFICATION
                issues.append("Missing last_verified_date; confirmation incomplete.")
            elif (today - verified_dt).days > self.max_verification_age_days:
                # Stale verification check -> NEEDS_VERIFICATION, NOT OUTDATED
                status = VerificationStatus.NEEDS_VERIFICATION
                issues.append(
                    f"Last verified {(today - verified_dt).days} days ago; re-verification needed."
                )
            elif jurisdiction == JurisdictionScope.RESTRICTED_OTHER_STATE:
                status = VerificationStatus.NEEDS_VERIFICATION
                issues.append("Restricted to another state; not applicable to Andhra Pradesh.")
            elif ap_applicable is not True:
                status = VerificationStatus.NEEDS_VERIFICATION
                issues.append("Jurisdiction applicability for Andhra Pradesh needs verification.")
            elif rec.verification_status == VerificationStatus.VERIFIED:
                status = VerificationStatus.VERIFIED
            else:
                status = VerificationStatus.NEEDS_VERIFICATION
                issues.append("Record has not completed official verification.")

            verified_claims = self._verify_claims(
                rec=rec,
                parent_status=status,
                is_official=is_official,
                jurisdiction=jurisdiction,
                ap_applicable=ap_applicable,
                conflicting_claim_keys=conflicting_claim_keys,
            )

            assessments.append(
                EvidenceAssessment(
                    record_id=rec.id,
                    scheme_or_procedure_name=rec.scheme_or_procedure_name,
                    official_source_url=rec.official_source_url,
                    verification_status=status,
                    authority_score=score,
                    is_official_domain=is_official,
                    jurisdiction=jurisdiction,
                    is_ap_applicable=ap_applicable,
                    last_verified_date=rec.last_verified_date,
                    effective_date=rec.effective_date,
                    expiry_date=rec.expiry_date,
                    supersession_date=rec.supersession_date,
                    superseded_by=rec.superseded_by,
                    claim_assessments=verified_claims,
                    issues=issues,
                )
            )

        return assessments

    @staticmethod
    def _verify_claims(
        rec: KnowledgeRecordData,
        parent_status: VerificationStatus,
        is_official: bool,
        jurisdiction: JurisdictionScope,
        ap_applicable: Optional[bool],
        conflicting_claim_keys: set[tuple[str, str]],
    ) -> list[ClaimEvidence]:
        name_key = rec.scheme_or_procedure_name.strip().lower()
        out: list[ClaimEvidence] = []

        for cl in rec.claims:
            has_traceability = bool((cl.chunk_id or "").strip()) and bool(
                cl.supporting_excerpt.strip()
            )
            has_valid_verified_at = _parse_iso_date(cl.verified_at) is not None
            excerpt_matches = (
                excerpt_supports_claim(cl.claim_value, cl.supporting_excerpt)
                if has_traceability
                else False
            )

            if parent_status == VerificationStatus.OUTDATED:
                cl_status = VerificationStatus.OUTDATED
            elif (
                parent_status == VerificationStatus.CONFLICTING
                or (name_key, cl.claim_type) in conflicting_claim_keys
            ):
                cl_status = VerificationStatus.CONFLICTING
            elif (
                not is_official
                or not has_traceability
                or not excerpt_matches
                or not has_valid_verified_at
                or ap_applicable is not True
            ):
                cl_status = VerificationStatus.NEEDS_VERIFICATION
            elif (
                parent_status == VerificationStatus.VERIFIED
                and cl.verification_status == VerificationStatus.VERIFIED
            ):
                cl_status = VerificationStatus.VERIFIED
            else:
                cl_status = VerificationStatus.NEEDS_VERIFICATION

            out.append(
                cl.model_copy(
                    update={
                        "verification_status": cl_status,
                        "jurisdiction": jurisdiction
                        if cl.jurisdiction == JurisdictionScope.UNKNOWN
                        else cl.jurisdiction,
                    }
                )
            )
        return out
