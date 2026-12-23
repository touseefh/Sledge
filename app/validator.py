"""Deterministic structural, range, and cross-field validation plus needs_review logic."""

from __future__ import annotations

import datetime as dt
import math
import re
from typing import Any

from app.confidence import (
    CONDITIONAL_APPROVAL_CAP,
    CONFLICT_CONFIDENCE_CAP,
    GENERIC_APPROVED_CONFIDENCE_CAP,
    INCOMPLETE_INTERNAL_APPROVAL_CAP,
    UNCLEAR_AUTHORITY_APPROVAL_CAP,
    WITHDRAWN_OR_EXPIRED_APPROVAL_CAP,
    adjust_field_confidence,
    check_cost_breakdown_consistency,
    clamp_confidence,
    detect_document_conflicts,
    has_ambiguous_slash_date,
    has_pending_approval_language,
    is_evidence_grounded,
)
from app.models import (
    ApprovalAssessment,
    ChangeOrderOutput,
    DocumentConflictFlags,
    ExtractionResult,
    FIELD_NAMES,
    InternalExtraction,
    ValidationIssue,
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MONTH_NAME_DATE_RE = re.compile(
    r"^(January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+(\d{1,2}),?\s+(\d{4})$",
    re.IGNORECASE,
)
_DAY_MONTH_NAME_DATE_RE = re.compile(
    r"^(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?,?\s+(\d{4})$",
    re.IGNORECASE,
)
_SLASH_DATE_FULL_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")

_APPROVAL_STATUS_MAP: dict[str, str] = {
    "approved": "Approved",
    "approved by project director": "Approved",
    "approved by the project director": "Approved",
    "pending": "Pending Approval",
    "pending approval": "Pending Approval",
    "awaiting approval": "Pending Approval",
    "submitted for approval": "Pending Approval",
    "rejected": "Rejected",
    "denied": "Rejected",
    "draft": "Draft",
    "submitted": "Submitted",
    "under review": "Under Review",
    "in review": "Under Review",
    "partially approved": "Partially Approved",
    "partial approval": "Partially Approved",
}

_FLAG_ISSUES: tuple[tuple[str, str, str, str], ...] = (
    ("ambiguous_amount", "ambiguous_amount", "amount", "Financial adjustment is ambiguous or conflicting in the source document."),
    ("conflicting_schedule", "conflicting_schedule", "schedule_impact_days", "Schedule impact estimates conflict in the source document."),
    ("ambiguous_date", "ambiguous_date", "date", "Document date is ambiguous and cannot be safely normalized."),
    ("contradictory_approval", "contradictory_approval_status", "approval_status", "Document contains contradictory approval statements."),
)


def _safe_date(year: int, month: int, day: int) -> tuple[str | None, str | None]:
    try:
        return dt.date(year, month, day).isoformat(), None
    except ValueError:
        return None, "impossible_date"


def normalize_date_value(raw_value: Any) -> tuple[str | None, str | None]:
    """Validate and normalize unambiguous dates to YYYY-MM-DD."""
    if raw_value is None:
        return None, None
    if not isinstance(raw_value, str):
        return None, "invalid_date_type"
    text = raw_value.strip()
    if not text:
        return None, None

    if _ISO_DATE_RE.match(text):
        try:
            return dt.date.fromisoformat(text).isoformat(), None
        except ValueError:
            return None, "impossible_date"

    month_match = _MONTH_NAME_DATE_RE.match(text)
    if month_match:
        normalized = f"{month_match.group(1).rstrip('.')} {month_match.group(2)} {month_match.group(3)}"
        for fmt in ("%B %d %Y", "%b %d %Y"):
            try:
                return dt.datetime.strptime(normalized, fmt).date().isoformat(), None
            except ValueError:
                continue
        return None, "impossible_date"

    day_month_match = _DAY_MONTH_NAME_DATE_RE.match(text)
    if day_month_match:
        normalized = f"{day_month_match.group(1)} {day_month_match.group(2).rstrip('.')} {day_month_match.group(3)}"
        for fmt in ("%d %B %Y", "%d %b %Y"):
            try:
                return dt.datetime.strptime(normalized, fmt).date().isoformat(), None
            except ValueError:
                continue
        return None, "impossible_date"

    slash_match = _SLASH_DATE_FULL_RE.match(text)
    if slash_match:
        first, second, year = int(slash_match.group(1)), int(slash_match.group(2)), int(slash_match.group(3))
        if first > 12 and 1 <= second <= 12:
            return _safe_date(year, second, first)
        if second > 12 and 1 <= first <= 12:
            return _safe_date(year, first, second)
        if first == second and 1 <= first <= 12:
            return _safe_date(year, first, second)
        if 1 <= first <= 12 and 1 <= second <= 12:
            return None, "ambiguous_date"
        return None, "impossible_date"

    return None, "invalid_date_format"


def normalize_approval_status(raw_value: Any) -> tuple[str | None, str | None]:
    """Normalize common approval-state phrases to consistent labels."""
    if raw_value is None:
        return None, None
    if not isinstance(raw_value, str):
        return None, "invalid_string_type"
    cleaned = " ".join(raw_value.strip().split())
    if not cleaned:
        return None, None

    key = cleaned.lower().rstrip(".")
    if key in _APPROVAL_STATUS_MAP:
        return _APPROVAL_STATUS_MAP[key], None
    if ("not yet" in key and "approv" in key) or "submitted for approval" in key:
        return "Pending Approval", None
    if key.startswith("approved by "):
        return "Approved", None
    return cleaned, None


def _validate_string(raw_value: Any) -> tuple[str | None, str | None]:
    if raw_value is None:
        return None, None
    if not isinstance(raw_value, str):
        return None, "invalid_string_type"
    cleaned = raw_value.strip()
    return (cleaned or None), None


def _validate_amount(raw_value: Any) -> tuple[float | None, str | None]:
    if raw_value is None:
        return None, None
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        return None, "invalid_amount_type"
    numeric = float(raw_value)
    if not math.isfinite(numeric):
        return None, "non_finite_amount"
    return numeric, None


def _validate_schedule(raw_value: Any) -> tuple[int | None, str | None]:
    if raw_value is None:
        return None, None
    if isinstance(raw_value, bool) or not isinstance(raw_value, int):
        return None, "invalid_schedule_type"
    return raw_value, None


_FIELD_VALIDATORS = {
    "date": normalize_date_value,
    "amount": _validate_amount,
    "schedule_impact_days": _validate_schedule,
    "approval_status": normalize_approval_status,
}


def _resolve_approval(
    value: str | None,
    confidence: float,
    assessment: ApprovalAssessment | None,
    evidence: str | None,
    source_text: str,
    flags: DocumentConflictFlags,
    issues: list[ValidationIssue],
) -> tuple[str | None, float]:
    """Apply authority-aware approval rules and confidence caps (Cases A–G)."""
    if value is None:
        return None, 0.0

    # Verify any structured supporting quotes appear in the source document.
    if assessment and source_text and assessment.supporting_evidence:
        if any(not is_evidence_grounded(q, source_text) for q in assessment.supporting_evidence):
            confidence = min(confidence, 0.65)
            issues.append(
                ValidationIssue(
                    "ungrounded_approval_evidence",
                    "approval_status",
                    "One or more approval supporting evidence quotes were not found verbatim in document.",
                )
            )

    a = assessment or ApprovalAssessment()
    internal_states = (
        a.internal_approval,
        a.technical_approval,
        a.financial_approval,
        a.project_manager_approval,
    )
    internal_incomplete = any(s in ("pending", "incomplete") for s in internal_states)
    internal_rejected = any(s == "rejected" for s in internal_states)
    internal_approved = any(s == "approved" for s in internal_states)

    # Withdrawn / revoked approval can never remain "Approved".
    if a.is_withdrawn or a.client_authorization == "withdrawn" or a.final_authorization == "withdrawn":
        flags.contradictory_approval = True
        issues.append(
            ValidationIssue(
                "approval_withdrawn",
                "approval_status",
                "Approval was granted and subsequently withdrawn or revoked.",
            )
        )
        new_value = "Rejected" if value == "Rejected" else "Pending Approval"
        return new_value, clamp_confidence(min(confidence, WITHDRAWN_OR_EXPIRED_APPROVAL_CAP))

    # Expired or superseded approval can never remain "Approved".
    if (
        a.is_expired_or_superseded
        or a.client_authorization in ("expired", "superseded")
        or a.final_authorization in ("expired", "superseded")
    ):
        issues.append(
            ValidationIssue(
                "approval_expired_or_superseded",
                "approval_status",
                "Approval has expired or been superseded and requires renewed authorization.",
            )
        )
        return "Pending Approval", clamp_confidence(min(confidence, WITHDRAWN_OR_EXPIRED_APPROVAL_CAP))

    # Explicit contradiction (Case F) or "Approved" conflicting with pending/incomplete/rejected signals.
    conflicts_with_pending = (
        value == "Approved"
        and (
            a.client_authorization in ("pending", "incomplete", "rejected")
            or a.final_authorization in ("not_authorized", "rejected")
            or (source_text and has_pending_approval_language(source_text))
        )
    )
    if a.is_contradictory or flags.contradictory_approval or conflicts_with_pending:
        flags.contradictory_approval = True
        if not any(i.code == "contradictory_approval_status" for i in issues):
            issues.append(
                ValidationIssue(
                    "contradictory_approval_status",
                    "approval_status",
                    "Document contains contradictory approval statements; client authorization is unclear.",
                )
            )
        new_value = "Pending Approval" if value == "Approved" else value
        return new_value, clamp_confidence(min(confidence, CONFLICT_CONFIDENCE_CAP))

    # Client approved while internal/technical/financial review is incomplete or rejected.
    if a.client_authorization == "approved" and (internal_incomplete or internal_rejected):
        issues.append(
            ValidationIssue(
                "incomplete_internal_approval",
                "approval_status",
                "Client authorization is granted while required internal/technical/financial review is incomplete or rejected.",
            )
        )
        return "Pending Approval", clamp_confidence(min(confidence, INCOMPLETE_INTERNAL_APPROVAL_CAP))

    # Conditional approval (Case E) — approval granted subject to unsatisfied conditions/docs.
    # Distinguish this from an unapproved request simply awaiting client signature.
    clearly_unapproved_pending = (
        a.client_authorization == "pending" and a.final_authorization == "not_authorized"
    )
    if (
        a.client_authorization == "conditional"
        or a.final_authorization == "conditional"
        or (a.has_conditions and not clearly_unapproved_pending)
    ):
        issues.append(
            ValidationIssue(
                "conditional_approval",
                "approval_status",
                "Approval is conditional on unsatisfied requirements or outstanding documentation.",
            )
        )
        return "Pending Approval", clamp_confidence(min(confidence, CONDITIONAL_APPROVAL_CAP))

    # "Approved" without explicit client/owner authorization should never carry 1.0 confidence.
    if value == "Approved":
        if a.client_authorization == "approved":
            return value, clamp_confidence(confidence)
        if internal_approved and a.client_authorization == "unknown":
            issues.append(
                ValidationIssue(
                    "approval_authority_unclear",
                    "approval_status",
                    "Only internal or PM approval is evidenced; client/owner authorization is not established.",
                )
            )
            return "Pending Approval", clamp_confidence(min(confidence, UNCLEAR_AUTHORITY_APPROVAL_CAP))
        # Generic approval label without explicit client/owner authorization evidence.
        return value, clamp_confidence(min(confidence, GENERIC_APPROVED_CONFIDENCE_CAP))

    return value, clamp_confidence(confidence)


def validate_extraction(
    extraction: InternalExtraction,
    *,
    source_text: str = "",
    confidence_threshold: float = 0.80,
    max_abs_amount: float = 100_000_000.0,
    max_abs_schedule_days: int = 730,
    require_evidence: bool = True,
) -> ExtractionResult:
    """Validate extracted fields independently and deterministically set needs_review.

    max_abs_amount and max_abs_schedule_days are configurable application safeguards,
    not universal construction-industry standards.
    """
    issues: list[ValidationIssue] = []
    flags = (
        detect_document_conflicts(source_text, extraction.flags)
        if source_text
        else DocumentConflictFlags(
            ambiguous_amount=extraction.flags.ambiguous_amount,
            conflicting_schedule=extraction.flags.conflicting_schedule,
            ambiguous_date=extraction.flags.ambiguous_date,
            contradictory_approval=extraction.flags.contradictory_approval,
            notes=list(extraction.flags.notes),
        )
    )

    output_fields: dict[str, dict[str, Any]] = {}

    for field_name in FIELD_NAMES:
        candidate = extraction.fields[field_name]
        validator_fn = _FIELD_VALIDATORS.get(field_name, _validate_string)
        value, error_code = validator_fn(candidate.value)

        if error_code is not None:
            issues.append(ValidationIssue(error_code, field_name, f"Invalid value for {field_name!r}: {error_code}."))
            value = None

        # Check evidence for impossible calendar dates even if the LLM already returned null.
        if field_name == "date" and value is None and candidate.evidence:
            ev_date = re.sub(r"^(?:document\s+|issued\s+|change\s+order\s+)?date\s*[:\-]\s*", "", candidate.evidence.strip(), flags=re.IGNORECASE)
            _, ev_err = normalize_date_value(ev_date)
            if ev_err == "impossible_date":
                flags.ambiguous_date = False
                if not any(i.code == "impossible_date" for i in issues):
                    issues.append(ValidationIssue("impossible_date", "date", f"Invalid calendar date in document: {ev_date!r}."))

        # Never keep a guessed date when the field's own evidence is an ambiguous slash date.
        if field_name == "date" and value is not None and has_ambiguous_slash_date(candidate.evidence):
            flags.ambiguous_date = True
            value = None

        confidence = adjust_field_confidence(
            field_name=field_name,
            value=value,
            raw_confidence=candidate.confidence,
            evidence=candidate.evidence,
            source_text=source_text,
            flags=flags,
            issues=issues,
            require_evidence=require_evidence,
        )

        if field_name == "approval_status":
            value, confidence = _resolve_approval(
                value,
                confidence,
                extraction.approval_assessment,
                candidate.evidence,
                source_text,
                flags,
                issues,
            )

        if field_name == "amount" and value is not None and abs(value) > max_abs_amount:
            issues.append(
                ValidationIssue(
                    "amount_exceeds_safeguard",
                    "amount",
                    f"Amount {value} exceeds configured application safeguard |amount| <= {max_abs_amount}.",
                )
            )
        if field_name == "schedule_impact_days" and value is not None and abs(value) > max_abs_schedule_days:
            issues.append(
                ValidationIssue(
                    "schedule_exceeds_safeguard",
                    "schedule_impact_days",
                    f"Schedule impact {value} days exceeds configured application safeguard |days| <= {max_abs_schedule_days}.",
                )
            )

        output_fields[field_name] = {"value": value, "confidence": confidence}

    if source_text:
        breakdown_issues = check_cost_breakdown_consistency(source_text)
        if breakdown_issues:
            issues.extend(breakdown_issues)
            flags.ambiguous_amount = True
            if output_fields["amount"]["value"] is not None:
                output_fields["amount"]["confidence"] = clamp_confidence(
                    min(output_fields["amount"]["confidence"], CONFLICT_CONFIDENCE_CAP)
                )

    existing_codes = {issue.code for issue in issues}
    for flag_attr, code, field_name, message in _FLAG_ISSUES:
        if getattr(flags, flag_attr) and code not in existing_codes:
            issues.append(ValidationIssue(code, field_name, message))

    fields_with_issues = {issue.field_name for issue in issues if issue.field_name is not None}
    for field_name in FIELD_NAMES:
        field_obj = output_fields[field_name]
        if field_obj["value"] is None:
            if field_name not in fields_with_issues:
                issues.append(ValidationIssue("missing_field", field_name, f"Required field {field_name!r} is missing (null)."))
        elif field_obj["confidence"] < confidence_threshold:
            issues.append(
                ValidationIssue(
                    "low_confidence",
                    field_name,
                    f"Field {field_name!r} confidence {field_obj['confidence']:.2f} is below threshold {confidence_threshold:.2f}.",
                )
            )

    payload: dict[str, Any] = {
        **output_fields,
        "needs_review": any(issue.triggers_review for issue in issues),
    }
    return ExtractionResult(output=ChangeOrderOutput.model_validate(payload), issues=issues)
