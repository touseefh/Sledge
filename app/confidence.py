"""Confidence adjustment, evidence grounding, and conflict detection.

Scores combine LLM estimates with deterministic checks. They are heuristic
estimates, not statistically calibrated probabilities.
"""

from __future__ import annotations

import re

from app.models import DocumentConflictFlags, ValidationIssue

_WHITESPACE_RE = re.compile(r"\s+")
_CURRENCY_RE = re.compile(r"\$\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)")
_DAYS_MENTION_RE = re.compile(r"\b(\d+)\s+(?:(?:working|business|calendar)\s+)?days?\b", re.IGNORECASE)
_SLASH_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")

_CONFLICT_AMOUNT_HINTS = (
    "previous estimate",
    "revised change order amount",
    "confirm final amount",
    "initial estimate",
    "preliminary estimate",
    "conflicting amount",
    "conflicting net",
    "conflicting summary",
    "reconciliation pending",
    "does not match",
    "do not account for the stated total",
    "cost not provided",
    "pricing pending",
    "pending vendor quote",
    "to be confirmed",
    "tbd",
)
_INCOMPLETE_COST_RE = re.compile(
    r"(?:cost\s+not\s+provided|pricing\s+pending|pending\s+vendor\s+quote|quote\s+pending|cost\s+tbd)",
    re.IGNORECASE,
)
_BREAKDOWN_ITEM_RE = re.compile(
    r"^\s*\d+\.\s+([^\n]+?)(?:[:\-]\s*|\n\s*)"
    r"((?:-\s*|credit\s+of\s+)?\$\s*[0-9][0-9,]*(?:\.[0-9]{1,2})?|"
    r"[^\n]*(?:cost\s+not\s+provided|pricing\s+pending|pending\s+vendor\s+quote|quote\s+pending|\btbd\b)[^\n]*)",
    re.IGNORECASE | re.MULTILINE,
)
_STATED_TOTAL_RE = re.compile(
    r"(?:stated\s+total\s+(?:change\s+order\s+)?amount|net\s+adjustment\s+for\s+this\s+change\s+order|"
    r"net\s+amount\s+requested\s+under\s+this\s+change\s+order|total\s+change\s+order\s+amount|"
    r"total\s+contract\s+adjustment)\s*[:\-]?\s*\n?\s*"
    r"(?:(increase|decrease|credit|deduction)\s*(?:of\s*)?)?"
    r"(-\s*)?\$\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)",
    re.IGNORECASE,
)
_EXPLICIT_NET_ADJUSTMENT_RE = re.compile(
    r"(?:total\s+contract\s+adjustment|net\s+(?:change|adjustment)|"
    r"final\s+(?:approved\s+)?(?:change\s+order\s+)?amount)\s*[:\-]\s*"
    r"(?:increase|decrease|credit|deduction|addition)?\s*(?:of\s*)?\$\s*[0-9]",
    re.IGNORECASE,
)
_PENDING_APPROVAL_HINTS = (
    "submitted for approval",
    "pending approval",
    "not yet been received",
    "not yet received",
    "not yet approved",
    "not yet been signed",
    "not yet signed",
    "awaiting approval",
    "awaiting signature",
    "client authorization: pending",
    "work cannot begin until written",
    "under review",
    "final approval has not",
)
_SCHEDULE_CONFLICT_HINTS = (
    "initially estimated",
    "latest site discussion",
    "may require",
    "revised estimate",
    "confirm final",
    "schedule conflict",
)

_CONFLICT_FLAG_BY_FIELD: dict[str, str] = {
    "amount": "ambiguous_amount",
    "schedule_impact_days": "conflicting_schedule",
    "date": "ambiguous_date",
    "approval_status": "contradictory_approval",
}

UNGROUNDED_EVIDENCE_CAP = 0.65
CONFLICT_CONFIDENCE_CAP = 0.45
MISSING_EVIDENCE_CAP = 0.78
WITHDRAWN_OR_EXPIRED_APPROVAL_CAP = 0.50
INCOMPLETE_INTERNAL_APPROVAL_CAP = 0.55
CONDITIONAL_APPROVAL_CAP = 0.65
UNCLEAR_AUTHORITY_APPROVAL_CAP = 0.70
GENERIC_APPROVED_CONFIDENCE_CAP = 0.85


def _normalize(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


def clamp_confidence(score: float) -> float:
    return round(max(0.0, min(1.0, score)), 2)


def has_ambiguous_slash_date(text: str | None) -> bool:
    """Return True if text contains a numeric slash date where both day and month <= 12 and differ.

    Explicit format labels (MM/DD/YYYY or DD/MM/YYYY) disambiguate the date.
    """
    if not text:
        return False
    lower = text.lower()
    if "mm/dd/yyyy" in lower or "dd/mm/yyyy" in lower:
        return False
    for match in _SLASH_DATE_RE.finditer(text):
        first, second = int(match.group(1)), int(match.group(2))
        if 1 <= first <= 12 and 1 <= second <= 12 and first != second:
            return True
    return False


def is_evidence_grounded(evidence: str | None, source_text: str) -> bool:
    """Verify evidence appears verbatim in source_text.

    Multi-line quotes (e.g. table rows where numeric columns sit between items)
    pass when every non-empty line appears verbatim in source order.
    """
    if not evidence or not source_text:
        return False
    norm_source = _normalize(source_text)
    norm_evidence = _normalize(evidence)
    if norm_evidence and norm_evidence in norm_source:
        return True
    trimmed = norm_evidence.strip("\"'.,;:")
    if trimmed and trimmed in norm_source:
        return True

    lines = [
        _normalize(line).strip("\"'.,;:")
        for line in evidence.splitlines()
        if _normalize(line).strip("\"'.,;:")
    ]
    if len(lines) < 2:
        return False

    cursor = 0
    for line in lines:
        pos = norm_source.find(line, cursor)
        if pos == -1:
            return False
        cursor = pos + len(line)
    return True


def is_value_supported_in_text(field_name: str, value: object, source_text: str) -> bool:
    """Check literal grounding for contract/CO identifiers, amounts, and schedule days."""
    if value is None or not source_text:
        return False
    norm_source = _normalize(source_text)

    if field_name in ("contract_number", "change_order_number") and isinstance(value, str):
        return _normalize(value) in norm_source

    if field_name == "amount" and isinstance(value, (int, float)) and not isinstance(value, bool):
        abs_val = abs(float(value))
        if abs_val == 0.0:
            return any(hint in norm_source for hint in ("no financial", "no cost", "no change to the contract", "$0", "zero"))
        source_numbers = {float(m.group(1).replace(",", "")) for m in _CURRENCY_RE.finditer(source_text)}
        return any(abs(num - abs_val) < 0.01 for num in source_numbers)

    if field_name == "schedule_impact_days" and isinstance(value, int) and not isinstance(value, bool):
        if value == 0:
            return "no change" in norm_source or "0 day" in norm_source
        return abs(value) in {int(m.group(1)) for m in _DAYS_MENTION_RE.finditer(source_text)}

    return True


def detect_document_conflicts(source_text: str, existing: DocumentConflictFlags) -> DocumentConflictFlags:
    """Merge LLM-reported conflict flags with deterministic source-text checks."""
    lower = source_text.lower()
    currency_values = {float(m.group(1).replace(",", "")) for m in _CURRENCY_RE.finditer(source_text)}
    day_values = {int(m.group(1)) for m in _DAYS_MENTION_RE.finditer(source_text)}

    return DocumentConflictFlags(
        ambiguous_amount=existing.ambiguous_amount or (
            len(currency_values) >= 2
            and any(hint in lower for hint in _CONFLICT_AMOUNT_HINTS)
            and not _EXPLICIT_NET_ADJUSTMENT_RE.search(source_text)
        ),
        conflicting_schedule=existing.conflicting_schedule or (
            len(day_values) >= 2 and any(hint in lower for hint in _SCHEDULE_CONFLICT_HINTS)
        ),
        ambiguous_date=existing.ambiguous_date or has_ambiguous_slash_date(source_text),
        contradictory_approval=existing.contradictory_approval,
        notes=list(existing.notes),
    )


def check_cost_breakdown_consistency(source_text: str) -> list[ValidationIssue]:
    """Detect incomplete itemized pricing and arithmetic mismatches against a stated total."""
    if not source_text:
        return []
    issues: list[ValidationIssue] = []
    priced_items: list[float] = []
    unpriced_items: list[str] = []

    for match in _BREAKDOWN_ITEM_RE.finditer(source_text):
        label = match.group(1).strip()
        amount_text = match.group(2).strip()
        money = _CURRENCY_RE.search(amount_text)
        if money:
            value = float(money.group(1).replace(",", ""))
            lower_amt = amount_text.lower()
            if lower_amt.startswith("-") or "credit" in lower_amt:
                value = -value
            priced_items.append(value)
        elif _INCOMPLETE_COST_RE.search(amount_text) or "tbd" in amount_text.lower():
            unpriced_items.append(label)

    if unpriced_items:
        issues.append(
            ValidationIssue(
                "incomplete_cost_breakdown",
                "amount",
                f"Cost breakdown is incomplete; pricing missing for: {', '.join(unpriced_items)}.",
            )
        )
    elif _INCOMPLETE_COST_RE.search(source_text):
        issues.append(
            ValidationIssue(
                "incomplete_cost_breakdown",
                "amount",
                "Document indicates incomplete cost information (missing/pending pricing).",
            )
        )

    if len(priced_items) >= 2:
        total_match = _STATED_TOTAL_RE.search(source_text)
        if total_match:
            sign_word = (total_match.group(1) or "").lower()
            minus_sign = bool(total_match.group(2))
            stated = float(total_match.group(3).replace(",", ""))
            if minus_sign or sign_word in ("decrease", "credit", "deduction"):
                stated = -stated
            item_sum = round(sum(priced_items), 2)
            diff = round(stated - item_sum, 2)
            if abs(diff) >= 0.01:
                issues.append(
                    ValidationIssue(
                        "financial_inconsistency",
                        "amount",
                        f"Stated total ${stated:,.2f} does not match itemized breakdown sum "
                        f"${item_sum:,.2f} (difference: ${abs(diff):,.2f}).",
                    )
                )

    return issues


def has_pending_approval_language(source_text: str) -> bool:
    lower = source_text.lower()
    return any(hint in lower for hint in _PENDING_APPROVAL_HINTS)


def adjust_field_confidence(
    *,
    field_name: str,
    value: object,
    raw_confidence: float | None,
    evidence: str | None,
    source_text: str,
    flags: DocumentConflictFlags,
    issues: list[ValidationIssue],
    require_evidence: bool = True,
) -> float:
    """Adjust a field's confidence score using evidence grounding and conflict flags."""
    if value is None:
        return 0.0

    if raw_confidence is None:
        issues.append(ValidationIssue("invalid_or_missing_confidence", field_name, f"Field {field_name!r} had a missing or invalid confidence score."))
        return 0.50

    if not (0.0 <= raw_confidence <= 1.0):
        issues.append(ValidationIssue("confidence_out_of_range", field_name, f"Field {field_name!r} confidence {raw_confidence} is outside [0.0, 1.0]."))
        return clamp_confidence(min(raw_confidence, 0.50))

    score = float(raw_confidence)

    if source_text:
        if evidence:
            if not is_evidence_grounded(evidence, source_text):
                score = min(score, UNGROUNDED_EVIDENCE_CAP)
                issues.append(ValidationIssue("ungrounded_evidence", field_name, f"Evidence quote for {field_name!r} was not found verbatim in document."))
        elif require_evidence:
            score = min(score, MISSING_EVIDENCE_CAP)

        if not is_value_supported_in_text(field_name, value, source_text):
            score = min(score, UNGROUNDED_EVIDENCE_CAP)
            issues.append(ValidationIssue("value_not_grounded", field_name, f"Extracted value for {field_name!r} could not be directly grounded in source text."))

    flag_attr = _CONFLICT_FLAG_BY_FIELD.get(field_name)
    if flag_attr and getattr(flags, flag_attr):
        score = min(score, CONFLICT_CONFIDENCE_CAP)

    return clamp_confidence(score)
