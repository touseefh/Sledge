"""Safe parsing and limited recovery for raw LLM JSON responses."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from app.exceptions import LLMResponseError
from app.models import (
    ApprovalAssessment,
    DocumentConflictFlags,
    FIELD_NAMES,
    InternalExtraction,
    RawFieldCandidate,
)

_APPROVAL_STATES: frozenset[str] = frozenset(
    {
        "approved",
        "pending",
        "incomplete",
        "rejected",
        "conditional",
        "withdrawn",
        "expired",
        "superseded",
        "not_applicable",
        "unknown",
    }
)
_FINAL_AUTH_STATES: frozenset[str] = frozenset(
    {
        "authorized",
        "not_authorized",
        "rejected",
        "conditional",
        "withdrawn",
        "expired",
        "superseded",
        "unknown",
    }
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)


def _strip_code_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    return match.group(1).strip() if match else stripped


def _extract_balanced_json_object(text: str) -> str | None:
    """Return the first balanced top-level JSON object substring, if present."""
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    for index, ch in enumerate(text[start:], start=start):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _load_json_dict(raw_text: str) -> dict[str, Any]:
    if not raw_text or not raw_text.strip():
        raise LLMResponseError("LLM returned an empty response.")

    cleaned = _strip_code_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        candidate = _extract_balanced_json_object(cleaned)
        if candidate is None:
            raise LLMResponseError("LLM response did not contain a valid JSON object.")
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise LLMResponseError(f"LLM response contained malformed JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise LLMResponseError(f"Expected a JSON object from LLM, got {type(parsed).__name__}.")
    return parsed


def _parse_confidence(raw_conf: Any) -> float | None:
    if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
        return None
    numeric = float(raw_conf)
    return numeric if math.isfinite(numeric) else None


def _parse_field_entry(entry: Any) -> RawFieldCandidate:
    if not isinstance(entry, dict):
        return RawFieldCandidate()
    evidence_raw = entry.get("evidence")
    evidence = evidence_raw.strip() if isinstance(evidence_raw, str) and evidence_raw.strip() else None
    return RawFieldCandidate(
        value=entry.get("value"),
        confidence=_parse_confidence(entry.get("confidence")),
        evidence=evidence,
    )


def _parse_flags(raw_flags: Any) -> DocumentConflictFlags:
    if not isinstance(raw_flags, dict):
        return DocumentConflictFlags()
    raw_notes = raw_flags.get("notes")
    notes = (
        [item.strip() for item in raw_notes if isinstance(item, str) and item.strip()]
        if isinstance(raw_notes, list)
        else []
    )
    return DocumentConflictFlags(
        ambiguous_amount=raw_flags.get("ambiguous_amount") is True,
        conflicting_schedule=raw_flags.get("conflicting_schedule") is True,
        ambiguous_date=raw_flags.get("ambiguous_date") is True,
        contradictory_approval=raw_flags.get("contradictory_approval") is True,
        notes=notes,
    )


def _parse_approval_state(value: Any, allowed: frozenset[str]) -> str:
    if isinstance(value, str):
        normalized = value.strip().lower().replace(" ", "_")
        if normalized in allowed:
            return normalized
    return "unknown"


def _parse_approval_assessment(raw: Any) -> ApprovalAssessment | None:
    if not isinstance(raw, dict):
        return None
    raw_evidence = raw.get("supporting_evidence")
    evidence = (
        [item.strip() for item in raw_evidence if isinstance(item, str) and item.strip()]
        if isinstance(raw_evidence, list)
        else []
    )
    return ApprovalAssessment(
        internal_approval=_parse_approval_state(raw.get("internal_approval"), _APPROVAL_STATES),
        technical_approval=_parse_approval_state(raw.get("technical_approval"), _APPROVAL_STATES),
        financial_approval=_parse_approval_state(raw.get("financial_approval"), _APPROVAL_STATES),
        project_manager_approval=_parse_approval_state(raw.get("project_manager_approval"), _APPROVAL_STATES),
        client_authorization=_parse_approval_state(raw.get("client_authorization"), _APPROVAL_STATES),
        final_authorization=_parse_approval_state(raw.get("final_authorization"), _FINAL_AUTH_STATES),
        has_conditions=raw.get("has_conditions") is True,
        is_contradictory=raw.get("is_contradictory") is True,
        is_withdrawn=raw.get("is_withdrawn") is True,
        is_expired_or_superseded=raw.get("is_expired_or_superseded") is True,
        supporting_evidence=evidence,
    )


def parse_llm_response(raw_text: str) -> InternalExtraction:
    """Parse either the internal {"fields": ..., "flags": ...} envelope or a flat 9-field object.

    Any LLM-supplied "needs_review" key is intentionally ignored.
    """
    payload = _load_json_dict(raw_text)
    if isinstance(payload.get("fields"), dict):
        raw_fields = payload["fields"]
    elif any(name in payload for name in FIELD_NAMES):
        raw_fields = payload
    else:
        raise LLMResponseError("LLM JSON object does not contain expected change-order fields.")

    fields = {
        name: _parse_field_entry(raw_fields[name]) if name in raw_fields else RawFieldCandidate()
        for name in FIELD_NAMES
    }
    return InternalExtraction(
        fields=fields,
        flags=_parse_flags(payload.get("flags")),
        approval_assessment=_parse_approval_assessment(payload.get("approval_assessment")),
    )
