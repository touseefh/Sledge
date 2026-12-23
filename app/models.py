"""Pydantic models for internal extraction state and the published JSON contract."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

FIELD_NAMES: tuple[str, ...] = (
    "project_name",
    "contract_number",
    "change_order_number",
    "date",
    "requested_by",
    "description",
    "amount",
    "schedule_impact_days",
    "approval_status",
)


class _StrictFieldBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confidence: float

    @field_validator("confidence", mode="before")
    @classmethod
    def _check_confidence(cls, v: Any) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("confidence must be a finite number between 0.0 and 1.0")
        numeric = float(v)
        if not math.isfinite(numeric) or not (0.0 <= numeric <= 1.0):
            raise ValueError("confidence must be between 0.0 and 1.0")
        return numeric


class StringField(_StrictFieldBase):
    value: str | None

    @field_validator("value", mode="before")
    @classmethod
    def _check_string(cls, v: Any) -> str | None:
        if v is not None and not isinstance(v, str):
            raise ValueError("value must be a string or null")
        return v


class DateField(_StrictFieldBase):
    value: str | None

    @field_validator("value", mode="before")
    @classmethod
    def _check_date(cls, v: Any) -> str | None:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("date value must be an ISO 8601 string or null")
        try:
            parsed = dt.date.fromisoformat(v)
        except ValueError as exc:
            raise ValueError(f"date value must be a valid YYYY-MM-DD date, got {v!r}") from exc
        if parsed.isoformat() != v:
            raise ValueError(f"date value must use strict YYYY-MM-DD format, got {v!r}")
        return v


class AmountField(_StrictFieldBase):
    value: float | None

    @field_validator("value", mode="before")
    @classmethod
    def _check_amount(cls, v: Any) -> float | None:
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("amount value must be a finite number (not boolean) or null")
        numeric = float(v)
        if not math.isfinite(numeric):
            raise ValueError("amount value must be finite")
        return numeric


class ScheduleImpactField(_StrictFieldBase):
    value: int | None

    @field_validator("value", mode="before")
    @classmethod
    def _check_schedule(cls, v: Any) -> int | None:
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("schedule_impact_days value must be an integer (not boolean) or null")
        return v


class ChangeOrderOutput(BaseModel):
    """Published JSON output contract for a single change-order document."""

    model_config = ConfigDict(extra="forbid")

    project_name: StringField
    contract_number: StringField
    change_order_number: StringField
    date: DateField
    requested_by: StringField
    description: StringField
    amount: AmountField
    schedule_impact_days: ScheduleImpactField
    approval_status: StringField
    needs_review: bool

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def build_review_required_output() -> ChangeOrderOutput:
    """Return a valid all-null output flagged for human review."""
    payload: dict[str, Any] = {name: {"value": None, "confidence": 0.0} for name in FIELD_NAMES}
    payload["needs_review"] = True
    return ChangeOrderOutput.model_validate(payload)


@dataclass
class RawFieldCandidate:
    value: Any = None
    confidence: float | None = None
    evidence: str | None = None


@dataclass
class DocumentConflictFlags:
    ambiguous_amount: bool = False
    conflicting_schedule: bool = False
    ambiguous_date: bool = False
    contradictory_approval: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class ApprovalAssessment:
    """Internal breakdown of approval authorities and state transitions (not exported)."""

    internal_approval: str = "unknown"
    technical_approval: str = "unknown"
    financial_approval: str = "unknown"
    project_manager_approval: str = "unknown"
    client_authorization: str = "unknown"
    final_authorization: str = "unknown"
    has_conditions: bool = False
    is_contradictory: bool = False
    is_withdrawn: bool = False
    is_expired_or_superseded: bool = False
    supporting_evidence: list[str] = field(default_factory=list)


@dataclass
class InternalExtraction:
    fields: dict[str, RawFieldCandidate]
    flags: DocumentConflictFlags = field(default_factory=DocumentConflictFlags)
    approval_assessment: ApprovalAssessment | None = None


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    field_name: str | None
    message: str
    triggers_review: bool = True


@dataclass
class ExtractionResult:
    output: ChangeOrderOutput
    issues: list[ValidationIssue] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
