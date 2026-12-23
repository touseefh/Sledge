"""Tests for deterministic Pydantic, business, range, and cross-field validation."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from app.models import (
    AmountField,
    DateField,
    DocumentConflictFlags,
    FIELD_NAMES,
    InternalExtraction,
    RawFieldCandidate,
    ScheduleImpactField,
    StringField,
)
from app.validator import normalize_date_value, validate_extraction


def _valid_internal_extraction(**overrides: RawFieldCandidate) -> InternalExtraction:
    defaults = {
        "project_name": RawFieldCandidate("Alpha Tower", 0.99, "Project: Alpha Tower"),
        "contract_number": RawFieldCandidate("C-100", 0.98, "Contract: C-100"),
        "change_order_number": RawFieldCandidate("CO-001", 0.99, "CO: CO-001"),
        "date": RawFieldCandidate("2026-12-10", 0.99, "Date: 2026-12-10"),
        "requested_by": RawFieldCandidate("Jane Doe", 0.97, "Requested By: Jane Doe"),
        "description": RawFieldCandidate("Add conduit on floor 2.", 0.96, "Add conduit on floor 2"),
        "amount": RawFieldCandidate(12500.0, 0.98, "Additional cost of $12,500"),
        "schedule_impact_days": RawFieldCandidate(4, 0.97, "Extend by 4 days"),
        "approval_status": RawFieldCandidate("Approved", 0.99, "Approval Status: Approved"),
    }
    defaults.update(overrides)
    return InternalExtraction(fields=defaults, flags=DocumentConflictFlags())


_VALID_SOURCE = (
    "Project: Alpha Tower\nContract: C-100\nCO: CO-001\nDate: 2026-12-10\n"
    "Requested By: Jane Doe\nAdd conduit on floor 2.\n"
    "Additional cost of $12,500\nExtend by 4 days\nApproval Status: Approved\n"
)


def test_valid_extraction_passes_with_needs_review_false() -> None:
    result = validate_extraction(_valid_internal_extraction(), source_text=_VALID_SOURCE)
    assert result.output.needs_review is False
    assert result.issues == []


def test_invalid_confidence_rejected_by_pydantic_models() -> None:
    for bad in (-0.1, 1.01, float("nan"), float("inf"), True, "0.9"):
        with pytest.raises(ValidationError):
            StringField(value="ok", confidence=bad)  # type: ignore[arg-type]


def test_invalid_dates_rejected_by_pydantic_and_validator() -> None:
    with pytest.raises(ValidationError):
        DateField(value="2026-02-30", confidence=0.9)
    with pytest.raises(ValidationError):
        DateField(value="12/10/2026", confidence=0.9)

    extraction = _valid_internal_extraction(
        date=RawFieldCandidate("2026-02-30", 0.99, "Date: 2026-02-30")
    )
    result = validate_extraction(extraction, source_text=_VALID_SOURCE)
    assert result.output.date.value is None
    assert result.output.date.confidence == 0.0
    assert result.output.needs_review is True


def test_date_normalization_handles_unambiguous_and_rejects_ambiguous() -> None:
    assert normalize_date_value("December 10, 2026") == ("2026-12-10", None)
    assert normalize_date_value("2026-12-10") == ("2026-12-10", None)
    assert normalize_date_value("12/15/2026") == ("2026-12-15", None)
    assert normalize_date_value("20/05/2026") == ("2026-05-20", None)
    assert normalize_date_value("05/05/2026") == ("2026-05-05", None)
    assert normalize_date_value("12/10/2026") == (None, "ambiguous_date")
    assert normalize_date_value("2026-13-01") == (None, "impossible_date")


def test_boolean_and_non_finite_numeric_types_rejected() -> None:
    with pytest.raises(ValidationError):
        AmountField(value=True, confidence=0.9)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AmountField(value=math.inf, confidence=0.9)
    with pytest.raises(ValidationError):
        AmountField(value=math.nan, confidence=0.9)
    with pytest.raises(ValidationError):
        ScheduleImpactField(value=False, confidence=0.9)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ScheduleImpactField(value=3.5, confidence=0.9)  # type: ignore[arg-type]

    extraction = _valid_internal_extraction(
        amount=RawFieldCandidate(True, 0.99, "$12,500"),
        schedule_impact_days=RawFieldCandidate(False, 0.99, "4 days"),
    )
    result = validate_extraction(extraction, source_text=_VALID_SOURCE)
    assert result.output.amount.value is None
    assert result.output.amount.confidence == 0.0
    assert result.output.schedule_impact_days.value is None
    assert result.output.schedule_impact_days.confidence == 0.0
    assert result.output.needs_review is True


def test_invalid_numeric_strings_rejected_without_coercion() -> None:
    extraction = _valid_internal_extraction(
        amount=RawFieldCandidate("$12,500", 0.95, "Additional cost of $12,500"),
        schedule_impact_days=RawFieldCandidate("4 days", 0.95, "Extend by 4 days"),
    )
    result = validate_extraction(extraction, source_text=_VALID_SOURCE)
    assert result.output.amount.value is None
    assert result.output.schedule_impact_days.value is None
    assert result.output.needs_review is True


def test_missing_critical_field_is_null_and_triggers_review() -> None:
    extraction = _valid_internal_extraction(
        contract_number=RawFieldCandidate(None, 0.9, None)
    )
    result = validate_extraction(extraction, source_text=_VALID_SOURCE)
    assert result.output.contract_number.value is None
    assert result.output.contract_number.confidence == 0.0
    assert result.output.needs_review is True
    assert any(i.code == "missing_field" and i.field_name == "contract_number" for i in result.issues)


def test_low_confidence_triggers_review() -> None:
    extraction = _valid_internal_extraction(
        requested_by=RawFieldCandidate("Jane Doe", 0.79, "Requested By: Jane Doe")
    )
    result = validate_extraction(
        extraction, source_text=_VALID_SOURCE, confidence_threshold=0.80
    )
    assert result.output.needs_review is True
    assert any(i.code == "low_confidence" and i.field_name == "requested_by" for i in result.issues)


def test_conflict_flags_cap_confidence_and_trigger_review() -> None:
    extraction = _valid_internal_extraction()
    extraction.flags.ambiguous_amount = True
    extraction.flags.conflicting_schedule = True
    result = validate_extraction(extraction, source_text=_VALID_SOURCE)
    assert result.output.amount.confidence <= 0.45
    assert result.output.schedule_impact_days.confidence <= 0.45
    assert result.output.needs_review is True


def test_safeguard_thresholds_flag_without_altering_values() -> None:
    huge_source = _VALID_SOURCE.replace("$12,500", "$500,000,000").replace("4 days", "900 days")
    extraction = _valid_internal_extraction(
        amount=RawFieldCandidate(500_000_000.0, 0.99, "Additional cost of $500,000,000"),
        schedule_impact_days=RawFieldCandidate(900, 0.99, "Extend by 900 days"),
    )
    result = validate_extraction(
        extraction,
        source_text=huge_source,
        max_abs_amount=100_000_000.0,
        max_abs_schedule_days=730,
    )
    assert result.output.amount.value == 500_000_000.0
    assert result.output.schedule_impact_days.value == 900
    assert result.output.needs_review is True
    codes = {i.code for i in result.issues}
    assert "amount_exceeds_safeguard" in codes
    assert "schedule_exceeds_safeguard" in codes


def test_ungrounded_evidence_penalizes_confidence_and_triggers_review() -> None:
    extraction = _valid_internal_extraction(
        project_name=RawFieldCandidate(
            "Hallucinated Tower", 0.99, "Project: Hallucinated Tower"
        )
    )
    result = validate_extraction(extraction, source_text=_VALID_SOURCE)
    assert result.output.project_name.confidence < 0.80
    assert result.output.needs_review is True
    assert any(i.code == "ungrounded_evidence" for i in result.issues)


def test_all_nine_fields_always_present() -> None:
    result = validate_extraction(_valid_internal_extraction(), source_text=_VALID_SOURCE)
    payload = result.output.to_dict()
    assert set(payload.keys()) == set(FIELD_NAMES) | {"needs_review"}


def test_ambiguous_slash_date_evidence_clears_guessed_date_to_null() -> None:
    source = _VALID_SOURCE.replace("Date: 2026-12-10", "Date: 03/07/2026")
    extraction = _valid_internal_extraction(
        date=RawFieldCandidate("2026-03-07", 0.99, "Date: 03/07/2026")
    )
    result = validate_extraction(extraction, source_text=source)
    assert result.output.date.value is None
    assert result.output.date.confidence == 0.0
    assert result.output.needs_review is True
    assert any(i.code == "ambiguous_date" for i in result.issues)


def test_explicit_date_format_label_disambiguates_slash_date() -> None:
    source = _VALID_SOURCE.replace("Date: 2026-12-10", "Date (MM/DD/YYYY): 12/03/2026")
    extraction = _valid_internal_extraction(
        date=RawFieldCandidate("2026-12-03", 0.98, "Date (MM/DD/YYYY): 12/03/2026")
    )
    result = validate_extraction(extraction, source_text=source)
    assert result.output.date.value == "2026-12-03"
    assert result.output.date.confidence == 0.98
    assert result.output.needs_review is False


def test_written_day_first_and_unambiguous_slash_dates() -> None:
    assert normalize_date_value("3 December 2026") == ("2026-12-03", None)
    assert normalize_date_value("20 Aug 2026") == ("2026-08-20", None)
    assert normalize_date_value("12/03/2026") == (None, "ambiguous_date")
    assert normalize_date_value("29/02/2026") == (None, "impossible_date")


def test_multiline_table_evidence_stays_grounded_in_order() -> None:
    table_source = (
        "1. Additional laboratory ventilation\n$12,800.00\n\n"
        "2. Electrical distribution upgrades\n$9,450.00\n\n"
        "3. Fire detection system modifications\n$6,750.00\n"
    )
    evidence = (
        "1. Additional laboratory ventilation\n"
        "2. Electrical distribution upgrades\n"
        "3. Fire detection system modifications"
    )
    extraction = _valid_internal_extraction(
        description=RawFieldCandidate(
            "Laboratory ventilation, electrical upgrades, and fire detection modifications.",
            0.95,
            evidence,
        )
    )
    result = validate_extraction(extraction, source_text=_VALID_SOURCE + "\n" + table_source)
    assert result.output.description.confidence == 0.95
    assert not any(i.code == "ungrounded_evidence" and i.field_name == "description" for i in result.issues)


def test_multiline_evidence_rejects_out_of_order_or_hallucinated_line() -> None:
    table_source = "1. Lab ventilation\n$100\n2. Electrical upgrades\n$200\n"
    bad_order = _valid_internal_extraction(
        description=RawFieldCandidate("Scope", 0.95, "2. Electrical upgrades\n1. Lab ventilation")
    )
    res_order = validate_extraction(bad_order, source_text=_VALID_SOURCE + "\n" + table_source)
    assert res_order.output.description.confidence <= 0.65
    assert res_order.output.needs_review is True

    hallucinated = _valid_internal_extraction(
        description=RawFieldCandidate("Scope", 0.95, "1. Lab ventilation\n3. Invented roof work")
    )
    res_halluc = validate_extraction(hallucinated, source_text=_VALID_SOURCE + "\n" + table_source)
    assert res_halluc.output.description.confidence <= 0.65
    assert res_halluc.output.needs_review is True


@pytest.mark.parametrize(
    ("conf", "expected_review"),
    [(0.95, False), (0.80, False), (0.79, True), (0.50, True)],
)
def test_description_confidence_threshold_controls_needs_review(
    conf: float, expected_review: bool
) -> None:
    extraction = _valid_internal_extraction(
        description=RawFieldCandidate("Add conduit on floor 2.", conf, "Add conduit on floor 2")
    )
    result = validate_extraction(extraction, source_text=_VALID_SOURCE, confidence_threshold=0.80)
    assert result.output.description.confidence == conf
    assert result.output.needs_review is expected_review


def test_missing_or_blank_description_is_null_and_triggers_review() -> None:
    for blank in (None, "", "   "):
        extraction = _valid_internal_extraction(description=RawFieldCandidate(blank, 0.95, None))
        result = validate_extraction(extraction, source_text=_VALID_SOURCE)
        assert result.output.description.value is None
        assert result.output.description.confidence == 0.0
        assert result.output.needs_review is True


def test_deterministic_contradictory_approval_caught_even_with_approved_header() -> None:
    contradictory = (
        "Project: Alpha Tower\nContract: C-100\nCO: CO-001\nDate: 2026-12-10\n"
        "Requested By: Jane Doe\nAdd conduit on floor 2.\n"
        "Additional cost of $12,500\nExtend by 4 days\n"
        "Approval Status: Approved\n"
        "Client Authorization: Pending — owner signature has not yet been received.\n"
        "Work cannot begin until written client approval is received.\n"
    )
    result = validate_extraction(_valid_internal_extraction(), source_text=contradictory)
    assert result.output.approval_status.confidence <= 0.45
    assert result.output.needs_review is True
    assert any(i.code == "contradictory_approval_status" for i in result.issues)


def test_deterministic_reconciliation_conflict_flags_amount_even_if_llm_picks_one() -> None:
    source = (
        "Project: Alpha Tower\nContract: C-100\nCO: CO-001\nDate: 2026-12-10\n"
        "Requested By: Jane Doe\nAdd conduit on floor 2.\n"
        "Executive Summary Net: $12,500\nSubcontractor Table Net: $11,900\n"
        "Stated Revised Value: $100,000 (reconciliation pending — does not match)\n"
        "Extend by 4 days\nApproval Status: Approved\n"
    )
    result = validate_extraction(_valid_internal_extraction(), source_text=source)
    assert result.output.amount.confidence <= 0.45
    assert result.output.needs_review is True
    assert any(i.code == "ambiguous_amount" for i in result.issues)


def test_incomplete_breakdown_and_total_mismatch_detected_deterministically() -> None:
    source = (
        "Project: Alpha Tower\nContract: C-100\nCO: CO-001\nDate: 2026-12-10\n"
        "Requested By: Jane Doe\nAdd conduit on floor 2.\n"
        "1. Baffles: $14,200.00\n2. Framing: $8,500.00\n"
        "3. Grille relocation: Cost not provided (pricing pending vendor quote)\n"
        "Stated Total Change Order Amount: $29,400.00 increase\n"
        "Extend by 4 days\nApproval Status: Pending Approval\n"
    )
    extraction = _valid_internal_extraction(
        amount=RawFieldCandidate(None, 0.0, "Stated Total Change Order Amount: $29,400.00 increase"),
        approval_status=RawFieldCandidate("Pending Approval", 0.99, "Approval Status: Pending Approval"),
    )
    result = validate_extraction(extraction, source_text=source)
    codes = {i.code for i in result.issues}
    assert "incomplete_cost_breakdown" in codes
    assert "financial_inconsistency" in codes
    assert any("6,700.00" in i.message for i in result.issues if i.code == "financial_inconsistency")
    assert result.output.needs_review is True


def test_impossible_calendar_date_evidence_reports_impossible_not_ambiguous() -> None:
    source = _VALID_SOURCE.replace("Date: 2026-12-10", "Date: February 30, 2026")
    extraction = _valid_internal_extraction(
        date=RawFieldCandidate(None, 0.0, "Date: February 30, 2026")
    )
    extraction.flags.ambiguous_date = True
    result = validate_extraction(extraction, source_text=source)
    codes = {i.code for i in result.issues}
    assert "impossible_date" in codes
    assert "ambiguous_date" not in codes
    assert result.output.date.value is None
    assert result.output.needs_review is True


def test_matching_cost_breakdown_does_not_flag_inconsistency() -> None:
    source = (
        "Project: Alpha Tower\nContract: C-100\nCO: CO-001\nDate: 2026-12-10\n"
        "Requested By: Jane Doe\nAdd conduit on floor 2.\n"
        "1. Work A\n$18,750.00\n2. Work B\n$12,400.00\n3. Credit C\nCredit of $1,500.00\n"
        "Net amount requested under this change order\nINCREASE OF $29,650.00\n"
        "Extend by 4 days\nApproval Status: Pending Approval\n"
    )
    extraction = _valid_internal_extraction(
        amount=RawFieldCandidate(29650.0, 0.99, "INCREASE OF $29,650.00"),
        approval_status=RawFieldCandidate("Pending Approval", 0.99, "Approval Status: Pending Approval"),
    )
    result = validate_extraction(extraction, source_text=source)
    codes = {i.code for i in result.issues}
    assert "financial_inconsistency" not in codes
    assert "incomplete_cost_breakdown" not in codes


def test_missing_field_not_duplicated_when_specific_issue_exists() -> None:
    # 1. Ambiguous date -> ambiguous_date only (no duplicate missing_field on date)
    ambig_source = _VALID_SOURCE.replace("Date: 2026-12-10", "Date: 12/03/2026")
    ambig_res = validate_extraction(
        _valid_internal_extraction(date=RawFieldCandidate("2026-12-03", 0.99, "Date: 12/03/2026")),
        source_text=ambig_source,
    )
    date_issues = [i.code for i in ambig_res.issues if i.field_name == "date"]
    assert date_issues == ["ambiguous_date"]
    assert ambig_res.output.date.value is None
    assert ambig_res.output.date.confidence == 0.0
    assert ambig_res.output.needs_review is True

    # 2. Impossible date -> impossible_date only (no duplicate missing_field on date)
    imposs_source = _VALID_SOURCE.replace("Date: 2026-12-10", "Date: February 30, 2026")
    imposs_ext = _valid_internal_extraction(date=RawFieldCandidate(None, 0.0, "Date: February 30, 2026"))
    imposs_ext.flags.ambiguous_date = True
    imposs_res = validate_extraction(imposs_ext, source_text=imposs_source)
    assert [i.code for i in imposs_res.issues if i.field_name == "date"] == ["impossible_date"]
    assert imposs_res.output.needs_review is True

    # 3. Conflicting financial amounts -> ambiguous_amount only (no duplicate missing_field on amount)
    conflict_ext = _valid_internal_extraction(amount=RawFieldCandidate(None, 0.0, None))
    conflict_ext.flags.ambiguous_amount = True
    conflict_res = validate_extraction(conflict_ext, source_text=_VALID_SOURCE)
    assert [i.code for i in conflict_res.issues if i.field_name == "amount"] == ["ambiguous_amount"]
    assert conflict_res.output.needs_review is True

    # 4. Genuinely absent field -> still emits missing_field
    missing_res = validate_extraction(
        _valid_internal_extraction(contract_number=RawFieldCandidate(None, 0.0, None)),
        source_text=_VALID_SOURCE,
    )
    assert [i.code for i in missing_res.issues if i.field_name == "contract_number"] == ["missing_field"]
    assert missing_res.output.needs_review is True
