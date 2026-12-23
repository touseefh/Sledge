"""Tests against the published Draft 2020-12 JSON Schema."""

from __future__ import annotations

import copy
from typing import Any

import jsonschema
import pytest
from jsonschema import Draft202012Validator, FormatChecker


def _valid_output() -> dict[str, Any]:
    return {
        "project_name": {"value": "ABC Commercial Office Building", "confidence": 0.99},
        "contract_number": {"value": "CT-2026-001", "confidence": 0.98},
        "change_order_number": {"value": "CO-007", "confidence": 0.99},
        "date": {"value": "2026-12-10", "confidence": 0.99},
        "requested_by": {"value": "John Smith, Project Manager", "confidence": 0.97},
        "description": {"value": "Additional electrical work on 3rd floor.", "confidence": 0.97},
        "amount": {"value": 15000.0, "confidence": 0.98},
        "schedule_impact_days": {"value": 5, "confidence": 0.98},
        "approval_status": {"value": "Pending Approval", "confidence": 0.99},
        "needs_review": False,
    }


def _validator(schema: dict[str, Any]) -> Draft202012Validator:
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def test_valid_output_and_null_fields_pass_schema(schema: dict[str, Any]) -> None:
    validator = _validator(schema)
    validator.validate(_valid_output())

    all_null = {
        key: (True if key == "needs_review" else {"value": None, "confidence": 0.0})
        for key in _valid_output()
    }
    validator.validate(all_null)


def test_missing_top_level_field_fails(schema: dict[str, Any]) -> None:
    validator = _validator(schema)
    bad = _valid_output()
    del bad["contract_number"]
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(bad)


def test_unexpected_top_level_and_nested_properties_fail(schema: dict[str, Any]) -> None:
    validator = _validator(schema)

    bad_top = _valid_output()
    bad_top["extra_field"] = "unexpected"
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(bad_top)

    bad_nested = _valid_output()
    bad_nested["project_name"]["evidence"] = "should not be exposed"
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(bad_nested)


@pytest.mark.parametrize("bad_conf", [-0.01, 1.01, "0.9", None, True])
def test_invalid_confidence_values_fail(schema: dict[str, Any], bad_conf: Any) -> None:
    validator = _validator(schema)
    bad = copy.deepcopy(_valid_output())
    bad["amount"]["confidence"] = bad_conf
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(bad)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("project_name", 123),
        ("date", "12/10/2026"),
        ("date", "2026-02-30"),
        ("amount", "$15,000"),
        ("amount", True),
        ("schedule_impact_days", 5.5),
        ("schedule_impact_days", False),
        ("approval_status", 1),
    ],
)
def test_incorrect_field_value_types_fail(
    schema: dict[str, Any], field: str, bad_value: Any
) -> None:
    validator = _validator(schema)
    bad = copy.deepcopy(_valid_output())
    bad[field]["value"] = bad_value
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(bad)
