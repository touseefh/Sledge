"""Optional live Gemini integration test (skipped by default).

Run explicitly with:
    RUN_LIVE_TESTS=1 LLM_API_KEY=<your-key> pytest tests/test_integration_live.py -v
"""

from __future__ import annotations

import os

import jsonschema
import pytest

from app.extractor import extract_from_file

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1" or not os.getenv("LLM_API_KEY"),
    reason="Live Gemini test skipped unless RUN_LIVE_TESTS=1 and LLM_API_KEY are set.",
)


def test_live_sample_001_matches_contract(schema: dict) -> None:
    result = extract_from_file("samples/change_order_001.txt")
    payload = result.output.to_dict()
    jsonschema.validate(payload, schema)
    assert payload["change_order_number"]["value"] == "CO-007"
    assert payload["amount"]["value"] == 15000.0
    assert payload["schedule_impact_days"]["value"] == 5
    assert payload["approval_status"]["value"] == "Pending Approval"
