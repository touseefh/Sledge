"""Deterministic unit tests for authority-aware approval reasoning (Cases A–G)."""

from __future__ import annotations

import json

from app.config import AppConfig
from app.extractor import extract_from_text
from app.models import ApprovalAssessment, DocumentConflictFlags, InternalExtraction, RawFieldCandidate
from app.validator import validate_extraction
from tests.conftest import StubLLMClient


def _base_extraction(
    approval_value: str | None,
    approval_conf: float,
    approval_evidence: str | None,
    assessment: ApprovalAssessment | None = None,
    *,
    contradictory: bool = False,
) -> InternalExtraction:
    return InternalExtraction(
        fields={
            "project_name": RawFieldCandidate("Alpha Tower", 0.99, "Project: Alpha Tower"),
            "contract_number": RawFieldCandidate("C-100", 0.98, "Contract: C-100"),
            "change_order_number": RawFieldCandidate("CO-001", 0.99, "CO: CO-001"),
            "date": RawFieldCandidate("2026-10-10", 0.99, "Date: 2026-10-10"),
            "requested_by": RawFieldCandidate("Jane Doe", 0.97, "Requested By: Jane Doe"),
            "description": RawFieldCandidate("Add conduit on floor 2.", 0.96, "Add conduit on floor 2"),
            "amount": RawFieldCandidate(12500.0, 0.98, "Increase of $12,500"),
            "schedule_impact_days": RawFieldCandidate(4, 0.97, "Extend by 4 days"),
            "approval_status": RawFieldCandidate(approval_value, approval_conf, approval_evidence),
        },
        flags=DocumentConflictFlags(contradictory_approval=contradictory),
        approval_assessment=assessment,
    )


_BASE_TEXT = (
    "Project: Alpha Tower\nContract: C-100\nCO: CO-001\nDate: 2026-10-10\n"
    "Requested By: Jane Doe\nAdd conduit on floor 2.\n"
    "Increase of $12,500\nExtend by 4 days\n"
)


def test_case_a_fully_approved_high_confidence_no_review() -> None:
    text = _BASE_TEXT + "Technical Review: Approved\nFinancial Review: Approved\nClient Authorization: Granted by Owner\nFinal Status: Approved to proceed."
    assessment = ApprovalAssessment(
        technical_approval="approved",
        financial_approval="approved",
        client_authorization="approved",
        final_authorization="authorized",
        supporting_evidence=["Technical Review: Approved", "Client Authorization: Granted by Owner"],
    )
    res = validate_extraction(
        _base_extraction("Approved", 0.98, "Client Authorization: Granted by Owner", assessment),
        source_text=text,
    )
    assert res.output.approval_status.value == "Approved"
    assert res.output.approval_status.confidence == 0.98
    assert res.output.needs_review is False


def test_case_c_internal_only_approved_with_unknown_client_caps_and_reviews() -> None:
    text = _BASE_TEXT + "Project Manager Approval: Approved\nNo client authorization section."
    assessment = ApprovalAssessment(
        project_manager_approval="approved",
        client_authorization="unknown",
        final_authorization="unknown",
    )
    res = validate_extraction(
        _base_extraction("Approved", 0.99, "Project Manager Approval: Approved", assessment),
        source_text=text,
    )
    assert res.output.approval_status.value == "Pending Approval"
    assert res.output.approval_status.confidence <= 0.70
    assert res.output.needs_review is True
    assert any(i.code == "approval_authority_unclear" for i in res.issues)


def test_case_client_approved_but_internal_review_incomplete_triggers_review() -> None:
    text = _BASE_TEXT + "Client Authorization: Signed and Approved\nEngineering Review: Incomplete"
    assessment = ApprovalAssessment(
        technical_approval="incomplete",
        client_authorization="approved",
        final_authorization="unknown",
    )
    res = validate_extraction(
        _base_extraction("Approved", 0.95, "Client Authorization: Signed and Approved", assessment),
        source_text=text,
    )
    assert res.output.approval_status.value == "Pending Approval"
    assert res.output.approval_status.confidence <= 0.55
    assert res.output.needs_review is True
    assert any(i.code == "incomplete_internal_approval" for i in res.issues)


def test_case_d_rejected_clear_no_review() -> None:
    text = _BASE_TEXT + "Client Decision: Rejected by Owner Representative."
    assessment = ApprovalAssessment(
        client_authorization="rejected",
        final_authorization="rejected",
    )
    res = validate_extraction(
        _base_extraction("Rejected", 0.97, "Client Decision: Rejected by Owner Representative", assessment),
        source_text=text,
    )
    assert res.output.approval_status.value == "Rejected"
    assert res.output.approval_status.confidence == 0.97
    assert res.output.needs_review is False


def test_case_e_conditional_approval_downgraded_and_reviewed() -> None:
    text = _BASE_TEXT + "Approved subject to receipt of revised insurance certificate."
    assessment = ApprovalAssessment(
        client_authorization="conditional",
        final_authorization="conditional",
        has_conditions=True,
    )
    res = validate_extraction(
        _base_extraction("Approved", 0.90, "Approved subject to receipt of revised insurance certificate", assessment),
        source_text=text,
    )
    assert res.output.approval_status.value == "Pending Approval"
    assert res.output.approval_status.confidence <= 0.65
    assert res.output.needs_review is True
    assert any(i.code == "conditional_approval" for i in res.issues)


def test_case_f_contradictory_approval_conservative_and_reviewed() -> None:
    text = _BASE_TEXT + "Approval Status: Approved\nClient Authorization: Pending — owner signature has not yet been received."
    assessment = ApprovalAssessment(
        internal_approval="approved",
        client_authorization="pending",
        final_authorization="not_authorized",
        is_contradictory=True,
    )
    res = validate_extraction(
        _base_extraction("Approved", 0.95, "Approval Status: Approved", assessment, contradictory=True),
        source_text=text,
    )
    assert res.output.approval_status.value == "Pending Approval"
    assert res.output.approval_status.confidence <= 0.45
    assert res.output.needs_review is True
    assert any(i.code == "contradictory_approval_status" for i in res.issues)


def test_withdrawn_approval_never_stays_approved() -> None:
    text = _BASE_TEXT + "Initial Approval: Approved\nAddendum: Owner withdrew approval."
    assessment = ApprovalAssessment(
        client_authorization="withdrawn",
        final_authorization="withdrawn",
        is_withdrawn=True,
    )
    res = validate_extraction(
        _base_extraction("Approved", 0.90, "Owner withdrew approval", assessment),
        source_text=text,
    )
    assert res.output.approval_status.value == "Pending Approval"
    assert res.output.approval_status.confidence <= 0.50
    assert res.output.needs_review is True
    assert any(i.code == "approval_withdrawn" for i in res.issues)


def test_expired_or_superseded_approval_never_stays_approved() -> None:
    text = _BASE_TEXT + "Prior approval expired after 30 days without execution."
    assessment = ApprovalAssessment(
        client_authorization="expired",
        final_authorization="expired",
        is_expired_or_superseded=True,
    )
    res = validate_extraction(
        _base_extraction("Approved", 0.92, "Prior approval expired after 30 days", assessment),
        source_text=text,
    )
    assert res.output.approval_status.value == "Pending Approval"
    assert res.output.approval_status.confidence <= 0.50
    assert res.output.needs_review is True
    assert any(i.code == "approval_expired_or_superseded" for i in res.issues)


def test_generic_approved_keyword_never_retains_confidence_1_0() -> None:
    text = _BASE_TEXT + "Approval Status: Approved"
    res = validate_extraction(
        _base_extraction("Approved", 1.0, "Approval Status: Approved", None),
        source_text=text,
    )
    assert res.output.approval_status.value == "Approved"
    assert res.output.approval_status.confidence <= 0.85


def test_unapproved_pending_client_requesting_docs_does_not_false_flag_conditional() -> None:
    text = (
        _BASE_TEXT
        + "Engineering Review: Approved\nCost Verification: Approved\n"
        + "Client Approval: Not Yet Granted\n"
        + "The client has requested additional supporting documentation before signing.\n"
    )
    assessment = ApprovalAssessment(
        internal_approval="approved",
        technical_approval="approved",
        financial_approval="approved",
        client_authorization="pending",
        final_authorization="not_authorized",
        has_conditions=True,
    )
    res = validate_extraction(
        _base_extraction("Pending Approval", 0.98, "Client Approval: Not Yet Granted", assessment),
        source_text=text,
    )
    assert res.output.approval_status.value == "Pending Approval"
    assert res.output.approval_status.confidence == 0.98
    assert res.output.needs_review is False


def test_approval_assessment_is_parsed_but_never_leaks_to_output(test_config: AppConfig) -> None:
    envelope = json.dumps(
        {
            "fields": {
                "project_name": {"value": "Alpha Tower", "confidence": 0.99, "evidence": "Project: Alpha Tower"},
                "contract_number": {"value": "C-100", "confidence": 0.98, "evidence": "Contract: C-100"},
                "change_order_number": {"value": "CO-001", "confidence": 0.99, "evidence": "CO: CO-001"},
                "date": {"value": "2026-10-10", "confidence": 0.99, "evidence": "Date: 2026-10-10"},
                "requested_by": {"value": "Jane Doe", "confidence": 0.97, "evidence": "Requested By: Jane Doe"},
                "description": {"value": "Add conduit on floor 2.", "confidence": 0.96, "evidence": "Add conduit on floor 2"},
                "amount": {"value": 12500.0, "confidence": 0.98, "evidence": "Increase of $12,500"},
                "schedule_impact_days": {"value": 4, "confidence": 0.97, "evidence": "Extend by 4 days"},
                "approval_status": {"value": "Approved", "confidence": 0.98, "evidence": "Client Authorization: Granted"},
            },
            "approval_assessment": {
                "internal_approval": "approved",
                "technical_approval": "approved",
                "financial_approval": "approved",
                "project_manager_approval": "approved",
                "client_authorization": "approved",
                "final_authorization": "authorized",
                "has_conditions": False,
                "is_contradictory": False,
                "is_withdrawn": False,
                "is_expired_or_superseded": False,
                "supporting_evidence": ["Client Authorization: Granted"],
            },
            "flags": {},
        }
    )
    stub = StubLLMClient(envelope)
    res = extract_from_text(_BASE_TEXT + "Client Authorization: Granted", config=test_config, llm_client=stub)
    out = res.output.to_dict()
    assert "approval_assessment" not in out
    assert out["approval_status"] == {"value": "Approved", "confidence": 0.98}
    assert out["needs_review"] is False
