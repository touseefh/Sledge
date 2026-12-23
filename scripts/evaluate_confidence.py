"""Evaluate extraction accuracy and confidence calibration against ground truth.

Metrics computed:
- Field-level correctness (exact match for structured fields; keyword coverage for description).
- Separate reporting for abstain/ambiguous fields where ground truth is null.
- Accuracy across confidence buckets (fixed equal-width bins).
- Brier score across non-missing predictions (probability estimate vs binary correctness).
- Expected Calibration Error (ECE) using equal-width bins in [0.0, 1.0].

Important limitation:
    The included dataset contains only 3 sample documents (27 total fields).
    These metrics demonstrate the evaluation methodology and MUST NOT be interpreted
    as statistically meaningful calibration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from app.models import FIELD_NAMES

DEFAULT_GROUND_TRUTH = Path("evaluation/ground_truth.json")
DEFAULT_NUM_BINS = 5


def _normalize_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


def is_field_correct(
    field_name: str,
    predicted: Any,
    expected: Any,
    *,
    description_keywords: list[str] | None = None,
) -> bool:
    """Compare a predicted field value against its labelled ground-truth value."""
    if expected is None:
        return predicted is None
    if predicted is None:
        return False

    if field_name == "amount":
        if isinstance(predicted, bool) or not isinstance(predicted, (int, float)):
            return False
        return abs(float(predicted) - float(expected)) < 0.01

    if field_name == "schedule_impact_days":
        if isinstance(predicted, bool) or not isinstance(predicted, int):
            return False
        return predicted == expected

    if field_name == "description" and description_keywords and isinstance(predicted, str):
        norm_pred = _normalize_text(predicted)
        matched = sum(1 for kw in description_keywords if kw.lower() in norm_pred)
        return matched >= max(1, len(description_keywords) - 1)

    if isinstance(predicted, str) and isinstance(expected, str):
        return _normalize_text(predicted) == _normalize_text(expected)

    return predicted == expected


def compute_brier_score(records: list[dict[str, Any]]) -> float | None:
    """Compute Brier score = mean((confidence - correctness)^2)."""
    if not records:
        return None
    total = sum((r["confidence"] - (1.0 if r["correct"] else 0.0)) ** 2 for r in records)
    return round(total / len(records), 4)


def compute_ece(records: list[dict[str, Any]], num_bins: int = DEFAULT_NUM_BINS) -> tuple[float | None, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) using equal-width bins over [0, 1]."""
    if not records:
        return None, []

    bins: list[dict[str, Any]] = []
    n_total = len(records)
    ece = 0.0

    for idx in range(num_bins):
        low = idx / num_bins
        high = (idx + 1) / num_bins
        if idx == num_bins - 1:
            members = [r for r in records if low <= r["confidence"] <= high]
        else:
            members = [r for r in records if low <= r["confidence"] < high]

        if not members:
            bins.append(
                {
                    "range": f"[{low:.2f}, {high:.2f}{']' if idx == num_bins - 1 else ')'}",
                    "count": 0,
                    "mean_confidence": None,
                    "accuracy": None,
                }
            )
            continue

        mean_conf = sum(r["confidence"] for r in members) / len(members)
        accuracy = sum(1 for r in members if r["correct"]) / len(members)
        ece += (len(members) / n_total) * abs(accuracy - mean_conf)
        bins.append(
            {
                "range": f"[{low:.2f}, {high:.2f}{']' if idx == num_bins - 1 else ')'}",
                "count": len(members),
                "mean_confidence": round(mean_conf, 4),
                "accuracy": round(accuracy, 4),
            }
        )

    return round(ece, 4), bins


def evaluate(ground_truth_path: Path, *, num_bins: int = DEFAULT_NUM_BINS) -> dict[str, Any]:
    """Run evaluation over all documents listed in the ground-truth file."""
    gt_data = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    documents = gt_data["documents"]

    all_records: list[dict[str, Any]] = []
    non_null_records: list[dict[str, Any]] = []
    abstain_records: list[dict[str, Any]] = []
    review_matches: list[dict[str, Any]] = []
    missing_outputs: list[str] = []

    for doc_id, spec in documents.items():
        output_path = Path(spec["output_file"])
        if not output_path.exists():
            missing_outputs.append(str(output_path))
            continue

        predicted_doc = json.loads(output_path.read_text(encoding="utf-8"))
        expected_fields = spec["expected"]
        ambiguous_fields = set(spec.get("ambiguous_fields", []))
        keywords = spec.get("description_keywords", [])

        review_matches.append(
            {
                "doc_id": doc_id,
                "predicted": predicted_doc.get("needs_review"),
                "expected": spec.get("expected_needs_review"),
                "correct": predicted_doc.get("needs_review") == spec.get("expected_needs_review"),
            }
        )

        for field_name in FIELD_NAMES:
            field_obj = predicted_doc[field_name]
            pred_val = field_obj["value"]
            pred_conf = float(field_obj["confidence"])
            exp_val = expected_fields[field_name]
            correct = is_field_correct(
                field_name,
                pred_val,
                exp_val,
                description_keywords=keywords if field_name == "description" else None,
            )
            record = {
                "doc_id": doc_id,
                "field": field_name,
                "predicted": pred_val,
                "expected": exp_val,
                "confidence": pred_conf,
                "correct": correct,
                "is_ambiguous_or_missing_gt": exp_val is None,
                "is_conflicting_gt": field_name in ambiguous_fields,
            }
            all_records.append(record)
            if pred_val is None:
                abstain_records.append(record)
            else:
                non_null_records.append(record)

    total_fields = len(all_records)
    correct_fields = sum(1 for r in all_records if r["correct"])
    # For Brier/ECE calibration, evaluate predicted non-null extractions (where confidence
    # represents P(extracted value is correct)), and report abstentions separately.
    brier_non_null = compute_brier_score(non_null_records)
    ece_non_null, bins_non_null = compute_ece(non_null_records, num_bins=num_bins)
    brier_all = compute_brier_score(all_records)
    ece_all, bins_all = compute_ece(all_records, num_bins=num_bins)

    return {
        "documents_evaluated": len(documents) - len(missing_outputs),
        "missing_output_files": missing_outputs,
        "total_fields": total_fields,
        "correct_fields": correct_fields,
        "overall_field_accuracy": round(correct_fields / total_fields, 4) if total_fields else None,
        "non_null_predictions": len(non_null_records),
        "non_null_accuracy": (
            round(sum(1 for r in non_null_records if r["correct"]) / len(non_null_records), 4)
            if non_null_records
            else None
        ),
        "abstentions": len(abstain_records),
        "abstention_correct": sum(1 for r in abstain_records if r["correct"]),
        "needs_review_accuracy": (
            round(sum(1 for r in review_matches if r["correct"]) / len(review_matches), 4)
            if review_matches
            else None
        ),
        "brier_score_non_null": brier_non_null,
        "ece_non_null": ece_non_null,
        "bins_non_null": bins_non_null,
        "brier_score_all_fields": brier_all,
        "ece_all_fields": ece_all,
        "bins_all_fields": bins_all,
        "num_bins": num_bins,
        "review_matches": review_matches,
        "field_results": all_records,
        "limitations": (
            "Dataset contains only 3 sample documents (27 fields). "
            "Brier score and ECE are reported to demonstrate the evaluation methodology "
            "and are NOT statistically meaningful calibration estimates. "
            "Model-reported confidence should be treated as a heuristic ranking signal "
            "until evaluated and recalibrated (e.g., temperature scaling or isotonic regression) "
            "on a large, held-out, manually labelled dataset."
        ),
    }


def _print_report(report: dict[str, Any]) -> None:
    print("=== Change-Order Confidence Evaluation ===")
    print(f"Documents evaluated: {report['documents_evaluated']}")
    if report["missing_output_files"]:
        print(f"Missing outputs: {', '.join(report['missing_output_files'])}")
    print(
        f"Overall field accuracy: {report['correct_fields']}/{report['total_fields']} "
        f"({report['overall_field_accuracy']})"
    )
    print(
        f"Non-null predictions: {report['non_null_predictions']} "
        f"(accuracy={report['non_null_accuracy']}, "
        f"Brier={report['brier_score_non_null']}, "
        f"ECE={report['ece_non_null']} over {report['num_bins']} equal-width bins)"
    )
    print(
        f"Abstentions (null predictions): {report['abstention_correct']}/{report['abstentions']} "
        "correctly matched null ground truth"
    )
    print(f"needs_review accuracy: {report['needs_review_accuracy']}")
    print("\nConfidence buckets (non-null predictions):")
    for bucket in report["bins_non_null"]:
        print(
            f"  {bucket['range']}: count={bucket['count']}, "
            f"mean_conf={bucket['mean_confidence']}, accuracy={bucket['accuracy']}"
        )

    mismatches = [r for r in report["field_results"] if not r["correct"]]
    if mismatches:
        print("\nMismatches:")
        for r in mismatches:
            print(
                f"  {r['doc_id']}.{r['field']}: predicted={r['predicted']!r} "
                f"(conf={r['confidence']}), expected={r['expected']!r}"
            )
    else:
        print("\nMismatches: none")

    print(f"\nLimitations: {report['limitations']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate change-order extraction outputs and confidence calibration."
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=DEFAULT_GROUND_TRUTH,
        help="Path to ground-truth JSON file.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=DEFAULT_NUM_BINS,
        help="Number of equal-width confidence bins for ECE (default: 5).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the evaluation report as JSON.",
    )
    args = parser.parse_args(argv)

    if args.bins < 2:
        print("Error: --bins must be >= 2.", file=sys.stderr)
        return 1
    if not args.ground_truth.exists():
        print(f"Error: Ground truth file not found: {args.ground_truth}", file=sys.stderr)
        return 1

    report = evaluate(args.ground_truth, num_bins=args.bins)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)
    return 0 if not report["missing_output_files"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
