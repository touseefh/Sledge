## Setup

Install dependencies and configure `.env`:

```bash
cp .env.example .env
make install
```

Set `LLM_API_KEY` to a Gemini API key. `LLM_BASE_URL` defaults to `https://generativelanguage.googleapis.com/v1beta/openai/` and `LLM_MODEL` defaults to `gemini-2.5-flash`.

## Usage

```bash
make extract FILE=samples/change_order_001.pdf
make extract FILE=samples/change_order_001.txt
```

Without `make`, run `python -m app.main <path>`. For raw text, call `extract_from_text(text)` in `app/extractor.py`.

Each run handles one document, prints clean JSON to `stdout`, saves a copy to `outputs/<filename>.json`, and logs to `stderr`. Output follows [`schemas/change_order.schema.json`](schemas/change_order.schema.json) (Draft 2020-12): nine required fields (`project_name`, `contract_number`, `change_order_number`, `date`, `requested_by`, `description`, `amount`, `schedule_impact_days`, `approval_status`), each `{ "value", "confidence" }`, plus top-level boolean `needs_review`. No extra keys are allowed.

Exit codes: `0` on extraction (whether `needs_review` is `true` or `false`), `1` on fatal errors (bad path, unsupported type, corrupt PDF, empty input, missing key, API error, malformed JSON), and `2` for scanned PDFs with no text layer (emits all-`null` JSON with `needs_review: true` and an OCR notice on `stderr`).

## Pipeline and Architecture

The pipeline keeps LLM extraction separate from deterministic validation:

1. **Ingestion (`app/pdf_reader.py`)**: validates `.pdf`/`.txt` input, reads UTF-8 text (replacing invalid bytes with a warning), or extracts PDF text via PyMuPDF block sorting to preserve reading order across pages and tables.
2. **Extraction (`app/llm_client.py`, `app/prompts.py`)**: wraps the document in `<change_order_document>` tags as untrusted data and calls Gemini via the OpenAI SDK at temperature `0.0` with JSON mode and bounded backoff retries on 429, 5xx, timeout, and connection errors. The model returns the nine fields plus verbatim evidence, conflict flags, and an internal `approval_assessment` separating internal, technical, financial, PM, client/owner, and final authorization.
3. **Parsing (`app/parser.py`)**: parses JSON strictly (stripping code fences or extracting one balanced object if needed) without inventing fields, and ignores any model-supplied `needs_review`.
4. **Validation (`app/confidence.py`, `app/validator.py`, `app/models.py`)**: enforces Pydantic types, normalizes unambiguous dates and approval labels, grounds evidence verbatim (including ordered multi-line table rows), checks cost-breakdown math, applies approval-authority rules, and computes `needs_review` in Python. Internal evidence and `approval_assessment` never appear in the output JSON.

## Validation Rules and Failure Modes

`needs_review` measures **extraction reliability**, not business authorization: it is `true` only when fields are missing, low-confidence, invalid, or backed by conflicting evidence. It does **not** indicate whether a change order is cleared for execution. For example, CO-127 has completed internal reviews and pending client authorization, which is unambiguous, so `approval_status` is `"Pending Approval"` and `needs_review` stays `false`.

- **Types and signs**: booleans are rejected for `amount` and `schedule_impact_days`; non-finite numbers are rejected; dates must be valid `YYYY-MM-DD`. Increases and extensions are positive, decreases and credits are negative, explicit zero is `0`, and missing or unresolvable values are `null` (`0.0`).
- **Missing fields**: any `null` required field emits `missing_field` and sets `needs_review: true`.
- **Invalid or ambiguous dates**: impossible dates (e.g. `February 30, 2026`) return `null` with `impossible_date`. Ambiguous slash dates (e.g. `12/03/2026` without an explicit `MM/DD/YYYY` or `DD/MM/YYYY` label) return `null` with `ambiguous_date`. Both trigger review.
- **Conflicting amounts and breakdowns**: `check_cost_breakdown_consistency()` sums numbered line items (respecting `-` and `Credit`), flags unpriced items (`incomplete_cost_breakdown`), and reports mismatches against stated totals with the exact difference (`financial_inconsistency`). Conflicting figures return `null` (or cap at `0.45`) and trigger review.
- **Previous change orders and superseded schedules**: prompt rules separate net adjustments from cumulative totals and superseded estimates from final day counts (verified on CO-127: `$34,000.00`, `13` days, `needs_review: false`).
- **Approval conflicts**: `_resolve_approval()` downgrades unsafe `"Approved"` labels to `"Pending Approval"` and triggers review for contradictions, conditional approvals with unsatisfied requirements, withdrawn/expired/superseded approvals, or incomplete internal review alongside client approval. Clear pending requests awaiting signature (CO-127) are not falsely flagged.
- **Safeguards and API failures**: values exceeding `MAX_ABS_AMOUNT` or `MAX_ABS_SCHEDULE_DAYS` are flagged unchanged. Credential, timeout, rate-limit, and JSON errors exit non-zero rather than fabricating output.

## Confidence Scores and Evaluation

Each score starts from Gemini's estimate and is capped by deterministic rules:

- `1.0`: model reported certainty and no rule penalized it (not a correctness guarantee).
- `0.85` cap: generic `"Approved"` lacking explicit client/owner authorization.
- `0.78`: missing verbatim evidence; `0.70`: internal/PM-only approval without client authority; `0.65`: ungrounded evidence/values or conditional approval; `0.55`: incomplete internal review despite client approval; `0.50`: withdrawn/expired/superseded approval; `0.45`: conflict or contradiction.
- `0.0`: field is `null`.

Any non-null field below `0.80` sets `needs_review: true`. These scores are **heuristic estimates, not calibrated probabilities**.

```bash
make eval-confidence
# or: python -m scripts.evaluate_confidence --json
```

`scripts/evaluate_confidence.py` compares saved outputs against [`evaluation/ground_truth.json`](evaluation/ground_truth.json), reporting field accuracy (exact match, or keyword coverage for `description`), `null` abstention accuracy, `needs_review` accuracy, accuracy across five equal-width confidence buckets, Brier score, and Expected Calibration Error (ECE). On the three labelled samples (`27/27` matched; all 24 non-null fields scored `1.0`), this only checks the harness — three documents cannot establish calibration.

## Tests

```bash
make test   # python -m pytest -v
```

The default suite mocks the LLM (no API key or network needed) and passes `80 passed, 1 skipped`. Run the optional live test (`tests/test_integration_live.py`) with `RUN_LIVE_TESTS=1` and `LLM_API_KEY` set.

## Limitations and Future Work

Current limits: no OCR for scanned PDFs (flagged with exit `2`), single-document processing only, oversized files fail cleanly rather than chunking, global rather than per-field thresholds, and uncalibrated confidence scores.

Planned improvements: optional OCR, chunking for large contract packages, additive approval-breakdown output for downstream review UIs, and calibration on a larger manually labelled dataset.
