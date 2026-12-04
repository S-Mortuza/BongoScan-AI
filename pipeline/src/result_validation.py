"""Strict gates for publishing a complete FULL evaluation matrix.

The report, presentation, and submission packagers all use this module so a
partial, duplicated, mixed-mode, or non-finite CSV can never be presented as a
completed research result.
"""

from __future__ import annotations

import math
import csv
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .runtime_state import utc_now, write_json_atomic

REQUIRED_MODELS = ("E1", "E2", "E3")
REQUIRED_NOISES = (
    "gaussian_blur",
    "motion_blur",
    "low_light",
    "shadow",
    "rotation",
    "perspective",
    "jpeg",
)
REQUIRED_SEVERITIES = ("mild", "medium", "strong")
REQUIRED_COLUMNS = {"run_mode", "model_id", "noise_type", "severity", "map50"}
FULL_METRIC_FIELDS = ("precision", "recall", "f1", "map50", "map50_95")
CHECKPOINT_HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def expected_full_keys() -> frozenset[tuple[str, str, str]]:
    """Return the exact 66 model/condition keys required by the FULL study."""
    clean = {(model, "clean", "clean") for model in REQUIRED_MODELS}
    noisy = {
        (model, noise, severity)
        for model in REQUIRED_MODELS
        for noise in REQUIRED_NOISES
        for severity in REQUIRED_SEVERITIES
    }
    return frozenset(clean | noisy)


def _validate_metric_matrix(
    rows: Iterable[Mapping[str, Any]],
    metric_fields: Sequence[str],
    required_mode: str,
) -> tuple[bool, str]:
    """Validate an exact, unique, finite matrix without trusting row count alone."""
    materialized = list(rows)
    if not materialized:
        return False, "metric matrix is empty"

    mode = str(required_mode).strip().upper()
    if mode not in {"DEMO", "FULL"}:
        return False, f"unsupported result mode: {required_mode}"
    required = REQUIRED_COLUMNS | set(metric_fields)
    for index, row in enumerate(materialized, start=1):
        missing = sorted(field for field in required if field not in row)
        if missing:
            return False, f"row {index} is missing columns: {missing}"
        if str(row.get("run_mode", "")).strip().upper() != mode:
            return False, f"row {index} is not a {mode} result"

    keys = [
        (
            str(row.get("model_id", "")).strip(),
            str(row.get("noise_type", "")).strip().lower(),
            str(row.get("severity", "")).strip().lower(),
        )
        for row in materialized
    ]
    if len(keys) != len(set(keys)):
        return False, "duplicate model/noise/severity rows detected"

    expected = expected_full_keys()
    observed = set(keys)
    if observed != expected:
        missing = sorted(expected - observed)
        unexpected = sorted(observed - expected)
        return False, f"condition mismatch; missing={missing}, unexpected={unexpected}"

    for index, row in enumerate(materialized, start=1):
        for field in metric_fields:
            try:
                value = float(row[field])
            except (TypeError, ValueError):
                return False, f"row {index} has a non-numeric {field}"
            if not math.isfinite(value):
                return False, f"row {index} has a non-finite {field}"
            if field in {"precision", "recall", "f1", "map50", "map50_95"} and not 0.0 <= value <= 1.0:
                return False, f"row {index} has out-of-range {field}={value}"

    return True, f"complete 66-row {mode} matrix"


def validate_full_metric_matrix(
    rows: Iterable[Mapping[str, Any]],
    metric_fields: Sequence[str] = ("map50",),
) -> tuple[bool, str]:
    """Validate the exact 66-condition FULL aggregate matrix."""

    return _validate_metric_matrix(rows, metric_fields, "FULL")


def validate_demo_metric_matrix(
    rows: Iterable[Mapping[str, Any]],
    metric_fields: Sequence[str] = ("map50",),
) -> tuple[bool, str]:
    """Validate the exact 66-condition Strong DEMO aggregate matrix."""

    return _validate_metric_matrix(rows, metric_fields, "DEMO")


def require_full_metric_matrix(
    rows: Iterable[Mapping[str, Any]],
    metric_fields: Sequence[str] = ("map50",),
) -> list[Mapping[str, Any]]:
    """Return materialized rows or raise a reason suitable for an honest result gate."""
    materialized = list(rows)
    valid, reason = validate_full_metric_matrix(materialized, metric_fields)
    if not valid:
        raise ValueError(reason)
    return materialized


def _validate_result_bundle(
    metric_rows: Iterable[Mapping[str, Any]],
    per_class_rows: Iterable[Mapping[str, Any]],
    required_mode: str,
    expected_class_ids: Sequence[int] = (0, 1, 2, 3),
) -> tuple[bool, str]:
    """Validate an exact aggregate/per-class bundle and checkpoint provenance."""

    metrics = list(metric_rows)
    classes = list(per_class_rows)
    mode = str(required_mode).strip().upper()
    valid, reason = _validate_metric_matrix(metrics, FULL_METRIC_FIELDS, mode)
    if not valid:
        return False, f"aggregate metrics: {reason}"

    metric_by_key: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    hashes_by_model: dict[str, set[str]] = {model: set() for model in REQUIRED_MODELS}
    for index, row in enumerate(metrics, start=1):
        checkpoint_hash = str(row.get("checkpoint_sha256", "")).strip().lower()
        if not CHECKPOINT_HASH_PATTERN.fullmatch(checkpoint_hash):
            return False, f"aggregate row {index} has an invalid checkpoint SHA-256"
        model_id = str(row["model_id"]).strip()
        key = (
            model_id,
            str(row["noise_type"]).strip().lower(),
            str(row["severity"]).strip().lower(),
        )
        metric_by_key[key] = row
        hashes_by_model.setdefault(model_id, set()).add(checkpoint_hash)

    for model_id in REQUIRED_MODELS:
        observed_hashes = hashes_by_model.get(model_id, set())
        if len(observed_hashes) != 1:
            return False, (
                f"{model_id} aggregate rows must use exactly one checkpoint SHA-256; "
                f"observed={len(observed_hashes)}"
            )

    expected_classes = {int(value) for value in expected_class_ids}
    expected_keys = {
        (*metric_key, class_id)
        for metric_key in expected_full_keys()
        for class_id in expected_classes
    }
    observed_keys: list[tuple[str, str, str, int]] = []
    for index, row in enumerate(classes, start=1):
        if str(row.get("run_mode", "")).strip().upper() != mode:
            return False, f"per-class row {index} is not a {mode} result"
        try:
            class_id = int(row.get("class_id", ""))
        except (TypeError, ValueError):
            return False, f"per-class row {index} has an invalid class_id"
        key = (
            str(row.get("model_id", "")).strip(),
            str(row.get("noise_type", "")).strip().lower(),
            str(row.get("severity", "")).strip().lower(),
            class_id,
        )
        observed_keys.append(key)
        if class_id not in expected_classes:
            return False, f"per-class row {index} has unexpected class_id={class_id}"
        try:
            ap50 = float(row["ap50"])
            ap50_95 = float(row["ap50_95"])
        except (KeyError, TypeError, ValueError):
            return False, f"per-class row {index} has non-numeric AP"
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in (ap50, ap50_95)):
            return False, f"per-class row {index} has invalid AP range"
        aggregate = metric_by_key.get(key[:3])
        if aggregate is None:
            return False, f"per-class row {index} has no aggregate condition"
        checkpoint_hash = str(row.get("checkpoint_sha256", "")).strip().lower()
        if checkpoint_hash != str(aggregate.get("checkpoint_sha256", "")).strip().lower():
            return False, f"per-class row {index} checkpoint hash differs from aggregate"

    if len(observed_keys) != len(set(observed_keys)):
        return False, "duplicate per-class model/noise/severity/class rows detected"
    observed = set(observed_keys)
    if observed != expected_keys:
        missing = sorted(expected_keys - observed)
        unexpected = sorted(observed - expected_keys)
        return False, f"per-class condition mismatch; missing={missing}, unexpected={unexpected}"
    return True, f"complete 66-row {mode} aggregate and 264-row per-class bundle"


def validate_full_result_bundle(
    metric_rows: Iterable[Mapping[str, Any]],
    per_class_rows: Iterable[Mapping[str, Any]],
    expected_class_ids: Sequence[int] = (0, 1, 2, 3),
) -> tuple[bool, str]:
    """Validate the exact FULL aggregate and its 264 per-class measurements."""

    return _validate_result_bundle(metric_rows, per_class_rows, "FULL", expected_class_ids)


def validate_demo_result_bundle(
    metric_rows: Iterable[Mapping[str, Any]],
    per_class_rows: Iterable[Mapping[str, Any]],
    expected_class_ids: Sequence[int] = (0, 1, 2, 3),
) -> tuple[bool, str]:
    """Validate exact Strong DEMO evidence while keeping it non-publication evidence."""

    return _validate_result_bundle(metric_rows, per_class_rows, "DEMO", expected_class_ids)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_publication_gate_report(
    metrics_csv: str | Path,
    per_class_csv: str | Path,
    output_json: str | Path,
) -> dict[str, Any]:
    """Write an explicit pass/fail gate; no report or slide generator may bypass it."""

    metrics_path = Path(metrics_csv)
    class_path = Path(per_class_csv)
    metrics = _read_csv(metrics_path)
    classes = _read_csv(class_path)
    valid, reason = validate_full_result_bundle(metrics, classes)
    report = {
        "status": "passed" if valid else "blocked",
        "reason": reason,
        "generated_utc": utc_now(),
        "aggregate_rows": len(metrics),
        "per_class_rows": len(classes),
        "required_aggregate_rows": len(expected_full_keys()),
        "required_per_class_rows": len(expected_full_keys()) * 4,
        "metrics_file": metrics_path.name,
        "per_class_file": class_path.name,
    }
    write_json_atomic(output_json, report)
    return report


def write_demo_gate_report(
    metrics_csv: str | Path,
    per_class_csv: str | Path,
    output_json: str | Path,
) -> dict[str, Any]:
    """Validate a complete Strong DEMO bundle without promoting it to FULL evidence."""

    metrics_path = Path(metrics_csv)
    class_path = Path(per_class_csv)
    metrics = _read_csv(metrics_path)
    classes = _read_csv(class_path)
    valid, reason = validate_demo_result_bundle(metrics, classes)
    report = {
        "status": "passed" if valid else "blocked",
        "reason": reason,
        "run_mode": "DEMO",
        "evidence_scope": "PROVISIONAL_COURSE_DEMONSTRATION",
        "publication_eligible": False,
        "generated_utc": utc_now(),
        "aggregate_rows": len(metrics),
        "per_class_rows": len(classes),
        "required_aggregate_rows": len(expected_full_keys()),
        "required_per_class_rows": len(expected_full_keys()) * 4,
        "metrics_file": metrics_path.name,
        "per_class_file": class_path.name,
    }
    write_json_atomic(output_json, report)
    return report
