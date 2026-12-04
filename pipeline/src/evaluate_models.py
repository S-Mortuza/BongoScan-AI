"""Extract honest Ultralytics metrics for clean and mobile-noise evaluations."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

from .platform_utils import resolve_device, safe_run_mode


def checkpoint_sha256(path: str | Path) -> str:
    checkpoint = Path(path)
    digest = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def degradation_percent(clean_map50: float, noisy_map50: float, epsilon: float = 1e-12) -> float:
    return 100.0 * (float(clean_map50) - float(noisy_map50)) / max(float(clean_map50), epsilon)


def _scalar(value: Any, default: float = math.nan) -> float:
    if value is None:
        return default
    try:
        if hasattr(value, "item"):
            return float(value.item())
        return float(value)
    except (TypeError, ValueError):
        return default


def _list(value: Any) -> list[float]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_scalar(item) for item in value]
    return [_scalar(value)]


def _parameter_count(model: Any) -> int:
    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "parameters"):
        return 0
    return int(sum(parameter.numel() for parameter in inner.parameters()))


def extract_metrics(metrics: Any, model: Any, checkpoint: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    box = getattr(metrics, "box", None)
    if box is None:
        raise RuntimeError("Ultralytics did not return detection box metrics")
    precision = _scalar(getattr(box, "mp", None))
    recall = _scalar(getattr(box, "mr", None))
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    summary = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": _scalar(getattr(box, "map50", None)),
        "map50_95": _scalar(getattr(box, "map", None)),
        "parameters": _parameter_count(model),
        "checkpoint_size_mb": checkpoint.stat().st_size / (1024.0 * 1024.0),
    }

    names_raw = getattr(model, "names", {})
    names = names_raw if isinstance(names_raw, dict) else dict(enumerate(names_raw))
    ap50 = _list(getattr(box, "ap50", None))
    ap50_95 = _list(getattr(box, "ap", None))
    class_indices = [int(value) for value in _list(getattr(box, "ap_class_index", None))]
    if not class_indices:
        class_indices = list(range(max(len(ap50), len(ap50_95))))
    ap50_by_class = dict(zip(class_indices, ap50, strict=False))
    ap50_95_by_class = dict(zip(class_indices, ap50_95, strict=False))
    per_class = []
    for class_id, class_name in sorted((int(key), str(value)) for key, value in names.items()):
        per_class.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "ap50": ap50_by_class.get(class_id, math.nan),
                "ap50_95": ap50_95_by_class.get(class_id, math.nan),
            }
        )
    return summary, per_class


def evaluate_model(
    checkpoint: str | Path,
    data_yaml: str | Path,
    output_root: str | Path,
    model_id: str,
    condition: str,
    noise_type: str = "clean",
    severity: str = "clean",
    run_mode: str = "FULL",
    checkpoint_hash: str | None = None,
    image_size: int = 640,
    device: str | int = "auto",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is required for evaluation") from exc
    checkpoint_path = Path(checkpoint).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    output = Path(output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(checkpoint_path))
    selected_device: str | int = resolve_device("auto") if device == "auto" else device
    mode = safe_run_mode(run_mode)
    metrics = model.val(
        data=str(Path(data_yaml).resolve()),
        split="test",
        imgsz=image_size,
        device=selected_device,
        project=str(output / "ultralytics"),
        name=f"{mode.lower()}_{model_id}_{noise_type}_{severity}",
        exist_ok=True,
        plots=True,
        save_json=True,
        verbose=True,
    )
    summary, per_class = extract_metrics(metrics, model, checkpoint_path)
    resolved_checkpoint_hash = checkpoint_hash or checkpoint_sha256(checkpoint_path)
    summary.update(
        {
            "model_id": model_id,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": resolved_checkpoint_hash,
            "data_yaml": str(Path(data_yaml).resolve()),
            "condition": condition,
            "noise_type": noise_type,
            "severity": severity,
            "run_mode": mode,
        }
    )
    for row in per_class:
        row.update(
            {
                "model_id": model_id,
                "condition": condition,
                "noise_type": noise_type,
                "severity": severity,
                "run_mode": mode,
                "checkpoint_sha256": resolved_checkpoint_hash,
            }
        )
    return summary, per_class


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_evaluation_condition(
    metrics_path: str | Path,
    class_path: str | Path,
    run_mode: str,
    model_id: str,
    noise_type: str,
    severity: str,
    expected_class_count: int = 4,
    expected_checkpoint_sha256: str | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Load one completed evaluation condition for interruption-safe resume."""
    mode = safe_run_mode(run_mode)
    key = (mode, model_id, noise_type, severity)

    def matches(row: dict[str, Any]) -> bool:
        return (
            str(row.get("run_mode", "")).upper(),
            str(row.get("model_id", "")),
            str(row.get("noise_type", "")),
            str(row.get("severity", "")),
        ) == key

    summaries = [row for row in _read_csv(Path(metrics_path)) if matches(row)]
    classes = [row for row in _read_csv(Path(class_path)) if matches(row)]
    if len(summaries) != 1:
        return None, []
    try:
        metric_values = [
            float(summaries[0][field])
            for field in ("precision", "recall", "f1", "map50", "map50_95")
        ]
    except (KeyError, TypeError, ValueError):
        return None, []
    if not all(math.isfinite(value) for value in metric_values):
        return None, []
    if (
        expected_checkpoint_sha256 is not None
        and summaries[0].get("checkpoint_sha256") != expected_checkpoint_sha256
    ):
        return None, []
    if expected_checkpoint_sha256 is not None and any(
        row.get("checkpoint_sha256") != expected_checkpoint_sha256 for row in classes
    ):
        return None, []
    observed_classes = {
        int(row["class_id"])
        for row in classes
        if str(row.get("class_id", "")).strip().lstrip("-").isdigit()
    }
    if observed_classes != set(range(expected_class_count)):
        return None, []
    try:
        class_metric_values = [
            float(row[field]) for row in classes for field in ("ap50", "ap50_95")
        ]
    except (KeyError, TypeError, ValueError):
        return None, []
    if not all(math.isfinite(value) for value in class_metric_values):
        return None, []
    return summaries[0], classes


def _merge_rows(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
    key_fields: tuple[str, ...],
) -> list[dict[str, Any]]:
    if not incoming:
        return existing
    incoming_keys = {
        tuple(str(row.get(field, "")) for field in key_fields) for row in incoming
    }
    retained = [
        row
        for row in existing
        if tuple(str(row.get(field, "")) for field in key_fields) not in incoming_keys
    ]
    return retained + incoming


def _write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def write_evaluation_tables(
    summaries: Iterable[dict[str, Any]],
    per_class_rows: Iterable[dict[str, Any]],
    output_root: str | Path,
    metrics_filename: str = "metrics_clean_noisy.csv",
    class_filename: str = "per_class_ap.csv",
    merge_existing: bool = True,
) -> tuple[Path, Path]:
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    summaries_list = list(summaries)
    class_list = list(per_class_rows)
    metrics_path = output / metrics_filename
    class_path = output / class_filename
    if merge_existing:
        summaries_list = _merge_rows(
            _read_csv(metrics_path),
            summaries_list,
            ("run_mode", "model_id", "noise_type", "severity"),
        )
        class_list = _merge_rows(
            _read_csv(class_path),
            class_list,
            ("run_mode", "model_id", "noise_type", "severity", "class_id"),
        )
    _write_csv_rows(metrics_path, summaries_list)
    _write_csv_rows(class_path, class_list)
    summary_path = output / "evaluation_summary.json"
    summary_temporary = summary_path.with_name(f".{summary_path.name}.tmp")
    summary_temporary.write_text(
        json.dumps({"metrics": summaries_list, "per_class": class_list}, indent=2),
        encoding="utf-8",
    )
    os.replace(summary_temporary, summary_path)
    return metrics_path, class_path


def add_degradation(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean = {
        row["model_id"]: float(row["map50"])
        for row in summaries
        if row.get("noise_type") == "clean"
    }
    for row in summaries:
        if row.get("noise_type") == "clean":
            row["degradation_percent"] = 0.0
        elif row["model_id"] in clean:
            row["degradation_percent"] = degradation_percent(clean[row["model_id"]], row["map50"])
        else:
            row["degradation_percent"] = math.nan
    return summaries
