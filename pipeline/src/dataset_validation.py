"""Strict YOLO label, pair, class, and coordinate validation."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from . import CLASS_NAMES
from .annotation_conversion import parse_yolo_label_line
from .dataset_inspection import IMAGE_SUFFIXES


def validate_label_file(path: str | Path, class_count: int = 4) -> dict[str, Any]:
    label_path = Path(path)
    errors: list[str] = []
    class_counts: Counter[int] = Counter()
    objects = 0
    if not label_path.exists():
        return {"path": str(label_path), "objects": 0, "class_counts": {}, "errors": ["missing label"]}
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            class_id, x_center, y_center, width, height = parse_yolo_label_line(line)
        except (ValueError, TypeError) as exc:
            errors.append(f"line {line_number}: {exc}")
            continue
        values = (x_center, y_center, width, height)
        if class_id < 0 or class_id >= class_count:
            errors.append(f"line {line_number}: class id {class_id} is outside 0..{class_count - 1}")
        if not all(math.isfinite(value) for value in values):
            errors.append(f"line {line_number}: non-finite coordinate")
        if not (0.0 <= x_center <= 1.0 and 0.0 <= y_center <= 1.0):
            errors.append(f"line {line_number}: center is outside normalized range")
        if not (0.0 < width <= 1.0 and 0.0 < height <= 1.0):
            errors.append(f"line {line_number}: width or height is invalid")
        if x_center - width / 2.0 < -1e-6 or x_center + width / 2.0 > 1.0 + 1e-6:
            errors.append(f"line {line_number}: horizontal box boundary is outside image")
        if y_center - height / 2.0 < -1e-6 or y_center + height / 2.0 > 1.0 + 1e-6:
            errors.append(f"line {line_number}: vertical box boundary is outside image")
        class_counts[class_id] += 1
        objects += 1
    return {
        "path": str(label_path),
        "objects": objects,
        "class_counts": dict(sorted(class_counts.items())),
        "errors": errors,
    }


def validate_split(processed_root: str | Path, split_name: str) -> dict[str, Any]:
    root = Path(processed_root)
    image_dir = root / "images" / split_name
    label_dir = root / "labels" / split_name
    images = sorted(
        path for path in image_dir.glob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    labels = sorted(path for path in label_dir.glob("*.txt") if path.is_file())
    image_stem_counts = Counter(path.stem for path in images)
    label_stem_counts = Counter(path.stem for path in labels)
    image_stems = {path.stem for path in images}
    label_stems = {path.stem for path in labels}
    missing_labels = sorted(image_stems - label_stems)
    orphan_labels = sorted(label_stems - image_stems)
    duplicate_image_stems = sorted(stem for stem, count in image_stem_counts.items() if count > 1)
    duplicate_label_stems = sorted(stem for stem, count in label_stem_counts.items() if count > 1)
    image_errors: list[str] = []
    for image_path in images:
        try:
            with Image.open(image_path) as image:
                image.verify()
        except (OSError, UnidentifiedImageError) as exc:
            image_errors.append(f"{image_path.name}: {exc}")
    validation = [validate_label_file(path) for path in labels]
    errors = [error for item in validation for error in item["errors"]]
    counts: Counter[int] = Counter()
    for item in validation:
        counts.update({int(key): value for key, value in item["class_counts"].items()})
    return {
        "split": split_name,
        "images": len(images),
        "labels": len(labels),
        "objects": sum(item["objects"] for item in validation),
        "class_counts": {CLASS_NAMES[index]: counts.get(index, 0) for index in range(len(CLASS_NAMES))},
        "empty_labels": sum(item["objects"] == 0 for item in validation),
        "missing_labels": missing_labels,
        "orphan_labels": orphan_labels,
        "duplicate_image_stems": duplicate_image_stems,
        "duplicate_label_stems": duplicate_label_stems,
        "image_errors": image_errors,
        "label_errors": errors,
        "valid": bool(images)
        and len(images) == len(labels)
        and not missing_labels
        and not orphan_labels
        and not duplicate_image_stems
        and not duplicate_label_stems
        and not image_errors
        and not errors,
    }


def validate_dataset(processed_root: str | Path, output_json: str | Path | None = None) -> dict[str, Any]:
    report = {
        name: validate_split(processed_root, name) for name in ("train", "val", "test")
    }
    report["valid"] = all(report[name]["valid"] for name in ("train", "val", "test"))
    if output_json:
        output = Path(output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["valid"]:
        raise ValueError("Dataset validation failed; inspect the generated validation report")
    return report
