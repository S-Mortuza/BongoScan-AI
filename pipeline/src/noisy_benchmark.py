"""Generate one held-out noisy test configuration with a reproducible manifest."""

from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path
from typing import Any

import yaml

from . import CLASS_NAMES
from .mobile_augmentation import augment_file, deterministic_seed


MANIFEST_FIELDS = [
    "source_image",
    "source_label",
    "output_image",
    "output_label",
    "noise_type",
    "severity",
    "seed",
    "parameters",
    "input_boxes",
    "output_boxes",
    "output_width",
    "output_height",
    "output_bytes",
    "storage_max_long_edge",
    "jpeg_quality",
]


def _write_manifest_files(
    manifest: list[dict[str, Any]], json_path: Path, csv_path: Path
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_temporary = json_path.with_name(f".{json_path.name}.tmp")
    json_temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(json_temporary, json_path)
    csv_temporary = csv_path.with_name(f".{csv_path.name}.tmp")
    with csv_temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for record in manifest:
            row = dict(record)
            row["parameters"] = json.dumps(row["parameters"], sort_keys=True)
            writer.writerow(row)
    os.replace(csv_temporary, csv_path)


def generate_noisy_test_set(
    clean_root: str | Path,
    output_root: str | Path,
    noise_type: str,
    severity: str,
    base_seed: int = 42,
    min_visibility: float = 0.25,
    max_images: int | None = None,
    manifest_root: str | Path | None = None,
) -> tuple[Path, list[dict[str, Any]]]:
    clean = Path(clean_root).resolve()
    output = Path(output_root).resolve() / noise_type / severity
    shutil.rmtree(output, ignore_errors=True)
    image_output = output / "images" / "test"
    label_output = output / "labels" / "test"
    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)

    images = sorted(path for path in (clean / "images" / "test").glob("*") if path.is_file())
    if max_images is not None:
        images = images[:max_images]
    manifest: list[dict[str, Any]] = []
    for image_path in images:
        label_path = clean / "labels" / "test" / f"{image_path.stem}.txt"
        sample_seed = deterministic_seed(base_seed, f"{image_path.name}:{noise_type}:{severity}")
        record = augment_file(
            image_path,
            label_path,
            image_output / image_path.name,
            label_output / f"{image_path.stem}.txt",
            noise_type,
            severity,
            sample_seed,
            min_visibility,
        )
        manifest.append(record)

    json_path = output / "manifest.json"
    csv_path = output / "manifest.csv"
    _write_manifest_files(manifest, json_path, csv_path)
    if manifest_root is not None:
        persistent = Path(manifest_root).resolve() / noise_type / severity
        _write_manifest_files(
            manifest,
            persistent / "manifest.json",
            persistent / "manifest.csv",
        )

    data = {
        "path": str(output),
        "train": "images/test",
        "val": "images/test",
        "test": "images/test",
        "names": {index: name for index, name in enumerate(CLASS_NAMES)},
    }
    yaml_path = output / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return yaml_path, manifest
