"""Reproducible domain-aware train/validation/test splitting and materialization."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import yaml

from . import CLASS_NAMES
from .annotation_conversion import copy_or_link


def _allocate_group(
    items: list[dict[str, Any]],
    train_ratio: float,
    val_ratio: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    count = len(items)
    train_count = int(count * train_ratio)
    val_count = int(count * val_ratio)
    if count >= 3:
        train_count = max(train_count, 1)
        val_count = max(val_count, 1)
        if train_count + val_count >= count:
            train_count = max(1, count - 2)
            val_count = 1
    return (
        items[:train_count],
        items[train_count : train_count + val_count],
        items[train_count + val_count :],
    )


def split_records(
    records: Iterable[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to one")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[str(record.get("domain") or "unspecified")].append(dict(record))

    rng = random.Random(seed)
    split = {"train": [], "val": [], "test": []}
    for domain in sorted(groups):
        items = sorted(groups[domain], key=lambda item: (int(item["image_id"]), item["image"]))
        rng.shuffle(items)
        train, val, test = _allocate_group(items, train_ratio, val_ratio)
        split["train"].extend(train)
        split["val"].extend(val)
        split["test"].extend(test)

    for name in split:
        split[name] = sorted(split[name], key=lambda item: int(item["image_id"]))
    assert_disjoint(split)
    return split


def representative_subset(
    records: Iterable[dict[str, Any]], max_records: int, seed: int = 42
) -> list[dict[str, Any]]:
    """Select a deterministic round-robin sample across available domains."""
    if max_records <= 0:
        raise ValueError("max_records must be positive")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[str(record.get("domain") or "unspecified")].append(dict(record))
    rng = random.Random(seed)
    for domain in groups:
        groups[domain] = sorted(groups[domain], key=lambda item: int(item["image_id"]))
        rng.shuffle(groups[domain])
    selected: list[dict[str, Any]] = []
    domains = sorted(groups)
    while len(selected) < max_records and any(groups[domain] for domain in domains):
        for domain in domains:
            if groups[domain] and len(selected) < max_records:
                selected.append(groups[domain].pop())
    return sorted(selected, key=lambda item: int(item["image_id"]))


def assert_disjoint(split: dict[str, list[dict[str, Any]]]) -> None:
    identifiers = {
        "image IDs": {
            name: {str(int(item["image_id"])) for item in records}
            for name, records in split.items()
        },
        "source filenames": {
            name: {
                Path(str(item.get("source_file_name", item["image"]))).as_posix().lower()
                for item in records
            }
            for name, records in split.items()
        },
    }
    for identifier_name, values in identifiers.items():
        names = list(values)
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                overlap = values[left] & values[right]
                if overlap:
                    raise ValueError(
                        f"Data leakage by {identifier_name} between {left} and {right}: "
                        f"{sorted(overlap)[:8]}"
                    )


def _sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_hash_leakage(split: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    hash_to_splits: dict[str, set[str]] = defaultdict(set)
    hash_to_paths: dict[str, list[str]] = defaultdict(list)
    for split_name, records in split.items():
        for record in records:
            digest = _sha256(record["image"])
            hash_to_splits[digest].add(split_name)
            hash_to_paths[digest].append(str(record["image"]))
    collisions = {
        digest: {"splits": sorted(hash_to_splits[digest]), "paths": hash_to_paths[digest]}
        for digest in hash_to_splits
        if len(hash_to_splits[digest]) > 1
    }
    duplicates = {
        digest: {"splits": sorted(hash_to_splits[digest]), "paths": hash_to_paths[digest]}
        for digest in hash_to_paths
        if len(hash_to_paths[digest]) > 1
    }
    return {
        "duplicate_image_hashes": duplicates,
        "duplicate_count": len(duplicates),
        "cross_split_duplicate_hashes": collisions,
        "count": len(collisions),
    }


def deduplicate_records_by_hash(
    records: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep one deterministic record per exact image hash before splitting."""
    ordered = sorted(
        (dict(record) for record in records),
        key=lambda item: (int(item["image_id"]), str(item["image"])),
    )
    kept_by_hash: dict[str, dict[str, Any]] = {}
    duplicates: dict[str, dict[str, Any]] = {}
    for record in ordered:
        digest = _sha256(record["image"])
        if digest not in kept_by_hash:
            kept_by_hash[digest] = record
            continue
        kept = kept_by_hash[digest]
        group = duplicates.setdefault(
            digest,
            {
                "kept_image_id": int(kept["image_id"]),
                "kept_path": str(kept["image"]),
                "removed": [],
            },
        )
        group["removed"].append(
            {"image_id": int(record["image_id"]), "path": str(record["image"])}
        )
    kept_records = sorted(kept_by_hash.values(), key=lambda item: int(item["image_id"]))
    report = {
        "input_records": len(ordered),
        "kept_records": len(kept_records),
        "removed_records": len(ordered) - len(kept_records),
        "duplicate_groups": duplicates,
    }
    return kept_records, report


def materialize_split(
    split: dict[str, list[dict[str, Any]]], output_root: str | Path
) -> dict[str, Any]:
    root = Path(output_root).resolve()
    for generated_name in ("images", "labels", "splits"):
        shutil.rmtree(root / generated_name, ignore_errors=True)
    manifests = root / "splits"
    manifests.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    for split_name, records in split.items():
        image_dir = root / "images" / split_name
        label_dir = root / "labels" / split_name
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        materialized: list[dict[str, Any]] = []
        class_presence: Counter[int] = Counter()
        for record in records:
            source_image = Path(record["image"])
            source_label = Path(record["label"])
            destination_image = image_dir / source_image.name
            destination_label = label_dir / source_label.name
            copy_or_link(source_image, destination_image)
            copy_or_link(source_label, destination_label)
            updated = dict(record)
            updated["image"] = str(destination_image)
            updated["label"] = str(destination_label)
            materialized.append(updated)
            class_presence.update(int(value) for value in record.get("class_ids", []))
        (manifests / f"{split_name}.json").write_text(
            json.dumps(materialized, indent=2), encoding="utf-8"
        )
        (manifests / f"{split_name}.txt").write_text(
            "\n".join(item["image"] for item in materialized) + ("\n" if materialized else ""),
            encoding="utf-8",
        )
        summary[split_name] = {
            "images": len(materialized),
            "images_containing_class": {
                CLASS_NAMES[class_id]: class_presence.get(class_id, 0)
                for class_id in range(len(CLASS_NAMES))
            },
        }
    (manifests / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_dataset_yaml(processed_root: str | Path, yaml_path: str | Path) -> Path:
    root = Path(processed_root).resolve()
    payload = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: name for index, name in enumerate(CLASS_NAMES)},
    }
    output = Path(yaml_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return output.resolve()
