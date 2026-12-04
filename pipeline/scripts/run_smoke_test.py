"""Run the complete offline data/augmentation smoke path without GPU training."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.annotation_conversion import convert_coco_to_yolo_all
from src.dataset_inspection import load_coco, summarize_coco
from src.dataset_split import (
    check_hash_leakage,
    deduplicate_records_by_hash,
    materialize_split,
    split_records,
    write_dataset_yaml,
)
from src.dataset_validation import validate_dataset
from src.mobile_augmentation import NOISE_TYPES, augment_file, build_robust_training_dataset
from src.synthetic_fixture import create_synthetic_badlad


def main() -> dict:
    with tempfile.TemporaryDirectory(prefix="bongoscan_smoke_") as temporary:
        workspace = Path(temporary)
        fixture_root, annotation_path = create_synthetic_badlad(workspace / "fixture", 20)
        payload = load_coco(annotation_path)
        manifest = convert_coco_to_yolo_all(payload, fixture_root, workspace / "converted")
        unique_records, deduplication = deduplicate_records_by_hash(manifest["records"])
        split = split_records(unique_records, seed=42)
        leakage = check_hash_leakage(split)
        if leakage["duplicate_count"] or leakage["count"]:
            raise RuntimeError("Synthetic smoke split contains duplicate image hashes")
        processed = workspace / "processed"
        split_summary = materialize_split(split, processed)
        data_yaml = write_dataset_yaml(processed, processed / "data.yaml")
        validation = validate_dataset(processed)
        test_image = next((processed / "images" / "test").glob("*.png"))
        test_label = processed / "labels" / "test" / f"{test_image.stem}.txt"
        augmentation_evidence = []
        for noise_type in NOISE_TYPES:
            for severity in ("mild", "medium", "strong"):
                augmentation = augment_file(
                    test_image,
                    test_label,
                    workspace / "augmentations" / f"{noise_type}_{severity}.png",
                    workspace / "augmentations" / f"{noise_type}_{severity}.txt",
                    noise_type,
                    severity,
                    42,
                )
                augmentation_evidence.append(
                    {
                        key: augmentation[key]
                        for key in (
                            "noise_type",
                            "severity",
                            "seed",
                            "parameters",
                            "input_boxes",
                            "output_boxes",
                        )
                    }
                )
        robust_root = workspace / "robust"
        robust_yaml = build_robust_training_dataset(
            processed,
            robust_root,
            seed=42,
            max_long_edge=96,
            jpeg_quality=75,
            max_augmented_bytes=10 * 1024**2,
        )
        robust_validation = validate_dataset(robust_root)
        if not robust_validation["valid"]:
            raise RuntimeError("Synthetic robust dataset validation failed")
        build_robust_training_dataset(
            processed,
            robust_root,
            seed=42,
            max_long_edge=96,
            jpeg_quality=75,
            max_augmented_bytes=10 * 1024**2,
        )
        robust_summary = json.loads(
            (robust_root / "augmentation_summary.json").read_text(encoding="utf-8")
        )
        if robust_summary["generated_this_call"] != 0:
            raise RuntimeError("Compact robust dataset did not resume existing augmentations")
        result = {
            "status": "passed",
            "dataset": summarize_coco(payload),
            "deduplication": {
                "input_records": deduplication["input_records"],
                "kept_records": deduplication["kept_records"],
                "removed_records": deduplication["removed_records"],
            },
            "hash_leakage": {
                "duplicate_count": leakage["duplicate_count"],
                "cross_split_count": leakage["count"],
            },
            "split": split_summary,
            "validation": validation,
            "augmentation": augmentation_evidence,
            "data_yaml_created": data_yaml.is_file(),
            "robust_data_yaml_created": robust_yaml.is_file(),
            "robust_validation": robust_validation,
            "robust_storage": robust_summary,
        }
        output = PROJECT_ROOT / "results" / "offline_smoke_test.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({"status": result["status"], "output": str(output)}, indent=2))
        return result


if __name__ == "__main__":
    main()
