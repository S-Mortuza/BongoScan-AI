from __future__ import annotations

import json
import hashlib
import math
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.annotation_conversion import (
    coco_bbox_to_xyxy,
    copy_or_link,
    convert_coco_to_yolo_all,
    read_yolo_labels,
    segmentation_to_xyxy,
    xyxy_to_yolo,
)
from src.claim_validation import build_claim_evidence, write_claim_evidence
from src.dataset_inspection import build_category_mapping, infer_domain, load_coco
from src.dataset_split import (
    check_hash_leakage,
    deduplicate_records_by_hash,
    materialize_split,
    split_records,
    write_dataset_yaml,
)
from src.dataset_validation import validate_dataset, validate_label_file, validate_split
from src.evaluate_models import (
    checkpoint_sha256,
    evaluate_model,
    extract_metrics,
    load_evaluation_condition,
    write_evaluation_tables,
)
from src.mobile_augmentation import (
    NOISE_TYPES,
    apply_noise,
    build_robust_training_dataset,
    perspective_matrix,
    rotation_matrix,
    transform_yolo_labels,
)
from src.visualization import create_e2_e3_claim_panels
from src.platform_utils import collect_environment, detect_platform
from src.result_validation import (
    expected_full_keys,
    validate_demo_result_bundle,
    validate_full_metric_matrix,
    validate_full_result_bundle,
    write_demo_gate_report,
    write_publication_gate_report,
)
from src.runtime_state import configure_runtime_paths, restore_runtime_state, write_json_atomic
from src.synthetic_fixture import create_synthetic_badlad
from src.train_models import (
    ExperimentSpec,
    discover_completed_runs,
    experiment_run_name,
    experiment_specs,
    train_experiment,
    training_signature,
)
from scripts.package_demo_results import package_demo_results
from scripts.package_runtime_results import package_runtime_results


class ReleaseContractTests(unittest.TestCase):
    def test_ultralytics_dependency_is_exactly_pinned(self) -> None:
        requirements = Path(__file__).resolve().parents[1] / "requirements.txt"
        lines = [
            line.strip()
            for line in requirements.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        ultralytics_lines = [line for line in lines if line.lower().startswith("ultralytics")]
        self.assertEqual(ultralytics_lines, ["ultralytics==8.4.127"])

    def test_notebook_skips_robust_builder_for_e1_e2_only_session(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        notebook = json.loads(
            (project_root / "BongoScan_AI_End_to_End_Colab_Kaggle_V2_2.ipynb").read_text(
                encoding="utf-8"
            )
        )
        source = next(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if "Cell 13 — Build compact robust data" in "".join(cell.get("source", []))
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            clean_yaml = root / "clean.yaml"
            clean_yaml.write_text("path: .\n", encoding="utf-8")
            namespace = {
                "DATA_ROOT": root,
                "RESULTS_ROOT": root / "results",
                "processed_root": root / "processed",
                "clean_data_yaml": clean_yaml,
                "EXPERIMENTS_TO_RUN": ["E1", "E2"],
                "SEED": 42,
                "DEMO_MAX_IMAGES": 600,
                "RUN_MODE": "FULL",
                "ROBUST_MAX_LONG_EDGE": 960,
                "ROBUST_JPEG_QUALITY": 82,
                "ROBUST_MAX_AUGMENTED_GIB": 12,
                "json": json,
                "validate_dataset": validate_dataset,
            }
            with patch("src.mobile_augmentation.build_robust_training_dataset") as builder:
                exec(compile(source, "notebook-cell-13", "exec"), namespace)
                builder.assert_not_called()
            self.assertEqual(namespace["robust_data_yaml"], clean_yaml)

    def test_strong_demo_uses_ten_epochs_all_severities_and_same_test_population(self) -> None:
        self.assertEqual(
            {spec.experiment_id: spec.epochs for spec in experiment_specs("DEMO")},
            {"E1": 10, "E2": 10, "E3": 10},
        )
        project_root = Path(__file__).resolve().parents[1]
        notebook = json.loads(
            (project_root / "BongoScan_AI_End_to_End_Colab_Kaggle_V2_2.ipynb").read_text(
                encoding="utf-8"
            )
        )
        source = "\n".join(
            "".join(cell.get("source", [])) for cell in notebook["cells"]
        )
        self.assertIn("DEMO_EVALUATION_MAX_IMAGES = None", source)
        self.assertNotIn("DEMO_NOISY_TEST_IMAGES", source)
        self.assertIn('severities = ["mild", "medium", "strong"]', source)
        self.assertIn(
            "max_images=DEMO_EVALUATION_MAX_IMAGES if RUN_MODE == \"DEMO\" else None",
            source,
        )


class AnnotationConversionTests(unittest.TestCase):
    def test_category_mapping_uses_names_not_source_ids(self) -> None:
        categories = [
            {"id": 88, "name": "table"},
            {"id": 3, "name": "image"},
            {"id": 100, "name": "paragraph"},
            {"id": 7, "name": "text_box"},
        ]
        self.assertEqual(build_category_mapping(categories), {88: 3, 3: 2, 100: 1, 7: 0})
        with self.assertRaises(ValueError):
            build_category_mapping(categories + [{"id": 88, "name": "unknown"}])

    def test_domain_falls_back_to_resolved_image_parent(self) -> None:
        record = {"id": 1, "file_name": "document.png"}
        self.assertEqual(
            infer_domain(record, "/dataset/images/Government Document/document.png"),
            "Government Document",
        )

    def test_bbox_and_polygon_conversion(self) -> None:
        self.assertEqual(coco_bbox_to_xyxy([10, 20, 30, 40]), (10.0, 20.0, 40.0, 60.0))
        polygon = [[10, 20, 40, 20, 40, 60, 10, 60]]
        self.assertEqual(segmentation_to_xyxy(polygon), (10.0, 20.0, 40.0, 60.0))
        label = xyxy_to_yolo(2, (10, 20, 40, 60), 100, 100)
        self.assertEqual(label[0], 2)
        self.assertAlmostEqual(label[1], 0.25)
        self.assertAlmostEqual(label[2], 0.40)
        self.assertAlmostEqual(label[3], 0.30)
        self.assertAlmostEqual(label[4], 0.40)
        self.assertIsNone(coco_bbox_to_xyxy(["bad", 1, 2, 3]))
        self.assertIsNone(segmentation_to_xyxy([[0, 0, "bad", 1, 2, 2]]))

    def test_copy_or_link_uses_symlink_when_hardlink_is_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.bin"
            destination = root / "nested" / "destination.bin"
            source.write_bytes(b"storage-safe")
            with patch("src.annotation_conversion.os.link", side_effect=OSError("cross-device")):
                copy_or_link(source, destination)
            self.assertTrue(destination.is_symlink())
            self.assertEqual(destination.read_bytes(), b"storage-safe")


class SplitAndValidationTests(unittest.TestCase):
    def test_split_is_reproducible_and_disjoint(self) -> None:
        records = [
            {"image_id": index, "image": f"image_{index}.png", "domain": f"d{index % 3}"}
            for index in range(60)
        ]
        first = split_records(records, seed=42)
        second = split_records(records, seed=42)
        self.assertEqual(first, second)
        train_ids = {item["image_id"] for item in first["train"]}
        val_ids = {item["image_id"] for item in first["val"]}
        test_ids = {item["image_id"] for item in first["test"]}
        self.assertFalse(train_ids & val_ids)
        self.assertFalse(train_ids & test_ids)
        self.assertFalse(val_ids & test_ids)

    def test_label_validation_rejects_out_of_bounds_box(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            label = Path(temporary) / "invalid.txt"
            label.write_text("0 0.95 0.50 0.20 0.20\n", encoding="utf-8")
            report = validate_label_file(label)
            self.assertTrue(report["errors"])

    def test_hash_check_reports_same_and_cross_split_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            duplicate_a = root / "a.bin"
            duplicate_b = root / "b.bin"
            unique = root / "unique.bin"
            duplicate_a.write_bytes(b"same")
            duplicate_b.write_bytes(b"same")
            unique.write_bytes(b"different")
            report = check_hash_leakage(
                {
                    "train": [{"image": str(duplicate_a)}],
                    "val": [{"image": str(duplicate_b)}],
                    "test": [{"image": str(unique)}],
                }
            )
            self.assertEqual(report["duplicate_count"], 1)
            self.assertEqual(report["count"], 1)

            deduplicated, deduplication = deduplicate_records_by_hash(
                [
                    {"image_id": 2, "image": str(duplicate_b)},
                    {"image_id": 1, "image": str(duplicate_a)},
                    {"image_id": 3, "image": str(unique)},
                ]
            )
            self.assertEqual([item["image_id"] for item in deduplicated], [1, 3])
            self.assertEqual(deduplication["removed_records"], 1)

    def test_split_validation_rejects_duplicate_image_stems(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_dir = root / "images" / "train"
            label_dir = root / "labels" / "train"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            image = Image.new("RGB", (16, 16), "white")
            image.save(image_dir / "duplicate.jpg")
            image.save(image_dir / "duplicate.png")
            (label_dir / "duplicate.txt").write_text(
                "0 0.5 0.5 0.5 0.5\n", encoding="utf-8"
            )
            report = validate_split(root, "train")
            self.assertFalse(report["valid"])
            self.assertEqual(report["duplicate_image_stems"], ["duplicate"])


class ExperimentIsolationTests(unittest.TestCase):
    def test_demo_and_full_run_names_are_isolated(self) -> None:
        spec = experiment_specs("FULL")[0]
        self.assertNotEqual(experiment_run_name(spec, "DEMO"), experiment_run_name(spec, "FULL"))
        self.assertTrue(experiment_run_name(spec, "FULL").endswith("_full"))
        environment = collect_environment()
        if detect_platform() == "local":
            self.assertTrue(
                environment["project_platform"]["workspace"].startswith("<local-project>/")
            )

    def test_result_merge_replaces_same_condition_and_keeps_other_model(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            first = [
                {
                    "run_mode": mode,
                    "model_id": model,
                    "noise_type": "clean",
                    "severity": "clean",
                    "precision": value,
                    "recall": value,
                    "f1": value,
                    "map50": value,
                    "map50_95": value,
                }
                for mode, model, value in (
                    ("FULL", "E1", 0.1),
                    ("FULL", "E2", 0.2),
                    ("DEMO", "E1", 0.9),
                )
            ]
            first_classes = [
                {
                    "run_mode": "FULL",
                    "model_id": model,
                    "noise_type": "clean",
                    "severity": "clean",
                    "class_id": class_id,
                    "ap50": 0.1,
                    "ap50_95": 0.1,
                }
                for model in ("E1", "E2")
                for class_id in range(4)
            ]
            first_classes.extend(
                {
                    "run_mode": "DEMO",
                    "model_id": "E1",
                    "noise_type": "clean",
                    "severity": "clean",
                    "class_id": class_id,
                    "ap50": 0.9,
                    "ap50_95": 0.9,
                }
                for class_id in range(4)
            )
            write_evaluation_tables(first, first_classes, output)
            replacement = [{
                "run_mode": "FULL",
                "model_id": "E1",
                "noise_type": "clean",
                "severity": "clean",
                "precision": 0.3,
                "recall": 0.3,
                "f1": 0.3,
                "map50": 0.3,
                "map50_95": 0.3,
            }]
            replacement_classes = [
                {
                    "run_mode": "FULL",
                    "model_id": "E1",
                    "noise_type": "clean",
                    "severity": "clean",
                    "class_id": class_id,
                    "ap50": 0.3,
                    "ap50_95": 0.3,
                }
                for class_id in range(4)
            ]
            metrics_path, class_path = write_evaluation_tables(
                replacement, replacement_classes, output
            )
            rows = metrics_path.read_text(encoding="utf-8")
            self.assertIn("0.3", rows)
            self.assertIn("E2", rows)
            self.assertIn("DEMO", rows)
            self.assertNotIn("FULL,E1,clean,clean,0.1", rows)
            loaded, class_rows = load_evaluation_condition(
                metrics_path, class_path, "FULL", "E1", "clean", "clean"
            )
            self.assertIsNotNone(loaded)
            self.assertEqual(len(class_rows), 4)
            demo_loaded, demo_class_rows = load_evaluation_condition(
                metrics_path, class_path, "DEMO", "E1", "clean", "clean"
            )
            self.assertIsNotNone(demo_loaded)
            self.assertEqual(len(demo_class_rows), 4)

            full_matrix = [
                {
                    "run_mode": "FULL",
                    "model_id": model,
                    "noise_type": noise,
                    "severity": severity,
                    "map50": 0.5,
                }
                for model, noise, severity in sorted(expected_full_keys())
            ]
            valid, reason = validate_full_metric_matrix(full_matrix)
            self.assertTrue(valid, reason)
            duplicated = full_matrix + [dict(full_matrix[0])]
            valid, reason = validate_full_metric_matrix(duplicated)
            self.assertFalse(valid)
            self.assertIn("duplicate", reason)

    def test_per_class_ap_uses_ultralytics_class_index_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "best.pt"
            checkpoint.write_bytes(b"weights")
            box = SimpleNamespace(
                mp=0.5,
                mr=0.4,
                map50=0.3,
                map=0.2,
                ap50=[0.25, 0.45],
                ap=[0.15, 0.35],
                ap_class_index=[1, 3],
            )
            metrics = SimpleNamespace(box=box)
            model = SimpleNamespace(
                names={0: "text-box", 1: "paragraph", 2: "image", 3: "table"},
                model=SimpleNamespace(parameters=lambda: []),
            )
            _, per_class = extract_metrics(metrics, model, checkpoint)
            by_id = {row["class_id"]: row for row in per_class}
            self.assertTrue(math.isnan(by_id[0]["ap50"]))
            self.assertEqual(by_id[1]["ap50"], 0.25)
            self.assertEqual(by_id[3]["ap50_95"], 0.35)

    def test_evaluation_logs_checkpoint_hash_and_resumes_condition(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "best.pt"
            checkpoint.write_bytes(b"deterministic checkpoint")
            data_yaml = root / "data.yaml"
            data_yaml.write_text("path: .\n", encoding="utf-8")

            class FakeParameter:
                def numel(self) -> int:
                    return 123

            class FakeYOLO:
                calls: list[dict[str, object]] = []

                def __init__(self, source: str) -> None:
                    self.source = source
                    self.names = {
                        0: "text-box",
                        1: "paragraph",
                        2: "image",
                        3: "table",
                    }
                    self.model = SimpleNamespace(parameters=lambda: [FakeParameter()])

                def val(self, **kwargs: object) -> object:
                    self.calls.append(dict(kwargs))
                    return SimpleNamespace(
                        box=SimpleNamespace(
                            mp=0.8,
                            mr=0.6,
                            map50=0.7,
                            map=0.5,
                            ap50=[0.71, 0.72, 0.73, 0.74],
                            ap=[0.51, 0.52, 0.53, 0.54],
                            ap_class_index=[0, 1, 2, 3],
                        )
                    )

            expected_hash = checkpoint_sha256(checkpoint)
            with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=FakeYOLO)}):
                summary, per_class = evaluate_model(
                    checkpoint,
                    data_yaml,
                    root / "results",
                    "E3",
                    condition="clean_test",
                    run_mode="FULL",
                    checkpoint_hash=expected_hash,
                    device="cpu",
                )

            self.assertEqual(summary["checkpoint_sha256"], expected_hash)
            self.assertEqual(summary["parameters"], 123)
            self.assertEqual(len(per_class), 4)
            self.assertEqual(FakeYOLO.calls[0]["split"], "test")
            self.assertTrue(FakeYOLO.calls[0]["exist_ok"])

            metrics_path, class_path = write_evaluation_tables(
                [summary], per_class, root / "results"
            )
            loaded, class_rows = load_evaluation_condition(
                metrics_path,
                class_path,
                "FULL",
                "E3",
                "clean",
                "clean",
                expected_checkpoint_sha256=expected_hash,
            )
            self.assertIsNotNone(loaded)
            self.assertEqual(len(class_rows), 4)

            stale, stale_classes = load_evaluation_condition(
                metrics_path,
                class_path,
                "FULL",
                "E3",
                "clean",
                "clean",
                expected_checkpoint_sha256="stale-hash",
            )
            self.assertIsNone(stale)
            self.assertEqual(stale_classes, [])

    def test_oom_fallback_and_completed_manifest_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            clean_yaml = root / "clean.yaml"
            robust_yaml = root / "robust.yaml"
            clean_yaml.write_text("path: .\n", encoding="utf-8")
            robust_yaml.write_text("path: .\n", encoding="utf-8")
            for split_name in ("train", "val", "test"):
                image_dir = root / "images" / split_name
                label_dir = root / "labels" / split_name
                image_dir.mkdir(parents=True, exist_ok=True)
                label_dir.mkdir(parents=True, exist_ok=True)
                (image_dir / "sample.jpg").write_bytes(b"image")
                (label_dir / "sample.txt").write_text(
                    "0 0.5 0.5 0.5 0.5\n", encoding="utf-8"
                )

            class FakeYOLO:
                calls: list[dict[str, object]] = []

                def __init__(self, source: str) -> None:
                    self.source = source

                def train(self, **kwargs: object) -> object:
                    self.calls.append(dict(kwargs))
                    if kwargs.get("batch") == 8:
                        raise RuntimeError("CUDA out of memory")
                    run_dir = Path(str(kwargs["project"])) / str(kwargs["name"])
                    weights = run_dir / "weights"
                    weights.mkdir(parents=True, exist_ok=True)
                    (weights / "best.pt").write_bytes(b"best")
                    (weights / "last.pt").write_bytes(b"last")
                    return SimpleNamespace()

            fake_module = SimpleNamespace(YOLO=FakeYOLO)
            spec = experiment_specs("DEMO")[0]
            with patch.dict(sys.modules, {"ultralytics": fake_module}):
                first = train_experiment(
                    spec,
                    clean_yaml,
                    robust_yaml,
                    root / "runs",
                    run_mode="DEMO",
                    batch=8,
                    minimum_batch=1,
                    device="cpu",
                )
                second = train_experiment(
                    spec,
                    clean_yaml,
                    robust_yaml,
                    root / "runs",
                    run_mode="DEMO",
                    batch=8,
                    minimum_batch=1,
                    device="cpu",
                )
            self.assertEqual(first["batch"], 4)
            self.assertEqual(first["attempts"], [{"batch": 8, "error": "CUDA out of memory"}])
            self.assertTrue(second["reused_completed_run"])
            self.assertEqual(len(FakeYOLO.calls), 2)

            with patch.dict(sys.modules, {"ultralytics": fake_module}):
                changed_seed = train_experiment(
                    spec,
                    clean_yaml,
                    robust_yaml,
                    root / "runs",
                    run_mode="DEMO",
                    batch=8,
                    minimum_batch=1,
                    seed=7,
                    device="cpu",
                )
            self.assertFalse(changed_seed.get("reused_completed_run", False))
            self.assertEqual(changed_seed["training_signature"]["seed"], 7)
            self.assertEqual(len(FakeYOLO.calls), 4)
            self.assertTrue(list((root / "runs").glob("*_archived_*")))
            events = (root / "runs" / "training_events.jsonl").read_text(encoding="utf-8")
            self.assertIn('"event": "oom_retry"', events)
            self.assertIn('"event": "completed"', events)

    def test_archived_checkpoint_is_recovered_and_oom_retries_same_last_pt(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            clean_yaml = root / "clean.yaml"
            robust_yaml = root / "robust.yaml"
            clean_yaml.write_text("path: .\n", encoding="utf-8")
            robust_yaml.write_text("path: .\n", encoding="utf-8")
            for split_name in ("train", "val", "test"):
                image_dir = root / "images" / split_name
                label_dir = root / "labels" / split_name
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                (image_dir / "sample.jpg").write_bytes(b"image")
                (label_dir / "sample.txt").write_text(
                    "0 0.5 0.5 0.5 0.5\n", encoding="utf-8"
                )

            spec = experiment_specs("DEMO")[0]
            runs = root / "runs"
            run_name = experiment_run_name(spec, "DEMO")
            canonical = runs / run_name
            canonical.mkdir(parents=True)
            write_json_atomic(
                canonical / "experiment_manifest.json",
                {"status": "running", "run_mode": "DEMO", "training_signature": {"bad": True}},
            )
            signature = training_signature(
                spec,
                clean_yaml,
                image_size=640,
                batch=8,
                minimum_batch=1,
                patience=20,
                seed=42,
            )
            archived = runs / f"{run_name}_archived_manual"
            (archived / "weights").mkdir(parents=True)
            (archived / "weights" / "last.pt").write_bytes(b"safe-resume-checkpoint")
            write_json_atomic(
                archived / "experiment_manifest.json",
                {
                    "status": "running",
                    "run_mode": "DEMO",
                    "training_signature": signature,
                    "batch": 8,
                    "attempts": [],
                    "updated_utc": "2026-08-24T01:00:00+00:00",
                },
            )

            class FakeYOLO:
                calls: list[dict[str, object]] = []
                sources: list[str] = []

                def __init__(self, source: str) -> None:
                    self.sources.append(source)

                def train(self, **kwargs: object) -> object:
                    self.calls.append(dict(kwargs))
                    if kwargs.get("batch") == 8:
                        raise RuntimeError("CUDA out of memory")
                    weights = canonical / "weights"
                    weights.mkdir(parents=True, exist_ok=True)
                    (weights / "best.pt").write_bytes(b"best")
                    return SimpleNamespace()

            with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=FakeYOLO)}):
                record = train_experiment(
                    spec,
                    clean_yaml,
                    robust_yaml,
                    runs,
                    run_mode="DEMO",
                    batch=8,
                    minimum_batch=1,
                    device="cpu",
                )

            self.assertEqual(record["status"], "completed")
            self.assertEqual(record["batch"], 4)
            self.assertEqual([call["batch"] for call in FakeYOLO.calls], [8, 4])
            self.assertTrue(all(call.get("resume") is True for call in FakeYOLO.calls))
            expected_last = str(canonical / "weights" / "last.pt")
            self.assertEqual(FakeYOLO.sources, [expected_last, expected_last])
            self.assertFalse(archived.exists())
            self.assertTrue(list(runs.glob(f"{run_name}_archived_*")))
            events = (runs / "training_events.jsonl").read_text(encoding="utf-8")
            self.assertIn('"event": "recovered_compatible_archive"', events)
            self.assertIn('"event": "oom_resume_retry"', events)

    def test_discover_completed_runs_checks_signature_and_checkpoint_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            clean_yaml = root / "clean.yaml"
            robust_yaml = root / "robust.yaml"
            clean_yaml.write_text("path: .\n", encoding="utf-8")
            robust_yaml.write_text("path: .\n", encoding="utf-8")
            for split_name in ("train", "val", "test"):
                image_dir = root / "images" / split_name
                label_dir = root / "labels" / split_name
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                (image_dir / "sample.jpg").write_bytes(b"image")
                (label_dir / "sample.txt").write_text(
                    "0 0.5 0.5 0.5 0.5\n", encoding="utf-8"
                )

            class FakeYOLO:
                def __init__(self, source: str) -> None:
                    self.source = source

                def train(self, **kwargs: object) -> object:
                    run_dir = Path(str(kwargs["project"])) / str(kwargs["name"])
                    weights = run_dir / "weights"
                    weights.mkdir(parents=True, exist_ok=True)
                    (weights / "best.pt").write_bytes(b"best")
                    (weights / "last.pt").write_bytes(b"last")
                    return SimpleNamespace()

            spec = experiment_specs("DEMO")[0]
            fake_module = SimpleNamespace(YOLO=FakeYOLO)
            with patch.dict(sys.modules, {"ultralytics": fake_module}):
                train_experiment(
                    spec,
                    clean_yaml,
                    robust_yaml,
                    root / "runs",
                    run_mode="DEMO",
                    batch=8,
                    minimum_batch=1,
                    device="cpu",
                )
                discovered, issues = discover_completed_runs(
                    "DEMO",
                    clean_yaml,
                    robust_yaml,
                    root / "runs",
                    experiment_ids=["E1"],
                )
            self.assertEqual(issues, [])
            self.assertEqual([row["spec"]["experiment_id"] for row in discovered], ["E1"])
            Path(discovered[0]["best_checkpoint"]).write_bytes(b"tampered")
            with patch.dict(sys.modules, {"ultralytics": fake_module}):
                discovered, issues = discover_completed_runs(
                    "DEMO",
                    clean_yaml,
                    robust_yaml,
                    root / "runs",
                    experiment_ids=["E1"],
                )
            self.assertEqual(discovered, [])
            self.assertIn("SHA-256 mismatch", issues[0])


class RuntimeStateTests(unittest.TestCase):
    def test_custom_runtime_paths_are_mode_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "project"
            (project / "src").mkdir(parents=True)
            (project / "src" / "__init__.py").write_text("", encoding="utf-8")
            state = root / "persistent"
            demo = configure_runtime_paths(project, "DEMO", explicit_state_root=state)
            full = configure_runtime_paths(project, "FULL", explicit_state_root=state)
            self.assertNotEqual(demo.runs_root, full.runs_root)
            self.assertTrue(demo.runs_root.is_dir())
            self.assertEqual(demo.persistence, "CUSTOM")
            self.assertEqual(full.results_root.parent.name, "results")

    def test_atomic_json_and_guarded_runtime_restore(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            destination = root / "destination"
            write_json_atomic(source / "results" / "full" / "state.json", {"ok": True})
            (source / "runs" / "full").mkdir(parents=True)
            (source / "runs" / "full" / "checkpoint.bin").write_bytes(b"checkpoint")
            restored = restore_runtime_state(source, destination)
            self.assertEqual(restored["copied_files"], 2)
            self.assertTrue((destination / "results" / "full" / "state.json").is_file())
            with self.assertRaises(RuntimeError):
                restore_runtime_state(source, destination)


class PublicationGateTests(unittest.TestCase):
    @staticmethod
    def _full_bundle() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        checkpoint_hashes = {model: (str(index + 1) * 64) for index, model in enumerate(("E1", "E2", "E3"))}
        metrics = []
        classes = []
        for model, noise, severity in sorted(expected_full_keys()):
            checkpoint_hash = checkpoint_hashes[model]
            metrics.append(
                {
                    "run_mode": "FULL",
                    "model_id": model,
                    "noise_type": noise,
                    "severity": severity,
                    "precision": 0.6,
                    "recall": 0.5,
                    "f1": 0.545,
                    "map50": 0.55,
                    "map50_95": 0.35,
                    "checkpoint_sha256": checkpoint_hash,
                }
            )
            for class_id in range(4):
                classes.append(
                    {
                        "run_mode": "FULL",
                        "model_id": model,
                        "noise_type": noise,
                        "severity": severity,
                        "class_id": class_id,
                        "ap50": 0.55,
                        "ap50_95": 0.35,
                        "checkpoint_sha256": checkpoint_hash,
                    }
                )
        return metrics, classes

    def test_exact_full_bundle_passes_and_hash_mismatch_blocks(self) -> None:
        metrics, classes = self._full_bundle()
        valid, reason = validate_full_result_bundle(metrics, classes)
        self.assertTrue(valid, reason)
        tampered = [dict(row) for row in classes]
        tampered[0]["checkpoint_sha256"] = "f" * 64
        valid, reason = validate_full_result_bundle(metrics, tampered)
        self.assertFalse(valid)
        self.assertIn("checkpoint hash differs", reason)

    def test_mixed_checkpoints_for_one_model_are_blocked(self) -> None:
        metrics, classes = self._full_bundle()
        target = next(
            row
            for row in metrics
            if row["model_id"] == "E2" and row["noise_type"] == "motion_blur"
        )
        target_hash = "f" * 64
        target["checkpoint_sha256"] = target_hash
        for row in classes:
            if (
                row["model_id"],
                row["noise_type"],
                row["severity"],
            ) == (target["model_id"], target["noise_type"], target["severity"]):
                row["checkpoint_sha256"] = target_hash
        valid, reason = validate_full_result_bundle(metrics, classes)
        self.assertFalse(valid)
        self.assertIn("exactly one checkpoint", reason)

    def test_strong_demo_gate_is_complete_but_never_publication_evidence(self) -> None:
        import csv

        metrics, classes = self._full_bundle()
        for row in metrics + classes:
            row["run_mode"] = "DEMO"
        valid, reason = validate_demo_result_bundle(metrics, classes)
        self.assertTrue(valid, reason)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metrics_path = root / "metrics_demo_clean_noisy.csv"
            classes_path = root / "per_class_ap_demo.csv"
            for path, rows in ((metrics_path, metrics), (classes_path, classes)):
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            report = write_demo_gate_report(metrics_path, classes_path, root / "demo_gate.json")
            self.assertEqual(report["status"], "passed")
            self.assertFalse(report["publication_eligible"])
            self.assertEqual(report["evidence_scope"], "PROVISIONAL_COURSE_DEMONSTRATION")

    def test_publication_gate_file_report_counts_rows(self) -> None:
        import csv

        metrics, classes = self._full_bundle()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metrics_path = root / "metrics.csv"
            classes_path = root / "classes.csv"
            for path, rows in ((metrics_path, metrics), (classes_path, classes)):
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            report = write_publication_gate_report(metrics_path, classes_path, root / "gate.json")
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["aggregate_rows"], 66)
            self.assertEqual(report["per_class_rows"], 264)

    def test_claim_evidence_uses_full_bundle_and_can_reject_the_claim(self) -> None:
        metrics, classes = self._full_bundle()
        for row in metrics:
            if row["model_id"] == "E2":
                row["map50"] = 0.72 if row["noise_type"] == "clean" else 0.40
            elif row["model_id"] == "E3":
                row["map50"] = 0.70 if row["noise_type"] == "clean" else 0.55

        evidence = build_claim_evidence(metrics, classes)
        self.assertEqual(evidence["verdict"], "supported")
        self.assertEqual(evidence["summary"]["e3_map50_condition_wins"], 21)
        self.assertTrue(all(evidence["criteria"].values()))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metrics_path = root / "metrics.csv"
            classes_path = root / "classes.csv"
            import csv

            for path, rows in ((metrics_path, metrics), (classes_path, classes)):
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            with patch.dict(os.environ, {"MPLCONFIGDIR": str(root / "matplotlib_cache")}):
                saved = write_claim_evidence(
                    metrics_path,
                    classes_path,
                    root / "claim.json",
                    root / "claim.png",
                )
            self.assertEqual(saved["verdict"], "supported")
            self.assertTrue((root / "claim.json").is_file())
            self.assertTrue((root / "claim.png").is_file())

        failed_metrics = [dict(row) for row in metrics]
        for row in failed_metrics:
            if row["model_id"] == "E3" and row["noise_type"] != "clean":
                row["map50"] = 0.35
        rejected = build_claim_evidence(failed_metrics, classes)
        self.assertEqual(rejected["verdict"], "not_supported")
        self.assertFalse(rejected["criteria"]["e3_mean_noisy_map50_higher_than_e2"])

    def test_runtime_packager_binds_metrics_to_best_weights(self) -> None:
        import csv

        metrics, classes = self._full_bundle()
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary) / "state"
            results = state / "results" / "full"
            runs = state / "runs" / "full" / "bongoscan"
            results.mkdir(parents=True)
            hashes: dict[str, str] = {}
            for spec in experiment_specs("FULL"):
                run_dir = runs / experiment_run_name(spec, "FULL")
                weights = run_dir / "weights"
                weights.mkdir(parents=True)
                payload = f"best-{spec.experiment_id}".encode("utf-8")
                best = weights / "best.pt"
                best.write_bytes(payload)
                digest = hashlib.sha256(payload).hexdigest()
                hashes[spec.experiment_id] = digest
                (run_dir / "experiment_manifest.json").write_text(
                    json.dumps(
                        {
                            "status": "completed",
                            "run_mode": "FULL",
                            "best_checkpoint_sha256": digest,
                        }
                    ),
                    encoding="utf-8",
                )
            for row in metrics:
                row["checkpoint_sha256"] = hashes[str(row["model_id"])]
            for row in classes:
                row["checkpoint_sha256"] = hashes[str(row["model_id"])]
            for path, rows in (
                (results / "metrics_clean_noisy.csv", metrics),
                (results / "per_class_ap.csv", classes),
            ):
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            archive = package_runtime_results(state)
            self.assertTrue(archive.is_file())
            with zipfile.ZipFile(archive) as bundle:
                self.assertIsNone(bundle.testzip())
                self.assertIn(
                    "BongoScan_AI_FULL_Results_V2_2/RUNTIME_MANIFEST.json",
                    bundle.namelist(),
                )

    def test_demo_packager_watermarks_and_binds_best_weights(self) -> None:
        import csv

        metrics, classes = self._full_bundle()
        for row in metrics + classes:
            row["run_mode"] = "DEMO"
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary) / "state"
            results = state / "results" / "demo"
            runs = state / "runs" / "demo" / "bongoscan"
            results.mkdir(parents=True)
            hashes: dict[str, str] = {}
            for spec in experiment_specs("DEMO"):
                run_dir = runs / experiment_run_name(spec, "DEMO")
                weights = run_dir / "weights"
                weights.mkdir(parents=True)
                payload = f"demo-best-{spec.experiment_id}".encode("utf-8")
                best = weights / "best.pt"
                best.write_bytes(payload)
                digest = hashlib.sha256(payload).hexdigest()
                hashes[spec.experiment_id] = digest
                (run_dir / "experiment_manifest.json").write_text(
                    json.dumps(
                        {
                            "status": "completed",
                            "run_mode": "DEMO",
                            "best_checkpoint_sha256": digest,
                        }
                    ),
                    encoding="utf-8",
                )
            for row in metrics:
                row["checkpoint_sha256"] = hashes[str(row["model_id"])]
            for row in classes:
                row["checkpoint_sha256"] = hashes[str(row["model_id"])]
            for path, rows in (
                (results / "metrics_demo_clean_noisy.csv", metrics),
                (results / "per_class_ap_demo.csv", classes),
            ):
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            archive = package_demo_results(state)
            with zipfile.ZipFile(archive) as bundle:
                self.assertIsNone(bundle.testzip())
                notice = bundle.read(
                    "BongoScan_AI_STRONG_DEMO_Results_V2_2/DEMO_NOTICE.txt"
                ).decode("utf-8")
                self.assertIn("not a FULL experiment", notice)
                self.assertIn(
                    "BongoScan_AI_STRONG_DEMO_Results_V2_2/DEMO_RUNTIME_MANIFEST.json",
                    bundle.namelist(),
                )


class GeometricAugmentationTests(unittest.TestCase):
    def test_every_noise_severity_pair_is_deterministic_and_valid(self) -> None:
        image = np.full((96, 128, 3), 180, dtype=np.uint8)
        labels = [(0, 0.50, 0.50, 0.40, 0.30)]
        for noise_type in NOISE_TYPES:
            for severity in ("mild", "medium", "strong"):
                first_image, first_labels, first_parameters = apply_noise(
                    image, labels, noise_type, severity, 12345
                )
                second_image, second_labels, second_parameters = apply_noise(
                    image, labels, noise_type, severity, 12345
                )
                self.assertTrue(np.array_equal(first_image, second_image))
                self.assertEqual(first_labels, second_labels)
                self.assertEqual(first_parameters, second_parameters)
                self.assertEqual(first_image.shape, image.shape)
                for label in first_labels:
                    self.assertIn(label[0], range(4))
                    self.assertTrue(all(0.0 <= value <= 1.0 for value in label[1:]))

    def test_rotation_transforms_box_and_keeps_normalized_coordinates(self) -> None:
        labels = [(1, 0.25, 0.50, 0.20, 0.20)]
        matrix = rotation_matrix(200, 100, 10.0)
        transformed = transform_yolo_labels(labels, matrix, 200, 100)
        self.assertEqual(len(transformed), 1)
        self.assertEqual(transformed[0][0], 1)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in transformed[0][1:]))
        self.assertNotAlmostEqual(transformed[0][1], labels[0][1])

    def test_perspective_transform_produces_valid_boxes(self) -> None:
        labels = [(3, 0.50, 0.50, 0.50, 0.40)]
        matrix = perspective_matrix(320, 240, 0.05, 42)
        transformed = transform_yolo_labels(labels, matrix, 320, 240)
        self.assertEqual(len(transformed), 1)
        self.assertTrue(0.0 < transformed[0][3] <= 1.0)
        self.assertTrue(0.0 < transformed[0][4] <= 1.0)

    def test_apply_noise_updates_rotation_boxes(self) -> None:
        image = np.full((120, 200, 3), 255, dtype=np.uint8)
        labels = [(0, 0.30, 0.50, 0.25, 0.30)]
        augmented, transformed, parameters = apply_noise(image, labels, "rotation", "medium", 123)
        self.assertEqual(augmented.shape, image.shape)
        self.assertEqual(parameters.keys(), {"angle"})
        self.assertEqual(len(transformed), 1)
        self.assertNotAlmostEqual(transformed[0][1], labels[0][1])

    def test_compact_robust_dataset_is_bounded_valid_and_resumable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture_root, annotation_path = create_synthetic_badlad(root / "fixture", 20)
            payload = load_coco(annotation_path)
            converted = convert_coco_to_yolo_all(payload, fixture_root, root / "converted")
            unique, _ = deduplicate_records_by_hash(converted["records"])
            split = split_records(unique, seed=42)
            processed = root / "processed"
            materialize_split(split, processed)
            write_dataset_yaml(processed, processed / "data.yaml")

            robust = root / "robust_compact"
            first_yaml = build_robust_training_dataset(
                processed,
                robust,
                seed=42,
                max_augmented=5,
                max_long_edge=48,
                jpeg_quality=70,
                max_augmented_bytes=10 * 1024**2,
            )
            self.assertTrue(first_yaml.is_file())
            self.assertTrue(validate_dataset(robust)["valid"])
            augmented = sorted((robust / "images" / "train").glob("*__mobile_*.jpg"))
            self.assertEqual(len(augmented), 5)
            for image_path in augmented:
                with Image.open(image_path) as image:
                    self.assertLessEqual(max(image.size), 48)

            first_summary = json.loads(
                (robust / "augmentation_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(first_summary["generated_this_call"], 5)
            self.assertEqual(first_summary["reused_this_call"], 0)
            fingerprint = (robust / "dataset_fingerprint.sha256").read_text().strip()
            self.assertEqual(len(fingerprint), 64)
            self.assertTrue(all(character in "0123456789abcdef" for character in fingerprint))

            second_yaml = build_robust_training_dataset(
                processed,
                robust,
                seed=42,
                max_augmented=5,
                max_long_edge=48,
                jpeg_quality=70,
                max_augmented_bytes=10 * 1024**2,
            )
            second_summary = json.loads(
                (robust / "augmentation_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(second_yaml, first_yaml)
            self.assertEqual(second_summary["generated_this_call"], 0)
            self.assertEqual(second_summary["reused_this_call"], 5)

            budget_limited = root / "robust_budget_limited"
            with self.assertRaises(RuntimeError):
                build_robust_training_dataset(
                    processed,
                    budget_limited,
                    seed=42,
                    max_augmented=1,
                    max_long_edge=48,
                    jpeg_quality=70,
                    max_augmented_bytes=1,
                )
            self.assertFalse(
                list((budget_limited / "images" / "train").glob("*__mobile_*.jpg"))
            )

    def test_same_input_e2_e3_claim_panels_cover_all_noise_families(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path = root / "sample.jpg"
            label_path = root / "sample.txt"
            Image.fromarray(np.full((96, 128, 3), 180, dtype=np.uint8)).save(image_path)
            label_path.write_text("0 0.5 0.5 0.4 0.3\n", encoding="utf-8")
            e2 = root / "e2.pt"
            e3 = root / "e3.pt"
            e2.write_bytes(b"e2")
            e3.write_bytes(b"e3")

            class FakeTensor:
                def __init__(self, values: object) -> None:
                    self.values = np.asarray(values)

                def detach(self) -> "FakeTensor":
                    return self

                def cpu(self) -> "FakeTensor":
                    return self

                def numpy(self) -> np.ndarray:
                    return self.values

            class FakeYOLO:
                def __init__(self, source: str) -> None:
                    self.source = source

                def predict(self, image: object, **kwargs: object) -> list[object]:
                    boxes = SimpleNamespace(
                        xyxy=FakeTensor([[30.0, 30.0, 90.0, 70.0]]),
                        cls=FakeTensor([0]),
                        conf=FakeTensor([0.9]),
                    )
                    return [SimpleNamespace(boxes=boxes)]

            with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=FakeYOLO)}):
                panels = create_e2_e3_claim_panels(
                    e2,
                    e3,
                    image_path,
                    label_path,
                    root / "panels",
                    severity="strong",
                    evidence_label="TEST EVIDENCE",
                )
            self.assertEqual(len(panels), len(NOISE_TYPES))
            self.assertTrue(all(path.is_file() and path.stat().st_size > 0 for path in panels))
            manifest = json.loads(
                (root / "panels" / "claim_visual_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["severity"], "strong")
            self.assertEqual(manifest["evidence_label"], "TEST EVIDENCE")
            self.assertEqual(len(manifest["files"]), len(NOISE_TYPES))


class EndToEndSmokeTests(unittest.TestCase):
    def test_synthetic_conversion_split_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture_root, annotation_path = create_synthetic_badlad(Path(temporary) / "fixture", 20)
            payload = load_coco(annotation_path)
            duplicate = dict(payload["annotations"][0])
            duplicate["id"] = max(item["id"] for item in payload["annotations"]) + 1
            payload["annotations"].append(duplicate)
            converted = convert_coco_to_yolo_all(payload, fixture_root, Path(temporary) / "converted")
            self.assertEqual(len(converted["records"]), 20)
            self.assertEqual(converted["rejections"]["duplicate_annotation"], 1)
            split = split_records(converted["records"], seed=42)
            processed = Path(temporary) / "processed"
            materialize_split(split, processed)
            write_dataset_yaml(processed, processed / "data.yaml")
            report = validate_dataset(processed)
            self.assertTrue(report["valid"])
            sample = next((processed / "labels" / "train").glob("*.txt"))
            self.assertEqual(len(read_yolo_labels(sample)), 4)
            self.assertTrue((processed / "data.yaml").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
