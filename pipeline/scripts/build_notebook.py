"""Build the reviewed Final V2.2 Colab/Kaggle notebook."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "BongoScan_AI_End_to_End_Colab_Kaggle_V2_2.ipynb"


def markdown(source: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


cells = [
    markdown(
        """# BongoScan AI — Final V2.2

**Robust Bangla Document Layout Analysis for Noisy Mobile-Captured Documents**

**Course:** CSE465.2 — Pattern Recognition and Neural Network  
**Supervisor:** Dr. Mohammad Ashrafuzzaman Khan [AzK]

| Team member | Student ID |
|---|---:|
| Sayeed Mortuza | 2311448042 |
| Md. Abu Sufian Protik | 2312234042 |
| Md Ahnaf Zaman | 2011043042 |

This is the code-only, end-to-end notebook. It keeps dataset processing isolated from persistent experiment state, supports safe checkpoint resume, merges evaluation conditions across sessions, and blocks incomplete or DEMO metrics from being treated as final findings.
"""
    ),
    markdown(
        """## Scientific contract

- Official BaDLAD classes only: **text-box, paragraph, image, table**.
- Deterministic, domain-aware 70/15/15 split with SHA-256 duplicate removal.
- Robust training augmentation reads only the training split.
- The noisy benchmark reads only the held-out test split.
- Rotation and perspective transform both pixels and bounding boxes.
- Strong DEMO uses all seven noise families at all three severities on the exact
  same held-out image set, but remains visibly provisional and publication-ineligible.
- Only an exact FULL bundle may pass the publication gate.
- The E3-vs-E2 claim uses a pre-registered 3-point clean-mAP limit and majority-of-21 noisy-condition gate.
"""
    ),
    code(
        '''# Cell 1 — Locate or safely extract Final V2.2
from __future__ import annotations

import json
import os
import stat
import sys
import zipfile
from pathlib import Path

def is_project_root(path: Path) -> bool:
    config = path / "configs" / "project.yaml"
    return (
        (path / "src" / "__init__.py").is_file()
        and config.is_file()
        and (path / "scripts" / "package_submission.py").is_file()
        and "version: Final V2.2" in config.read_text(encoding="utf-8", errors="ignore")
    )

def safe_extract_project(
    zip_path: str | Path,
    destination: str | Path,
    max_members: int = 5000,
    max_uncompressed_bytes: int = 2 * 1024**3,
) -> None:
    destination_path = Path(destination).resolve()
    destination_path.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.infolist()
        if len(members) > max_members:
            raise ValueError("ZIP contains too many members")
        if sum(member.file_size for member in members) > max_uncompressed_bytes:
            raise ValueError("ZIP expands beyond the safety limit")
        for member in members:
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"ZIP symlink is not allowed: {member.filename}")
            target = (destination_path / member.filename).resolve()
            if destination_path != target and destination_path not in target.parents:
                raise ValueError(f"Unsafe ZIP member: {member.filename}")
        archive.extractall(destination_path)

def find_project_below(root: Path) -> Path | None:
    if is_project_root(root):
        return root.resolve()
    preferred = root / "BongoScan_AI_Final_V2_2"
    if is_project_root(preferred):
        return preferred.resolve()
    for marker in sorted(root.glob("*/src/__init__.py")):
        candidate = marker.parents[1]
        if is_project_root(candidate):
            return candidate.resolve()
    return None

def locate_project() -> Path:
    current = Path.cwd().resolve()
    found = find_project_below(current)
    if found:
        return found
    search_roots = [Path("/kaggle/input"), Path("/content"), current]
    zip_candidates = []
    for root in search_roots:
        if root.exists():
            zip_candidates.extend(root.rglob("BongoScan_AI_CSE465_Final_V2_2.zip"))
    if zip_candidates:
        destination = Path("/kaggle/working" if Path("/kaggle/working").exists() else "/content")
        safe_extract_project(sorted(set(zip_candidates), key=str)[0], destination)
        found = find_project_below(destination)
        if found:
            return found
    if "google.colab" in sys.modules:
        from google.colab import files
        print("Upload BongoScan_AI_CSE465_Final_V2_2.zip")
        uploaded = files.upload()
        zip_names = sorted(name for name in uploaded if name.lower().endswith(".zip"))
        if len(zip_names) != 1:
            raise FileNotFoundError("Upload exactly one Final V2.2 project ZIP")
        destination = Path("/content")
        safe_extract_project(zip_names[0], destination)
        found = find_project_below(destination)
        if found:
            return found
    raise FileNotFoundError("Final V2.2 project folder or ZIP was not found")

PROJECT_ROOT = locate_project()
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
print("Project root:", PROJECT_ROOT)
'''
    ),
    code(
        '''# Cell 2 — User configuration (edit only this cell)
RUN_MODE = os.environ.get("BONGOSCAN_RUN_MODE", "DEMO").strip().upper()  # DEMO or FULL
EXPERIMENTS_TO_RUN = ["E1", "E2", "E3"]  # You may run one model per long session
SEED = 42

PERSISTENCE = os.environ.get("BONGOSCAN_PERSISTENCE", "AUTO")  # AUTO uses Drive in Colab
DRIVE_FOLDER = "BongoScan_AI_Runtime_V2"
# Keep the V2 runtime name intentionally: V2.2 can safely recover/resume prior V2 checkpoints.
KAGGLE_RESTORE_STATE_FROM = None  # Prior saved-output folder, if continuing on Kaggle
MANUAL_DATASET_PATH = os.environ.get("BONGOSCAN_DATASET_PATH") or None
MOBILE_DEMO_IMAGE_PATH = None  # Optional real phone photo path for the final live demonstration

OFFLINE_SMOKE = os.environ.get("BONGOSCAN_OFFLINE_SMOKE", "0") == "1"
INSTALL_DEPENDENCIES = not OFFLINE_SMOKE
TRAIN_MODELS = not OFFLINE_SMOKE
REQUIRE_GPU_FOR_TRAINING = True
RESUME_TRAINING = True
RESUME_EVALUATION = True
KEEP_TEMPORARY_NOISY_IMAGES = False
LAUNCH_INLINE_DEMO = False
DEMO_MAX_IMAGES = 600
# Fairness contract: clean and every noisy condition use the same complete
# held-out DEMO test split. Do not cap only one side of the comparison.
DEMO_EVALUATION_MAX_IMAGES = None
IMAGE_SIZE = 640
STARTING_BATCH = 8
MINIMUM_BATCH = 1
PATIENCE = 20
ROBUST_MAX_LONG_EDGE = 960
ROBUST_JPEG_QUALITY = 82
ROBUST_MAX_AUGMENTED_GIB = 12
SKIP_PACKAGING = os.environ.get("BONGOSCAN_NOTEBOOK_SKIP_PACKAGING", "0") == "1"

if RUN_MODE not in {"DEMO", "FULL"}:
    raise ValueError("RUN_MODE must be DEMO or FULL")
if not EXPERIMENTS_TO_RUN or not set(EXPERIMENTS_TO_RUN).issubset({"E1", "E2", "E3"}):
    raise ValueError("EXPERIMENTS_TO_RUN must contain E1, E2, and/or E3")
print({
    "RUN_MODE": RUN_MODE,
    "EXPERIMENTS_TO_RUN": EXPERIMENTS_TO_RUN,
    "PERSISTENCE": PERSISTENCE,
    "OFFLINE_SMOKE": OFFLINE_SMOKE,
    "TRAIN_MODELS": TRAIN_MODELS,
})
'''
    ),
    code(
        '''# Cell 3 — Install permanently pinned dependencies
import subprocess
from importlib.metadata import version

if INSTALL_DEPENDENCIES:
    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "-r",
        str(PROJECT_ROOT / "requirements.txt"),
    ])
    import ultralytics

    installed_ultralytics = version("ultralytics")
    imported_ultralytics = str(ultralytics.__version__)
    if installed_ultralytics != "8.4.127" or imported_ultralytics != "8.4.127":
        raise RuntimeError(
            "Dependency pin requires a clean runtime: "
            f"installed={installed_ultralytics}, imported={imported_ultralytics}, "
            "expected=8.4.127. Restart the runtime once, then Run all."
        )
    print("Dependencies installed; ultralytics pinned at", installed_ultralytics)
else:
    print("Offline validation: dependency installation skipped")
'''
    ),
    code(
        '''# Cell 4 — Configure persistent state and fast local data storage
from src.runtime_state import (
    configure_runtime_paths,
    restore_runtime_state,
    utc_now,
    write_json_atomic,
)

runtime = configure_runtime_paths(
    PROJECT_ROOT,
    RUN_MODE,
    persistence=PERSISTENCE,
    drive_folder=DRIVE_FOLDER,
    explicit_state_root=os.environ.get("BONGOSCAN_PERSISTENT_ROOT"),
)
if KAGGLE_RESTORE_STATE_FROM:
    restored = restore_runtime_state(
        KAGGLE_RESTORE_STATE_FROM,
        runtime.state_root,
        allow_merge=False,
    )
    print("Restored prior runtime:", restored)

DATA_ROOT = runtime.data_root
RUNS_ROOT = runtime.runs_root
RESULTS_ROOT = runtime.results_root
OUTPUTS_ROOT = runtime.outputs_root
LOGS_ROOT = runtime.logs_root
write_json_atomic(LOGS_ROOT / "runtime_paths.json", runtime.serializable())
print(json.dumps(runtime.serializable(), indent=2))
'''
    ),
    code(
        '''# Cell 5 — Seed, environment, and GPU preflight
from src.platform_utils import nvidia_smi_summary, save_environment, set_global_seed

set_global_seed(SEED)
environment = save_environment(LOGS_ROOT / "environment.json")
print(json.dumps(environment, indent=2))
print("GPU:", nvidia_smi_summary())
if TRAIN_MODELS and REQUIRE_GPU_FOR_TRAINING and not environment["project_platform"]["gpu_available"]:
    raise RuntimeError(
        "Training is enabled but no CUDA GPU is available. Enable a Colab/Kaggle GPU "
        "or set TRAIN_MODELS = False for a pipeline-only rehearsal."
    )
'''
    ),
    markdown(
        """## Dataset preparation

The converter discovers the annotation file, maps classes by category name rather than source numeric ID, converts polygons or boxes to normalized YOLO labels, removes exact duplicate images before splitting, and records every rejection.
"""
    ),
    code(
        '''# Cell 6 — Acquire BaDLAD or create the deterministic offline fixture
from src.dataset_download import resolve_dataset_path
from src.synthetic_fixture import create_synthetic_badlad

if OFFLINE_SMOKE:
    DATASET_ROOT, ANNOTATION_PATH = create_synthetic_badlad(DATA_ROOT / "synthetic_fixture", 20)
    print("Synthetic fixture is for code validation only")
else:
    DATASET_ROOT = resolve_dataset_path(MANUAL_DATASET_PATH, allow_download=True)
    ANNOTATION_PATH = None
print("Dataset root:", DATASET_ROOT)
'''
    ),
    code(
        '''# Cell 7 — Inspect COCO annotations and class mapping
from src.dataset_inspection import discover_annotation_json, load_coco, summarize_coco

ANNOTATION_PATH = Path(ANNOTATION_PATH) if ANNOTATION_PATH else discover_annotation_json(DATASET_ROOT)
coco = load_coco(ANNOTATION_PATH)
dataset_summary = summarize_coco(coco)
write_json_atomic(RESULTS_ROOT / "dataset_summary.json", dataset_summary)
print(json.dumps(dataset_summary, indent=2))
'''
    ),
    code(
        '''# Cell 8 — Convert COCO polygon/box annotations to YOLO
from src.annotation_conversion import convert_coco_to_yolo_all

conversion_root = DATA_ROOT / "converted"
conversion_manifest = convert_coco_to_yolo_all(coco, DATASET_ROOT, conversion_root)
print(json.dumps({
    "converted_images": len(conversion_manifest["records"]),
    "domains": conversion_manifest["domain_counts"],
    "rejections": conversion_manifest["rejections"],
}, indent=2))
'''
    ),
    code(
        '''# Cell 9 — Select DEMO/FULL records and remove exact duplicates
from src.dataset_split import deduplicate_records_by_hash, representative_subset

all_records = conversion_manifest["records"]
selected_candidates = (
    representative_subset(all_records, min(DEMO_MAX_IMAGES, len(all_records)), SEED)
    if RUN_MODE == "DEMO" and len(all_records) > DEMO_MAX_IMAGES
    else all_records
)
selected_records, deduplication_report = deduplicate_records_by_hash(selected_candidates)
write_json_atomic(RESULTS_ROOT / "deduplication.json", deduplication_report)
print(json.dumps({
    "before_deduplication": deduplication_report["input_records"],
    "after_deduplication": deduplication_report["kept_records"],
    "removed": deduplication_report["removed_records"],
}, indent=2))
'''
    ),
    code(
        '''# Cell 10 — Deterministic domain-aware split and materialization
from src.dataset_split import materialize_split, split_records, write_dataset_yaml

split = split_records(selected_records, seed=SEED)
processed_root = DATA_ROOT / "processed"
split_summary = materialize_split(split, processed_root)
clean_data_yaml = write_dataset_yaml(processed_root, processed_root / "data.yaml")
write_json_atomic(RESULTS_ROOT / "split_summary.json", split_summary)
print(json.dumps(split_summary, indent=2))
'''
    ),
    code(
        '''# Cell 11 — Validate pairs, labels, class coverage, and hash leakage
from src.dataset_split import check_hash_leakage
from src.dataset_validation import validate_dataset

validation_report = validate_dataset(processed_root, RESULTS_ROOT / "dataset_validation.json")
leakage_report = check_hash_leakage(split)
write_json_atomic(RESULTS_ROOT / "hash_leakage_report.json", leakage_report)
if not validation_report["valid"]:
    raise ValueError("Dataset validation failed; inspect dataset_validation.json")
if leakage_report["duplicate_count"] or leakage_report["count"]:
    raise ValueError("Duplicate image content remained after pre-split deduplication")

missing_class_coverage = {
    split_name: [name for name, count in report["class_counts"].items() if count == 0]
    for split_name, report in validation_report.items()
    if split_name in {"train", "val", "test"}
    and any(count == 0 for count in report["class_counts"].values())
}
if missing_class_coverage and RUN_MODE == "FULL":
    raise ValueError(f"FULL split lacks class coverage: {missing_class_coverage}")
if missing_class_coverage:
    print("DEMO class-coverage warning:", missing_class_coverage)
print("Dataset and leakage validation passed")
'''
    ),
    code(
        '''# Cell 12 — Visual label sanity check
from IPython.display import display
from PIL import Image
from src.visualization import create_ground_truth_grid

test_images = sorted(path for path in (processed_root / "images" / "test").glob("*") if path.is_file())
if not test_images:
    raise RuntimeError("Held-out test split is empty")
ground_truth_grid = create_ground_truth_grid(
    test_images,
    processed_root / "labels" / "test",
    OUTPUTS_ROOT / "ground_truth_samples.png",
    max_images=12,
)
display(Image.open(ground_truth_grid))
'''
    ),
    markdown(
        """## Label-aware mobile-noise robustness

Photometric changes keep boxes unchanged. Rotation and perspective apply the same matrix to image pixels and all four box corners, clip transformed boxes, and remove boxes below the visibility threshold. Robust training adds deterministic noisy copies only to `train`; validation and test stay clean.
"""
    ),
    code(
        '''# Cell 13 — Build compact robust data only when E3 is selected
from src.mobile_augmentation import NOISE_TYPES, build_robust_training_dataset

robust_root = DATA_ROOT / "robust_compact_v2_2"
if "E3" in EXPERIMENTS_TO_RUN:
    robust_data_yaml = build_robust_training_dataset(
        processed_root,
        robust_root,
        seed=SEED,
        max_augmented=DEMO_MAX_IMAGES if RUN_MODE == "DEMO" else None,
        max_long_edge=ROBUST_MAX_LONG_EDGE,
        jpeg_quality=ROBUST_JPEG_QUALITY,
        max_augmented_bytes=int(ROBUST_MAX_AUGMENTED_GIB * 1024**3),
    )
    robust_validation = validate_dataset(
        robust_root,
        RESULTS_ROOT / "robust_dataset_validation.json",
    )
    if not robust_validation["valid"]:
        raise ValueError("Robust training dataset validation failed")
    robust_storage = json.loads(
        (robust_root / "augmentation_summary.json").read_text(encoding="utf-8")
    )
    print("Compact/resumable E3 data:", json.dumps(robust_storage, indent=2))
else:
    # E1/E2 never read robust data. Avoid spending Colab disk and time on it.
    robust_data_yaml = clean_data_yaml
    print("Robust generation skipped because E3 is not selected")
'''
    ),
    code(
        '''# Cell 14 — Generate an auditable example for every noise family
from src.mobile_augmentation import augment_file

sample_image = test_images[0]
sample_label = processed_root / "labels" / "test" / f"{sample_image.stem}.txt"
noise_example_dir = OUTPUTS_ROOT / "noise_examples"
noise_records = []
for noise_type in NOISE_TYPES:
    noise_records.append(
        augment_file(
            sample_image,
            sample_label,
            noise_example_dir / f"{noise_type}_medium.jpg",
            noise_example_dir / f"{noise_type}_medium.txt",
            noise_type,
            "medium",
            SEED,
        )
    )
write_json_atomic(RESULTS_ROOT / "noise_example_manifest.json", noise_records)
print(json.dumps(noise_records, indent=2))
'''
    ),
    code(
        '''# Cell 15 — Fast unit-test gate before GPU training
subprocess.check_call([
    sys.executable,
    "-m",
    "unittest",
    "discover",
    "-s",
    str(PROJECT_ROOT / "tests"),
    "-v",
])
print("Unit-test gate passed")
'''
    ),
    markdown(
        """## Reproducible experiments

- **E1:** YOLOv8n trained on clean data.
- **E2:** YOLOv8s trained on clean data.
- **E3:** YOLOv8s trained on clean plus training-only mobile-noise data.

Each run has an isolated DEMO/FULL name, atomic manifest, event log, data/model/config fingerprint, checkpoint SHA-256, and OOM fallback down to batch size one. Colab checkpoints live in Drive by default.
"""
    ),
    code(
        '''# Cell 16 — Train or safely resume selected experiments
from src.train_models import train_matrix

session_training_records = []
if TRAIN_MODELS:
    session_training_records = train_matrix(
        RUN_MODE,
        clean_data_yaml,
        robust_data_yaml,
        RUNS_ROOT,
        experiment_ids=EXPERIMENTS_TO_RUN,
        image_size=IMAGE_SIZE,
        batch=STARTING_BATCH,
        minimum_batch=MINIMUM_BATCH,
        patience=PATIENCE,
        seed=SEED,
        device="auto",
        resume=RESUME_TRAINING,
    )
    print(json.dumps(session_training_records, indent=2))
else:
    print("Training skipped; pipeline rehearsal continues")
'''
    ),
    code(
        '''# Cell 17 — Discover verified completions needed for this session
from src.train_models import discover_completed_runs

discovery_experiment_ids = (
    ["E1", "E2", "E3"]
    if "E3" in EXPERIMENTS_TO_RUN
    else EXPERIMENTS_TO_RUN
)
training_records, discovery_issues = discover_completed_runs(
    RUN_MODE,
    clean_data_yaml,
    robust_data_yaml,
    RUNS_ROOT,
    experiment_ids=discovery_experiment_ids,
    image_size=IMAGE_SIZE,
    batch=STARTING_BATCH,
    minimum_batch=MINIMUM_BATCH,
    patience=PATIENCE,
    seed=SEED,
)
training_index = {
    "run_mode": RUN_MODE,
    "verified_experiments": [item["spec"]["experiment_id"] for item in training_records],
    "issues": discovery_issues,
    "records": training_records,
    "updated_utc": utc_now(),
}
write_json_atomic(RESULTS_ROOT / "training_index.json", training_index)
print(json.dumps({
    "verified_experiments": training_index["verified_experiments"],
    "issues": discovery_issues,
}, indent=2))
'''
    ),
    markdown(
        """## Interruption-safe evaluation

Every clean/noise/severity condition is keyed by run mode, experiment, condition, severity, and checkpoint hash. A completed valid condition is skipped on rerun; new rows replace only the same key and never overwrite other models or sessions.
"""
    ),
    code(
        '''# Cell 18 — Clean and sequential noisy-test evaluation
import shutil

from src.evaluate_models import (
    checkpoint_sha256,
    degradation_percent,
    evaluate_model,
    load_evaluation_condition,
    write_evaluation_tables,
)
from src.noisy_benchmark import generate_noisy_test_set

severities = ["mild", "medium", "strong"]
metrics_name = "metrics_demo_clean_noisy.csv" if RUN_MODE == "DEMO" else "metrics_clean_noisy.csv"
class_name = "per_class_ap_demo.csv" if RUN_MODE == "DEMO" else "per_class_ap.csv"
metrics_csv = RESULTS_ROOT / metrics_name
class_csv = RESULTS_ROOT / class_name

for training in training_records:
    model_id = training["spec"]["experiment_id"]
    checkpoint = training["best_checkpoint"]
    checkpoint_hash = checkpoint_sha256(checkpoint)
    clean_summary, clean_classes = load_evaluation_condition(
        metrics_csv,
        class_csv,
        RUN_MODE,
        model_id,
        "clean",
        "clean",
        expected_checkpoint_sha256=checkpoint_hash,
    )
    if not (RESUME_EVALUATION and clean_summary):
        clean_summary, clean_classes = evaluate_model(
            checkpoint,
            clean_data_yaml,
            RESULTS_ROOT,
            model_id,
            condition="clean_test",
            run_mode=RUN_MODE,
            checkpoint_hash=checkpoint_hash,
            image_size=IMAGE_SIZE,
        )
        clean_summary["degradation_percent"] = 0.0
        write_evaluation_tables(
            [clean_summary],
            clean_classes,
            RESULTS_ROOT,
            metrics_filename=metrics_name,
            class_filename=class_name,
            merge_existing=True,
        )
    else:
        print(f"Resume: {model_id}/clean already valid")
    clean_map50 = float(clean_summary["map50"])

    for noise_type in NOISE_TYPES:
        for severity in severities:
            existing_summary, _ = load_evaluation_condition(
                metrics_csv,
                class_csv,
                RUN_MODE,
                model_id,
                noise_type,
                severity,
                expected_checkpoint_sha256=checkpoint_hash,
            )
            if RESUME_EVALUATION and existing_summary:
                print(f"Resume: {model_id}/{noise_type}/{severity} already valid")
                continue
            noisy_yaml, _ = generate_noisy_test_set(
                processed_root,
                DATA_ROOT / "temporary_noisy_test",
                noise_type,
                severity,
                base_seed=SEED,
                max_images=DEMO_EVALUATION_MAX_IMAGES if RUN_MODE == "DEMO" else None,
                manifest_root=RESULTS_ROOT / "noisy_manifests",
            )
            noisy_summary, noisy_classes = evaluate_model(
                checkpoint,
                noisy_yaml,
                RESULTS_ROOT,
                model_id,
                condition="noisy_test",
                noise_type=noise_type,
                severity=severity,
                run_mode=RUN_MODE,
                checkpoint_hash=checkpoint_hash,
                image_size=IMAGE_SIZE,
            )
            noisy_summary["degradation_percent"] = degradation_percent(
                clean_map50,
                float(noisy_summary["map50"]),
            )
            write_evaluation_tables(
                [noisy_summary],
                noisy_classes,
                RESULTS_ROOT,
                metrics_filename=metrics_name,
                class_filename=class_name,
                merge_existing=True,
            )
            if not KEEP_TEMPORARY_NOISY_IMAGES:
                shutil.rmtree(noisy_yaml.parent, ignore_errors=True)

if not training_records:
    print("No verified checkpoint is available; no metric was fabricated")
else:
    print("Metrics:", metrics_csv)
'''
    ),
    code(
        '''# Cell 19 — Strict FULL gate and explicitly provisional Strong DEMO gate
from src.result_validation import write_demo_gate_report, write_publication_gate_report

demo_gate = None
if RUN_MODE == "FULL":
    publication_gate = write_publication_gate_report(
        RESULTS_ROOT / "metrics_clean_noisy.csv",
        RESULTS_ROOT / "per_class_ap.csv",
        RESULTS_ROOT / "publication_gate.json",
    )
else:
    demo_gate = write_demo_gate_report(
        RESULTS_ROOT / "metrics_demo_clean_noisy.csv",
        RESULTS_ROOT / "per_class_ap_demo.csv",
        RESULTS_ROOT / "demo_gate.json",
    )
    publication_gate = {
        "status": "blocked",
        "reason": "DEMO is provisional course evidence and can never become a FULL/paper result",
        "run_mode": RUN_MODE,
    }
    write_json_atomic(RESULTS_ROOT / "publication_gate.json", publication_gate)
print(json.dumps(publication_gate, indent=2))
if demo_gate is not None:
    print("Strong DEMO evidence gate:", json.dumps(demo_gate, indent=2))
'''
    ),
    code(
        '''# Cell 20 — Speed, plots, and the honest pre-registered claim verdict
from src.benchmark_speed import benchmark_checkpoint
from src.visualization import generate_result_plots

speed_records = []
if training_records:
    for training in training_records:
        model_id = training["spec"]["experiment_id"]
        speed_records.append(
            benchmark_checkpoint(
                training["best_checkpoint"],
                test_images[0],
                RESULTS_ROOT / f"speed_{model_id}.json",
                model_id=model_id,
                run_mode=RUN_MODE,
            )
        )
    plots = generate_result_plots(
        metrics_csv,
        OUTPUTS_ROOT / "plots",
        per_class_csv=class_csv,
        speed_records=speed_records,
        training_records=training_records,
    )
    print("Plots:", [str(path) for path in plots])
else:
    print("Speed and plots wait for a verified checkpoint")

claim_evidence = None
if RUN_MODE == "FULL" and publication_gate.get("status") == "passed":
    from src.claim_validation import write_claim_evidence

    claim_plot = OUTPUTS_ROOT / "plots" / "claim_E2_vs_E3.png"
    claim_evidence = write_claim_evidence(
        metrics_csv,
        class_csv,
        RESULTS_ROOT / "claim_evidence.json",
        claim_plot,
    )
    display(Image.open(claim_plot))
    print(json.dumps({
        "claim_verdict": claim_evidence["verdict"],
        "criteria": claim_evidence["criteria"],
        "summary": claim_evidence["summary"],
    }, indent=2))
else:
    print("Claim verdict remains blocked until the strict FULL bundle passes")
'''
    ),
    code(
        '''# Cell 21 — Live mobile-photo inference and same-input E2-vs-E3 proof
from src.inference import run_inference

if training_records:
    preferred = next(
        (item for item in training_records if item["spec"]["experiment_id"] == "E3"),
        training_records[0],
    )
    preferred_id = preferred["spec"]["experiment_id"]
    live_demo_image = Path(MOBILE_DEMO_IMAGE_PATH) if MOBILE_DEMO_IMAGE_PATH else test_images[0]
    if not live_demo_image.is_file():
        raise FileNotFoundError(f"Mobile demo image was not found: {live_demo_image}")
    inference_result = run_inference(
        preferred["best_checkpoint"],
        live_demo_image,
        OUTPUTS_ROOT / f"sample_inference_{preferred_id}",
    )
    display(Image.open(inference_result["annotated_image"]))
    print("OCR-ready crops:", inference_result["crops_zip"])
    if LAUNCH_INLINE_DEMO:
        from demo.app import build_demo
        build_demo(preferred["best_checkpoint"]).launch(share=False, inline=True)
else:
    print("Inference waits for a verified checkpoint")

records_by_id = {
    item["spec"]["experiment_id"]: item
    for item in training_records
}
full_claim_ready = RUN_MODE == "FULL" and publication_gate.get("status") == "passed"
if {"E2", "E3"}.issubset(records_by_id):
    from src.visualization import create_e2_e3_claim_panels

    comparison_scope = "FULL" if full_claim_ready else "DEMO_PROVISIONAL"
    comparison_panels = create_e2_e3_claim_panels(
        records_by_id["E2"]["best_checkpoint"],
        records_by_id["E3"]["best_checkpoint"],
        test_images[0],
        processed_root / "labels" / "test" / f"{test_images[0].stem}.txt",
        OUTPUTS_ROOT / "claim_demo" / comparison_scope / "E2_vs_E3",
        severity="strong",
        image_size=IMAGE_SIZE,
        seed=SEED,
        evidence_label=(
            "FULL CONTROLLED EVIDENCE"
            if full_claim_ready
            else "DEMO - PROVISIONAL, NOT A FULL/PAPER RESULT"
        ),
    )
    for panel in comparison_panels:
        if any(name in panel.name for name in ("motion_blur", "low_light", "perspective")):
            display(Image.open(panel))
    print("All seven same-input comparison panels:", [str(path) for path in comparison_panels])
    if not full_claim_ready:
        print("IMPORTANT: these panels are a provisional course demonstration, not final evidence")
else:
    print("E2-vs-E3 visual comparison waits until both checkpoints are available")
'''
    ),
    markdown(
        """## Packaging

The source package always excludes datasets, credentials, runtime caches, generated documents, and model weights. A separate, visibly provisional Strong DEMO bundle may include DEMO metrics, plots, manifests, and best weights only after its exact 66-condition aggregate and 264 per-class rows pass validation. A separate FULL runtime bundle remains publication-gated.
"""
    ),
    code(
        '''# Cell 22 — Build the reproducible code-only Final V2.2 ZIP
if SKIP_PACKAGING:
    CODE_ZIP = None
    print("Code packaging skipped during automated notebook validation")
else:
    subprocess.check_call([sys.executable, str(PROJECT_ROOT / "scripts" / "package_submission.py")])
    CODE_ZIP = PROJECT_ROOT.parent / "BongoScan_AI_CSE465_Final_V2_2.zip"
    print("Code package:", CODE_ZIP)
'''
    ),
    code(
        '''# Cell 23 — Package validated Strong DEMO or FULL results and weights
DEMO_RESULTS_ZIP = None
FULL_RESULTS_ZIP = None
if RUN_MODE == "DEMO" and demo_gate and demo_gate.get("status") == "passed":
    from scripts.package_demo_results import package_demo_results
    DEMO_RESULTS_ZIP = package_demo_results(runtime.state_root)
    print("Validated PROVISIONAL Strong DEMO package:", DEMO_RESULTS_ZIP)
elif RUN_MODE == "DEMO":
    print("Strong DEMO package remains blocked:", (demo_gate or {}).get("reason"))
elif publication_gate.get("status") == "passed":
    from scripts.package_runtime_results import package_runtime_results
    FULL_RESULTS_ZIP = package_runtime_results(runtime.state_root)
    print("Validated FULL results package:", FULL_RESULTS_ZIP)
else:
    print("FULL results package remains blocked:", publication_gate.get("reason"))

if "google.colab" in sys.modules and not SKIP_PACKAGING:
    from google.colab import files
    if CODE_ZIP is not None:
        files.download(str(CODE_ZIP))
    if DEMO_RESULTS_ZIP is not None:
        files.download(str(DEMO_RESULTS_ZIP))
    if FULL_RESULTS_ZIP is not None:
        files.download(str(FULL_RESULTS_ZIP))
'''
    ),
    markdown(
        """## Final interpretation rule

The main question is whether E3 reduces clean-to-noisy degradation relative to E2 without an unacceptable clean-test loss. Interpret mAP@0.5, mAP@0.5:0.95, per-class AP, latency/FPS, model size, and qualitative failures together. Strong DEMO numbers are course-level provisional evidence only. Synthetic mobile corruption is a controlled robustness benchmark, not a replacement for a future annotated real-phone test set, and layout detection does not itself perform Bengali OCR.
"""
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"name": OUTPUT.name, "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUTPUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
print(OUTPUT)
