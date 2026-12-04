"""Create the clean, verified CSE465 submission ZIP without data or secrets."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.result_validation import validate_full_metric_matrix

OUTPUT_ZIP = PROJECT_ROOT.parent / "BongoScan_AI_CSE465_Final_V2_2.zip"
ARCHIVE_ROOT = "BongoScan_AI_Final_V2_2"

REQUIRED_FILES = (
    "BongoScan_AI_End_to_End_Colab_Kaggle_V2_2.ipynb",
    "README.md",
    "requirements.txt",
    "environment.yml",
    "configs/project.yaml",
    "configs/badlad.yaml",
    "src/__init__.py",
    "src/annotation_conversion.py",
    "src/benchmark_speed.py",
    "src/claim_validation.py",
    "src/dataset_download.py",
    "src/dataset_inspection.py",
    "src/dataset_split.py",
    "src/dataset_validation.py",
    "src/inference.py",
    "src/mobile_augmentation.py",
    "src/noisy_benchmark.py",
    "src/platform_utils.py",
    "src/result_validation.py",
    "src/runtime_state.py",
    "src/synthetic_fixture.py",
    "src/train_models.py",
    "src/evaluate_models.py",
    "src/visualization.py",
    "scripts/build_notebook.py",
    "scripts/run_smoke_test.py",
    "scripts/validate_notebook_offline.py",
    "scripts/package_submission.py",
    "scripts/package_demo_results.py",
    "scripts/package_runtime_results.py",
    "scripts/run_all_tests.py",
    "demo/app.py",
    "tests/__init__.py",
    "tests/test_pipeline.py",
)

EXCLUDED_DIRECTORY_NAMES = {
    ".git",
    ".pytest_cache",
    ".ipynb_checkpoints",
    "__pycache__",
    "data",
    "docs",
    "outputs",
    "reports",
    "runs",
    "slides",
    "runtime_local",
    "runtime_state",
}
EXCLUDED_FILENAMES = {
    ".env",
    "kaggle.json",
    "SUBMISSION_MANIFEST.json",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pt", ".onnx", ".docx", ".pdf", ".pptx"}
EXCLUDED_RELATIVE_PATHS = {
    "scripts/build_final_report.py",
    "scripts/build_final_slides.py",
}
RESULT_EVIDENCE_FILES = {
    "results/README.md",
    "results/offline_smoke_test.json",
    "results/notebook_offline_validation.json",
    "results/qa_summary.json",
}
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".json", ".txt"}
SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"(?i)(?:api[_-]?key|token|password)\s*[:=]\s*['\"][A-Za-z0-9_\-]{16,}['\"]"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
)


def _full_metrics_present() -> bool:
    path = PROJECT_ROOT / "results" / "metrics_clean_noisy.csv"
    if not path.is_file():
        return False
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    valid, _ = validate_full_metric_matrix(rows, metric_fields=("map50",))
    return valid


def _is_excluded(relative: Path) -> bool:
    if any(part in EXCLUDED_DIRECTORY_NAMES for part in relative.parts):
        return True
    if relative.name in EXCLUDED_FILENAMES or relative.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    if relative.name.endswith(".inspect.ndjson"):
        return True
    normalized = relative.as_posix()
    if normalized in EXCLUDED_RELATIVE_PATHS:
        return True
    if relative.parts and relative.parts[0] == "results" and normalized not in RESULT_EVIDENCE_FILES:
        return True
    return (
        normalized.startswith("outputs/checkpoints/")
        or normalized.startswith("outputs/temp/")
        or normalized.startswith("outputs/matplotlib_cache/")
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _scan_secrets(path: Path) -> list[str]:
    if path.suffix.lower() not in TEXT_SUFFIXES:
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [pattern.pattern for pattern in SECRET_PATTERNS if pattern.search(text)]


def _write_reproducible(archive: zipfile.ZipFile, name: str, payload: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    archive.writestr(info, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def package_submission() -> Path:
    missing = [name for name in REQUIRED_FILES if not (PROJECT_ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Required submission files are missing: {missing}")

    files = [
        path
        for path in sorted(PROJECT_ROOT.rglob("*"))
        if path.is_file() and not _is_excluded(path.relative_to(PROJECT_ROOT))
    ]
    if not files:
        raise RuntimeError("No files were selected for packaging")

    secret_hits = {
        path.relative_to(PROJECT_ROOT).as_posix(): _scan_secrets(path)
        for path in files
        if _scan_secrets(path)
    }
    if secret_hits:
        raise RuntimeError(f"Potential credentials found; package blocked: {secret_hits}")

    file_entries = [
        {
            "path": path.relative_to(PROJECT_ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in files
    ]
    tree_digest = hashlib.sha256(
        json.dumps(file_entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    manifest = {
        "project": "BongoScan AI Final V2.2",
        "course": "CSE465.2 - Pattern Recognition and Neural Network",
        "package_scope": "code-only: source, notebook, configs, tests, and QA evidence",
        "archive_format_version": 2,
        "source_tree_sha256": tree_digest,
        "experiment_status": (
            "Verified FULL metrics detected in the runtime workspace; excluded from this code-only ZIP"
            if _full_metrics_present()
            else "Experiment not run yet; offline smoke verification included"
        ),
        "file_count": len(files),
        "required_files": list(REQUIRED_FILES),
        "files": file_entries,
    }

    manifest_payload = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")
    local_manifest = PROJECT_ROOT / "SUBMISSION_MANIFEST.json"
    local_temporary = local_manifest.with_name(f".{local_manifest.name}.tmp")
    local_temporary.write_bytes(manifest_payload)
    local_temporary.replace(local_manifest)

    temporary = OUTPUT_ZIP.with_name(f".{OUTPUT_ZIP.stem}.building.zip")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            relative = path.relative_to(PROJECT_ROOT).as_posix()
            _write_reproducible(archive, f"{ARCHIVE_ROOT}/{relative}", path.read_bytes())
        _write_reproducible(
            archive,
            f"{ARCHIVE_ROOT}/SUBMISSION_MANIFEST.json",
            manifest_payload,
        )

    with zipfile.ZipFile(temporary, "r") as archive:
        corrupt = archive.testzip()
        names = archive.namelist()
        if corrupt:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Archive verification failed at {corrupt}")
        unsafe = [
            name
            for name in names
            if "kaggle.json" in name
            or Path(name).suffix.lower() in EXCLUDED_SUFFIXES
            or "/docs/" in name
            or "/reports/" in name
            or "/slides/" in name
        ]
        if unsafe:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Excluded files entered the archive: {unsafe}")
        expected_names = {
            f"{ARCHIVE_ROOT}/{entry['path']}" for entry in manifest["files"]
        } | {f"{ARCHIVE_ROOT}/SUBMISSION_MANIFEST.json"}
        if set(names) != expected_names or len(names) != len(set(names)):
            temporary.unlink(missing_ok=True)
            raise RuntimeError("Archive membership differs from the generated manifest")
        for entry in manifest["files"]:
            archive_name = f"{ARCHIVE_ROOT}/{entry['path']}"
            payload = archive.read(archive_name)
            observed_hash = hashlib.sha256(payload).hexdigest()
            if len(payload) != entry["bytes"] or observed_hash != entry["sha256"]:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(f"Archive hash verification failed: {entry['path']}")
        for required in REQUIRED_FILES:
            expected = f"{ARCHIVE_ROOT}/{required}"
            if expected not in names:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(f"Required archive entry missing: {expected}")

    temporary.replace(OUTPUT_ZIP)
    print(f"Created {OUTPUT_ZIP} with {len(files)} project files plus manifest")
    return OUTPUT_ZIP


if __name__ == "__main__":
    package_submission()
