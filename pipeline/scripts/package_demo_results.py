"""Package a complete, explicitly provisional Strong DEMO evidence bundle."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.result_validation import write_demo_gate_report
from src.train_models import experiment_run_name, experiment_specs


ARCHIVE_ROOT = "BongoScan_AI_STRONG_DEMO_Results_V2_2"
NOTICE = """BongoScan AI — STRONG DEMO RESULTS

This package contains provisional course-demonstration evidence produced from
RUN_MODE=DEMO. It is not a FULL experiment, publication result, or paper-level
claim. The benchmark uses a deterministic 600-image subset, ten training epochs
per experiment, and the same held-out DEMO test images for clean and all 21
noise/severity conditions.
"""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_files(root: Path) -> Iterable[Path]:
    excluded_names = {"kaggle.json", ".env"}
    excluded_parts = {
        "__pycache__",
        ".ipynb_checkpoints",
        "temporary_noisy_test",
        "ultralytics",
    }
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if path.name in excluded_names or any(part in excluded_parts for part in relative.parts):
            continue
        yield path


def _write_reproducible(archive: zipfile.ZipFile, name: str, payload: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    archive.writestr(info, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def package_demo_results(
    state_root: str | Path,
    output_zip: str | Path | None = None,
) -> Path:
    state = Path(state_root).expanduser().resolve()
    results = state / "results" / "demo"
    runs = state / "runs" / "demo" / "bongoscan"
    outputs = state / "outputs" / "demo"
    logs = state / "logs" / "demo"
    metrics_csv = results / "metrics_demo_clean_noisy.csv"
    class_csv = results / "per_class_ap_demo.csv"
    gate_path = results / "demo_gate.json"
    gate = write_demo_gate_report(metrics_csv, class_csv, gate_path)
    if gate["status"] != "passed":
        raise RuntimeError(f"Strong DEMO package blocked: {gate['reason']}")

    with metrics_csv.open(newline="", encoding="utf-8") as handle:
        metric_rows = list(csv.DictReader(handle))

    selected: list[tuple[Path, str]] = []
    for source_root, archive_branch in (
        (results, "results"),
        (outputs, "outputs"),
        (logs, "logs"),
    ):
        if source_root.is_dir():
            selected.extend(
                (
                    path,
                    f"{ARCHIVE_ROOT}/{archive_branch}/{path.relative_to(source_root).as_posix()}",
                )
                for path in _safe_files(source_root)
            )

    for spec in experiment_specs("DEMO"):
        run_name = experiment_run_name(spec, "DEMO")
        run_dir = runs / run_name
        manifest_path = run_dir / "experiment_manifest.json"
        best_path = run_dir / "weights" / "best.pt"
        if not manifest_path.is_file() or not best_path.is_file():
            raise FileNotFoundError(
                f"Strong DEMO requires {spec.experiment_id} manifest and best.pt"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "completed" or manifest.get("run_mode") != "DEMO":
            raise RuntimeError(f"{spec.experiment_id} is not a completed DEMO run")
        best_hash = _sha256(best_path)
        if manifest.get("best_checkpoint_sha256") != best_hash:
            raise RuntimeError(f"{spec.experiment_id} best.pt hash does not match its manifest")
        metric_hashes = {
            str(row.get("checkpoint_sha256", "")).strip().lower()
            for row in metric_rows
            if row.get("model_id") == spec.experiment_id
        }
        if metric_hashes != {best_hash}:
            raise RuntimeError(
                f"{spec.experiment_id} DEMO metrics do not all belong to packaged best.pt"
            )
        selected.extend(
            [
                (
                    manifest_path,
                    f"{ARCHIVE_ROOT}/runs/{run_name}/experiment_manifest.json",
                ),
                (best_path, f"{ARCHIVE_ROOT}/runs/{run_name}/weights/best.pt"),
            ]
        )
        history = run_dir / "results.csv"
        if history.is_file():
            selected.append((history, f"{ARCHIVE_ROOT}/runs/{run_name}/results.csv"))

    event_log = runs / "training_events.jsonl"
    if event_log.is_file():
        selected.append((event_log, f"{ARCHIVE_ROOT}/runs/training_events.jsonl"))

    archive_names = [archive_name for _, archive_name in selected]
    if len(archive_names) != len(set(archive_names)):
        raise RuntimeError("Strong DEMO package contains duplicate archive names")

    destination = (
        Path(output_zip).expanduser().resolve()
        if output_zip is not None
        else state / "BongoScan_AI_STRONG_DEMO_Results_V2_2.zip"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_manifest = [
        {"path": archive_name, "bytes": source.stat().st_size, "sha256": _sha256(source)}
        for source, archive_name in selected
    ]
    package_manifest = {
        "project": "BongoScan AI Final V2.2",
        "scope": "PROVISIONAL Strong DEMO course evidence; never FULL/paper evidence",
        "publication_eligible": False,
        "demo_gate": gate,
        "file_count": len(file_manifest),
        "files": file_manifest,
    }
    temporary = destination.with_name(f".{destination.name}.building")
    with zipfile.ZipFile(
        temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for source, archive_name in selected:
            _write_reproducible(archive, archive_name, source.read_bytes())
        _write_reproducible(archive, f"{ARCHIVE_ROOT}/DEMO_NOTICE.txt", NOTICE.encode("utf-8"))
        _write_reproducible(
            archive,
            f"{ARCHIVE_ROOT}/DEMO_RUNTIME_MANIFEST.json",
            json.dumps(package_manifest, indent=2, ensure_ascii=False).encode("utf-8"),
        )

    with zipfile.ZipFile(temporary) as archive:
        corrupt = archive.testzip()
        if corrupt:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Strong DEMO archive verification failed at {corrupt}")
        names = archive.namelist()
        if len(names) != len(set(names)):
            temporary.unlink(missing_ok=True)
            raise RuntimeError("Strong DEMO archive contains duplicate member names")
        for entry in file_manifest:
            payload = archive.read(entry["path"])
            if (
                len(payload) != entry["bytes"]
                or hashlib.sha256(payload).hexdigest() != entry["sha256"]
            ):
                temporary.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Strong DEMO archive hash verification failed: {entry['path']}"
                )
    temporary.replace(destination)
    return destination


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--state-root", required=True)
    parser.add_argument("--output")
    arguments = parser.parse_args()
    print(package_demo_results(arguments.state_root, arguments.output))
