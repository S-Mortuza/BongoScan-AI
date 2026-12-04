"""Package only a fully validated FULL experiment bundle, including best weights."""

from __future__ import annotations

import argparse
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

from src.result_validation import write_publication_gate_report
from src.train_models import experiment_run_name, experiment_specs


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_files(root: Path) -> Iterable[Path]:
    excluded_names = {"kaggle.json", ".env"}
    excluded_parts = {"__pycache__", ".ipynb_checkpoints", "temporary_noisy_test"}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if path.name in excluded_names or any(part in excluded_parts for part in relative.parts):
            continue
        yield path


def package_runtime_results(
    state_root: str | Path,
    output_zip: str | Path | None = None,
) -> Path:
    state = Path(state_root).expanduser().resolve()
    results = state / "results" / "full"
    runs = state / "runs" / "full" / "bongoscan"
    outputs = state / "outputs" / "full"
    metrics_csv = results / "metrics_clean_noisy.csv"
    class_csv = results / "per_class_ap.csv"
    gate_path = results / "publication_gate.json"
    gate = write_publication_gate_report(metrics_csv, class_csv, gate_path)
    if gate["status"] != "passed":
        raise RuntimeError(f"FULL result package blocked: {gate['reason']}")

    selected: list[tuple[Path, str]] = []
    for source_root, archive_root in ((results, "results"), (outputs, "outputs")):
        if source_root.is_dir():
            selected.extend(
                (path, f"BongoScan_AI_FULL_Results_V2_2/{archive_root}/{path.relative_to(source_root).as_posix()}")
                for path in _safe_files(source_root)
            )

    with metrics_csv.open(newline="", encoding="utf-8") as handle:
        metric_rows = list(csv.DictReader(handle))

    for spec in experiment_specs("FULL"):
        run_name = experiment_run_name(spec, "FULL")
        run_dir = runs / run_name
        manifest_path = run_dir / "experiment_manifest.json"
        best_path = run_dir / "weights" / "best.pt"
        if not manifest_path.is_file() or not best_path.is_file():
            raise FileNotFoundError(f"Validated FULL package requires {spec.experiment_id} manifest and best.pt")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "completed":
            raise RuntimeError(f"{spec.experiment_id} manifest is not completed")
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
                f"{spec.experiment_id} metric rows do not all belong to the packaged best.pt"
            )
        selected.extend(
            [
                (manifest_path, f"BongoScan_AI_FULL_Results_V2_2/runs/{run_name}/experiment_manifest.json"),
                (best_path, f"BongoScan_AI_FULL_Results_V2_2/runs/{run_name}/weights/best.pt"),
            ]
        )
    event_log = runs / "training_events.jsonl"
    if event_log.is_file():
        selected.append((event_log, "BongoScan_AI_FULL_Results_V2_2/runs/training_events.jsonl"))

    destination = (
        Path(output_zip).expanduser().resolve()
        if output_zip is not None
        else state / "BongoScan_AI_FULL_Results_V2_2.zip"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_manifest = [
        {"path": archive_name, "bytes": source.stat().st_size, "sha256": _sha256(source)}
        for source, archive_name in selected
    ]
    package_manifest = {
        "project": "BongoScan AI Final V2.2",
        "scope": "strictly validated FULL metrics, evidence, manifests, and best checkpoints",
        "publication_gate": gate,
        "file_count": len(file_manifest),
        "files": file_manifest,
    }
    temporary = destination.with_name(f".{destination.name}.building")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for source, archive_name in selected:
            archive.write(source, archive_name)
        archive.writestr(
            "BongoScan_AI_FULL_Results_V2_2/RUNTIME_MANIFEST.json",
            json.dumps(package_manifest, indent=2, ensure_ascii=False),
        )
    with zipfile.ZipFile(temporary) as archive:
        corrupt = archive.testzip()
        if corrupt:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Runtime archive verification failed at {corrupt}")
    temporary.replace(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-root", required=True)
    parser.add_argument("--output")
    arguments = parser.parse_args()
    print(package_runtime_results(arguments.state_root, arguments.output))


if __name__ == "__main__":
    main()
