"""YOLOv8 transfer-learning experiments with resume and T4-safe OOM fallback."""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from .platform_utils import resolve_device, safe_run_mode
from .runtime_state import append_jsonl, utc_now, write_json_atomic


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    model: str
    epochs: int
    robust_training: bool
    description: str


def experiment_specs(run_mode: str) -> list[ExperimentSpec]:
    mode = safe_run_mode(run_mode)
    if mode == "DEMO":
        # Ten epochs keeps the course demonstration practical on a free T4
        # while producing substantially more meaningful predictions than the
        # former three-epoch smoke rehearsal.
        epochs = {"E1": 10, "E2": 10, "E3": 10}
    else:
        epochs = {"E1": 50, "E2": 80, "E3": 80}
    return [
        ExperimentSpec("E1", "yolov8n.pt", epochs["E1"], False, "YOLOv8n clean baseline"),
        ExperimentSpec("E2", "yolov8s.pt", epochs["E2"], False, "YOLOv8s clean baseline"),
        ExperimentSpec("E3", "yolov8s.pt", epochs["E3"], True, "YOLOv8s mobile-noise robust model"),
    ]


def experiment_run_name(spec: ExperimentSpec, run_mode: str) -> str:
    """Return a mode-isolated run name so DEMO can never resume as FULL."""
    mode = safe_run_mode(run_mode).lower()
    data_kind = "robust" if spec.robust_training else "clean"
    return f"{spec.experiment_id}_{Path(spec.model).stem}_{data_kind}_{mode}"


def resolve_pretrained_model(model: str | Path) -> str:
    """Resolve an offline Kaggle/Colab weight file before allowing download."""
    requested = Path(model)
    is_explicit_path = requested.is_absolute() or requested.parent != Path(".")
    if is_explicit_path and requested.is_file():
        return str(requested.resolve())
    weights_dir = os.environ.get("BONGOSCAN_WEIGHTS_DIR")
    if weights_dir:
        candidate = Path(weights_dir).expanduser() / requested.name
        if candidate.is_file():
            return str(candidate.resolve())
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        matches = sorted(kaggle_input.rglob(requested.name))
        if matches:
            return str(matches[0].resolve())
    if requested.is_file():
        return str(requested.resolve())
    return str(model)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _installed_version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _model_fingerprint(model: str | Path) -> dict[str, str]:
    requested = Path(model)
    is_bare_model_id = not requested.is_absolute() and requested.parent == Path(".")
    if not is_bare_model_id and requested.is_file():
        resolved_requested = requested.resolve()
        return {
            "kind": "file",
            "name": resolved_requested.name,
            "sha256": _sha256(resolved_requested),
        }
    weights_dir = os.environ.get("BONGOSCAN_WEIGHTS_DIR")
    if weights_dir:
        candidate = Path(weights_dir).expanduser() / requested.name
        if candidate.is_file():
            return {"kind": "file", "name": candidate.name, "sha256": _sha256(candidate)}
    kaggle_input = Path("/kaggle/input")
    if is_bare_model_id and kaggle_input.is_dir():
        matches = sorted(kaggle_input.rglob(requested.name))
        if matches:
            return {"kind": "file", "name": matches[0].name, "sha256": _sha256(matches[0])}
    if is_bare_model_id:
        return {"kind": "ultralytics_model_id", "value": requested.name}

    resolved = resolve_pretrained_model(requested)
    path = Path(resolved)
    if path.is_file():
        return {"kind": "file", "name": path.name, "sha256": _sha256(path)}
    return {"kind": "ultralytics_model_id", "value": resolved}


def _data_fingerprint(data_yaml: Path) -> str:
    """Fingerprint training labels and image inventory without hashing every large image."""

    fingerprint_path = data_yaml.parent / "dataset_fingerprint.sha256"
    contract_path = data_yaml.parent / "build_contract.json"
    if fingerprint_path.is_file() or contract_path.is_file():
        if not fingerprint_path.is_file() or not contract_path.is_file():
            raise ValueError(
                "Compact dataset fingerprint requires both dataset_fingerprint.sha256 "
                "and build_contract.json"
            )
        declared = fingerprint_path.read_text(encoding="utf-8").strip().lower()
        if len(declared) != 64 or any(character not in "0123456789abcdef" for character in declared):
            raise ValueError("Compact dataset fingerprint must be a 64-character SHA-256")
        try:
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Compact dataset build contract is unreadable") from exc
        if not isinstance(contract, dict):
            raise ValueError("Compact dataset build contract must be a mapping")
        observed = hashlib.sha256(
            json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if observed != declared:
            raise ValueError("Compact dataset fingerprint does not match its build contract")
        return observed

    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Dataset YAML must contain a mapping: {data_yaml}")
    root_value = Path(str(payload.get("path", data_yaml.parent)))
    dataset_root = root_value if root_value.is_absolute() else data_yaml.parent / root_value
    dataset_root = dataset_root.resolve()
    canonical_payload = dict(payload)
    canonical_payload["path"] = "."

    digest = hashlib.sha256()
    digest.update(json.dumps(canonical_payload, sort_keys=True).encode("utf-8"))
    split_image_counts: dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        label_root = dataset_root / "labels" / split_name
        image_root = dataset_root / "images" / split_name
        labels = sorted(path for path in label_root.glob("*.txt") if path.is_file())
        images = sorted(path for path in image_root.glob("*") if path.is_file())
        split_image_counts[split_name] = len(images)
        if len(labels) != len(images):
            raise ValueError(
                f"Training fingerprint found unmatched images/labels in {split_name}: "
                f"images={len(images)}, labels={len(labels)}"
            )
        for label in labels:
            digest.update(f"label:{split_name}/{label.name}\0".encode("utf-8"))
            digest.update(label.read_bytes())
        for image in images:
            digest.update(
                f"image:{split_name}/{image.name}:{image.stat().st_size}\0".encode("utf-8")
            )
    if any(count == 0 for count in split_image_counts.values()):
        raise ValueError(f"Training fingerprint found an empty split: {split_image_counts}")
    return digest.hexdigest()


def training_signature(
    spec: ExperimentSpec,
    data_yaml: str | Path,
    image_size: int,
    batch: int,
    minimum_batch: int,
    patience: int,
    seed: int,
) -> dict[str, Any]:
    """Build the exact contract used to approve checkpoint reuse."""

    return {
        "spec": asdict(spec),
        "model_fingerprint": _model_fingerprint(spec.model),
        "dataset_fingerprint": _data_fingerprint(Path(data_yaml).resolve()),
        "ultralytics_version": _installed_version("ultralytics"),
        "torch_version": _installed_version("torch"),
        "image_size": int(image_size),
        "requested_batch": int(batch),
        "minimum_batch": int(minimum_batch),
        "patience": int(patience),
        "seed": int(seed),
    }


def _archive_run_directory(run_dir: Path, manifest: dict[str, Any]) -> Path:
    old_signature = manifest.get("training_signature", "legacy")
    signature_text = json.dumps(old_signature, sort_keys=True, default=str)
    tag = hashlib.sha256(signature_text.encode("utf-8")).hexdigest()[:10]
    candidate = run_dir.with_name(f"{run_dir.name}_archived_{tag}")
    counter = 2
    while candidate.exists():
        candidate = run_dir.with_name(f"{run_dir.name}_archived_{tag}_{counter}")
        counter += 1
    run_dir.rename(candidate)
    return candidate


def _read_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _manifest_has_reusable_checkpoint(run_dir: Path, manifest: dict[str, Any]) -> bool:
    status = manifest.get("status")
    if status == "completed":
        best = run_dir / "weights" / "best.pt"
        expected_hash = str(manifest.get("best_checkpoint_sha256", ""))
        return best.is_file() and bool(expected_hash) and _sha256(best) == expected_hash
    if status in {"running", "failed"}:
        last = run_dir / "weights" / "last.pt"
        return last.is_file() and last.stat().st_size > 0
    return False


def _recover_compatible_archived_run(
    run_dir: Path,
    signature: dict[str, Any],
    run_mode: str,
) -> tuple[str | None, str | None]:
    """Restore the newest exact-match archived checkpoint to its canonical run name.

    This repairs the common Colab case where a transient dependency-version change
    caused a valid interrupted run to be archived before the user could pin the
    environment.  Only an exact mode/signature match with a verifiable checkpoint
    is eligible; unrelated archives are never touched.
    """

    current_manifest = _read_manifest(run_dir / "experiment_manifest.json")
    if (
        current_manifest.get("run_mode") == run_mode
        and current_manifest.get("training_signature") == signature
        and _manifest_has_reusable_checkpoint(run_dir, current_manifest)
    ):
        return None, None

    candidates: list[tuple[str, int, Path]] = []
    for candidate in run_dir.parent.glob(f"{run_dir.name}_archived_*"):
        if not candidate.is_dir():
            continue
        manifest = _read_manifest(candidate / "experiment_manifest.json")
        if manifest.get("run_mode") != run_mode:
            continue
        if manifest.get("training_signature") != signature:
            continue
        if not _manifest_has_reusable_checkpoint(candidate, manifest):
            continue
        candidates.append(
            (
                str(manifest.get("updated_utc", "")),
                candidate.stat().st_mtime_ns,
                candidate,
            )
        )
    if not candidates:
        return None, None

    selected = max(candidates, key=lambda item: (item[0], item[1], item[2].name))[2]
    selected_name = selected.name
    displaced_name: str | None = None
    if run_dir.exists():
        displaced_name = _archive_run_directory(run_dir, current_manifest).name
    selected.rename(run_dir)
    return selected_name, displaced_name


def _clear_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        return


def train_experiment(
    spec: ExperimentSpec,
    clean_data_yaml: str | Path,
    robust_data_yaml: str | Path,
    runs_root: str | Path,
    run_mode: str = "FULL",
    image_size: int = 640,
    batch: int = 8,
    minimum_batch: int = 1,
    patience: int = 20,
    seed: int = 42,
    device: str | int = "auto",
    resume: bool = True,
) -> dict[str, Any]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is required for training. Run the dependency cell first.") from exc

    if image_size <= 0 or batch <= 0 or minimum_batch <= 0 or minimum_batch > batch:
        raise ValueError("image_size and batch sizes must be positive, with minimum_batch <= batch")
    if patience < 0 or spec.epochs <= 0:
        raise ValueError("patience must be non-negative and epochs must be positive")

    project = Path(runs_root).resolve()
    project.mkdir(parents=True, exist_ok=True)
    mode = safe_run_mode(run_mode)
    run_name = experiment_run_name(spec, mode)
    run_dir = project / run_name
    data_yaml = Path(robust_data_yaml if spec.robust_training else clean_data_yaml).resolve()
    last_checkpoint = run_dir / "weights" / "last.pt"
    best_checkpoint = run_dir / "weights" / "best.pt"
    manifest_path = run_dir / "experiment_manifest.json"
    chosen_device = resolve_device(str(device)) if device == "auto" else device
    signature = training_signature(
        spec,
        data_yaml,
        image_size=image_size,
        batch=batch,
        minimum_batch=minimum_batch,
        patience=patience,
        seed=seed,
    )
    event_log = project / "training_events.jsonl"

    recovered_archive: str | None = None
    displaced_run: str | None = None
    if resume:
        recovered_archive, displaced_run = _recover_compatible_archived_run(
            run_dir,
            signature,
            mode,
        )
        if recovered_archive:
            print(f"Recovered compatible archived checkpoint: {recovered_archive} -> {run_name}")
            append_jsonl(
                event_log,
                {
                    "event": "recovered_compatible_archive",
                    "run_mode": mode,
                    "experiment_id": spec.experiment_id,
                    "archive_name": recovered_archive,
                    "displaced_name": displaced_run,
                },
            )

    existing_manifest = _read_manifest(manifest_path)

    if resume and best_checkpoint.is_file():
        if (
            existing_manifest.get("status") == "completed"
            and existing_manifest.get("run_mode") == mode
            and existing_manifest.get("training_signature") == signature
            and existing_manifest.get("best_checkpoint_sha256") == _sha256(best_checkpoint)
        ):
            existing_manifest.update(
                {
                    "data_yaml": str(data_yaml),
                    "run_dir": str(run_dir),
                    "best_checkpoint": str(best_checkpoint),
                    "last_checkpoint": str(last_checkpoint),
                    "reused_completed_run": True,
                }
            )
            append_jsonl(
                event_log,
                {"event": "reused_completed", "run_mode": mode, "experiment_id": spec.experiment_id},
            )
            return existing_manifest

    resume_from_last = (
        resume
        and last_checkpoint.is_file()
        and existing_manifest.get("run_mode") == mode
        and existing_manifest.get("training_signature") == signature
        and existing_manifest.get("status") in {"running", "failed"}
    )
    if run_dir.exists() and not resume_from_last:
        archived_run = _archive_run_directory(run_dir, existing_manifest)
        print(f"Archived incompatible or intentionally restarted run: {archived_run}")
        append_jsonl(
            event_log,
            {
                "event": "archived_incompatible",
                "run_mode": mode,
                "experiment_id": spec.experiment_id,
                "archived_name": archived_run.name,
            },
        )

    current_batch = int(existing_manifest.get("batch", batch)) if resume_from_last else int(batch)
    current_batch = min(max(current_batch, int(minimum_batch)), int(batch))
    previous_attempts = existing_manifest.get("attempts", []) if resume_from_last else []
    attempts: list[dict[str, Any]] = (
        [dict(item) for item in previous_attempts if isinstance(item, dict)]
        if isinstance(previous_attempts, list)
        else []
    )
    while current_batch >= minimum_batch:
        _clear_cuda()
        running_record = {
            "spec": asdict(spec),
            "run_mode": mode,
            "training_signature": signature,
            "data_yaml": str(data_yaml),
            "run_dir": str(run_dir),
            "last_checkpoint": str(last_checkpoint),
            "batch": current_batch,
            "device": str(chosen_device),
            "status": "running",
            "attempts": attempts,
            "updated_utc": utc_now(),
        }
        write_json_atomic(manifest_path, running_record)
        append_jsonl(
            event_log,
            {
                "event": "resume_attempt" if resume_from_last else "training_attempt",
                "run_mode": mode,
                "experiment_id": spec.experiment_id,
                "batch": current_batch,
            },
        )
        try:
            if resume_from_last:
                model = YOLO(str(last_checkpoint))
                results = model.train(resume=True, device=chosen_device, batch=current_batch)
            else:
                model_source = resolve_pretrained_model(spec.model)
                model = YOLO(model_source)
                results = model.train(
                    data=str(data_yaml),
                    imgsz=image_size,
                    epochs=spec.epochs,
                    batch=current_batch,
                    project=str(project),
                    name=run_name,
                    exist_ok=True,
                    patience=patience,
                    seed=seed,
                    deterministic=True,
                    device=chosen_device,
                    workers=2,
                    amp=True,
                    cache=False,
                    save=True,
                    save_period=5,
                    plots=True,
                    verbose=True,
                    degrees=0.0,
                    translate=0.0,
                    scale=0.0,
                    shear=0.0,
                    perspective=0.0,
                    flipud=0.0,
                    fliplr=0.0,
                    mosaic=0.0,
                    mixup=0.0,
                    hsv_h=0.0,
                    hsv_s=0.0,
                    hsv_v=0.0,
                )
            if not best_checkpoint.is_file():
                raise RuntimeError(
                    f"Training returned without a best checkpoint: {best_checkpoint}"
                )
            record = {
                "spec": asdict(spec),
                "run_mode": mode,
                "training_signature": signature,
                "model_source": resolve_pretrained_model(spec.model),
                "data_yaml": str(data_yaml),
                "run_dir": str(run_dir),
                "best_checkpoint": str(best_checkpoint),
                "best_checkpoint_sha256": _sha256(best_checkpoint),
                "last_checkpoint": str(last_checkpoint),
                "batch": current_batch,
                "device": str(chosen_device),
                "status": "completed",
                "results_type": type(results).__name__,
                "attempts": attempts,
                "updated_utc": utc_now(),
            }
            write_json_atomic(manifest_path, record)
            append_jsonl(
                event_log,
                {
                    "event": "completed",
                    "run_mode": mode,
                    "experiment_id": spec.experiment_id,
                    "batch": current_batch,
                    "best_checkpoint_sha256": record["best_checkpoint_sha256"],
                },
            )
            return record
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or current_batch <= minimum_batch:
                failed_record = dict(running_record)
                failed_record.update({"status": "failed", "error": str(exc), "updated_utc": utc_now()})
                write_json_atomic(manifest_path, failed_record)
                append_jsonl(
                    event_log,
                    {
                        "event": "failed",
                        "run_mode": mode,
                        "experiment_id": spec.experiment_id,
                        "batch": current_batch,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
                raise
            attempts.append({"batch": current_batch, "error": "CUDA out of memory"})
            failed_record = dict(running_record)
            failed_record.update(
                {
                    "status": "failed",
                    "error": "CUDA out of memory",
                    "attempts": attempts,
                    "updated_utc": utc_now(),
                }
            )
            write_json_atomic(manifest_path, failed_record)
            event: dict[str, Any] = {
                "event": "oom_resume_retry" if resume_from_last else "oom_retry",
                "run_mode": mode,
                "experiment_id": spec.experiment_id,
                "failed_batch": current_batch,
            }
            if not resume_from_last:
                archived_run = _archive_run_directory(run_dir, failed_record)
                event["archived_name"] = archived_run.name
            append_jsonl(event_log, event)
            current_batch = max(minimum_batch, current_batch // 2)
            # A resumed checkpoint must never be discarded merely because the
            # next machine has less VRAM.  Retry the same last.pt at a smaller
            # batch.  Fresh runs retain the original archive-and-restart path.
        except Exception as exc:
            failed_record = dict(running_record)
            failed_record.update(
                {"status": "failed", "error": str(exc), "updated_utc": utc_now()}
            )
            write_json_atomic(manifest_path, failed_record)
            append_jsonl(
                event_log,
                {
                    "event": "failed",
                    "run_mode": mode,
                    "experiment_id": spec.experiment_id,
                    "batch": current_batch,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            raise
    raise RuntimeError("Training could not find a feasible batch size")


def train_matrix(
    run_mode: str,
    clean_data_yaml: str | Path,
    robust_data_yaml: str | Path,
    runs_root: str | Path,
    experiment_ids: Iterable[str] | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    mode = safe_run_mode(run_mode)
    available = experiment_specs(mode)
    requested = (
        {value.strip().upper() for value in experiment_ids if value.strip()}
        if experiment_ids is not None
        else {spec.experiment_id for spec in available}
    )
    valid_ids = {spec.experiment_id for spec in available}
    unknown = sorted(requested - valid_ids)
    if unknown:
        raise ValueError(f"Unknown experiment IDs: {unknown}; choose from {sorted(valid_ids)}")
    if not requested:
        raise ValueError("At least one experiment ID is required")
    completed = []
    for spec in available:
        if spec.experiment_id not in requested:
            continue
        completed.append(
            train_experiment(
                spec,
                clean_data_yaml=clean_data_yaml,
                robust_data_yaml=robust_data_yaml,
                runs_root=runs_root,
                run_mode=mode,
                **kwargs,
            )
        )
    return completed


def discover_completed_runs(
    run_mode: str,
    clean_data_yaml: str | Path,
    robust_data_yaml: str | Path,
    runs_root: str | Path,
    experiment_ids: Iterable[str] | None = None,
    image_size: int = 640,
    batch: int = 8,
    minimum_batch: int = 1,
    patience: int = 20,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Discover only completed checkpoints that match the current run contract.

    This is the cross-session bridge: E1, E2, and E3 may be trained in separate
    Colab sessions, but a later session will reuse a record only after checking
    its mode, dataset/model/config signature, file presence, and checkpoint hash.
    """

    mode = safe_run_mode(run_mode)
    available = experiment_specs(mode)
    requested = (
        {value.strip().upper() for value in experiment_ids if value.strip()}
        if experiment_ids is not None
        else {spec.experiment_id for spec in available}
    )
    unknown = requested - {spec.experiment_id for spec in available}
    if unknown:
        raise ValueError(f"Unknown experiment IDs: {sorted(unknown)}")

    root = Path(runs_root).resolve()
    records: list[dict[str, Any]] = []
    issues: list[str] = []
    for spec in available:
        if spec.experiment_id not in requested:
            continue
        run_dir = root / experiment_run_name(spec, mode)
        manifest_path = run_dir / "experiment_manifest.json"
        best_checkpoint = run_dir / "weights" / "best.pt"
        if not manifest_path.is_file() or not best_checkpoint.is_file():
            issues.append(f"{spec.experiment_id}: completed manifest/best.pt not found")
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            issues.append(f"{spec.experiment_id}: unreadable manifest ({type(exc).__name__})")
            continue
        data_yaml = Path(robust_data_yaml if spec.robust_training else clean_data_yaml).resolve()
        expected_signature = training_signature(
            spec,
            data_yaml,
            image_size=image_size,
            batch=batch,
            minimum_batch=minimum_batch,
            patience=patience,
            seed=seed,
        )
        if manifest.get("status") != "completed" or manifest.get("run_mode") != mode:
            issues.append(f"{spec.experiment_id}: run is not completed in {mode} mode")
            continue
        if manifest.get("training_signature") != expected_signature:
            issues.append(f"{spec.experiment_id}: saved signature does not match current configuration")
            continue
        observed_hash = _sha256(best_checkpoint)
        if manifest.get("best_checkpoint_sha256") != observed_hash:
            issues.append(f"{spec.experiment_id}: best.pt SHA-256 mismatch")
            continue
        verified = dict(manifest)
        verified.update(
            {
                "data_yaml": str(data_yaml),
                "run_dir": str(run_dir),
                "best_checkpoint": str(best_checkpoint),
                "last_checkpoint": str(run_dir / "weights" / "last.pt"),
                "verified_completed_run": True,
            }
        )
        records.append(verified)
    return records, issues
