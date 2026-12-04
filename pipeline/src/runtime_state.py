"""Cross-platform runtime storage and atomic state helpers.

The source tree is intentionally kept separate from long-running experiment
state.  Colab stores checkpoints, metrics, and logs in Google Drive; Kaggle
stores them below ``/kaggle/working`` so they are captured as notebook output;
local runs use a project-local runtime directory.  A caller may always provide
an explicit persistent root through ``BONGOSCAN_PERSISTENT_ROOT``.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .platform_utils import detect_platform, safe_run_mode


@dataclass(frozen=True)
class RuntimePaths:
    platform: str
    persistence: str
    run_mode: str
    code_root: Path
    data_root: Path
    state_root: Path
    runs_root: Path
    results_root: Path
    outputs_root: Path
    logs_root: Path

    def serializable(self) -> dict[str, str]:
        payload = asdict(self)
        return {key: str(value) if isinstance(value, Path) else value for key, value in payload.items()}


def _mount_colab_drive(mount_point: Path) -> None:
    if "google.colab" not in sys.modules:
        raise RuntimeError("Google Drive persistence is available only in Google Colab")
    from google.colab import drive

    drive.mount(str(mount_point), force_remount=False)


def configure_runtime_paths(
    project_root: str | Path,
    run_mode: str,
    persistence: str = "AUTO",
    drive_folder: str = "BongoScan_AI_Runtime_V2",
    mount_drive: bool = True,
    explicit_state_root: str | Path | None = None,
) -> RuntimePaths:
    """Resolve and create leak-resistant local-data and persistent-state paths.

    ``AUTO`` means Google Drive in Colab and the writable workspace elsewhere.
    Dataset conversion stays on the fast local disk, while checkpoints,
    metrics, logs, and qualitative outputs use ``state_root``.
    """

    code_root = Path(project_root).expanduser().resolve()
    if not (code_root / "src" / "__init__.py").is_file():
        raise FileNotFoundError(f"Invalid BongoScan project root: {code_root}")
    mode = safe_run_mode(run_mode)
    platform_name = detect_platform()
    requested = str(persistence).strip().upper()
    if requested not in {"AUTO", "DRIVE", "WORKSPACE", "CUSTOM"}:
        raise ValueError("PERSISTENCE must be AUTO, DRIVE, WORKSPACE, or CUSTOM")

    environment_root = os.environ.get("BONGOSCAN_PERSISTENT_ROOT")
    provided_root = explicit_state_root or environment_root
    if provided_root:
        state_root = Path(provided_root).expanduser().resolve()
        selected = "CUSTOM"
    else:
        selected = requested
        if selected == "AUTO":
            selected = "DRIVE" if platform_name == "colab" else "WORKSPACE"
        if selected == "CUSTOM":
            raise ValueError(
                "CUSTOM persistence requires explicit_state_root or BONGOSCAN_PERSISTENT_ROOT"
            )
        if selected == "DRIVE":
            if platform_name != "colab":
                raise RuntimeError("DRIVE persistence may only be selected in Google Colab")
            mount_point = Path("/content/drive")
            if mount_drive:
                _mount_colab_drive(mount_point)
            my_drive = mount_point / "MyDrive"
            if not my_drive.is_dir():
                raise RuntimeError("Google Drive did not mount successfully")
            state_root = my_drive / drive_folder
        elif platform_name == "kaggle":
            state_root = Path("/kaggle/working") / drive_folder
        elif platform_name == "colab":
            state_root = Path("/content") / drive_folder
        else:
            state_root = code_root / "runtime_state"

    explicit_local_root = os.environ.get("BONGOSCAN_LOCAL_ROOT")
    if explicit_local_root:
        local_root = Path(explicit_local_root).expanduser().resolve()
    elif platform_name == "kaggle":
        local_root = Path("/kaggle/working") / "BongoScan_AI_Local_V2"
    elif platform_name == "colab":
        local_root = Path("/content") / "BongoScan_AI_Local_V2"
    else:
        local_root = code_root / "runtime_local"

    paths = RuntimePaths(
        platform=platform_name,
        persistence=selected,
        run_mode=mode,
        code_root=code_root,
        data_root=local_root / "data" / mode.lower(),
        state_root=state_root,
        runs_root=state_root / "runs" / mode.lower() / "bongoscan",
        results_root=state_root / "results" / mode.lower(),
        outputs_root=state_root / "outputs" / mode.lower(),
        logs_root=state_root / "logs" / mode.lower(),
    )
    for directory in (
        paths.data_root,
        paths.runs_root,
        paths.results_root,
        paths.outputs_root,
        paths.logs_root,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    return paths


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, output)
    return output


def append_jsonl(path: str | Path, payload: dict[str, Any]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    record = dict(payload)
    record.setdefault("timestamp_utc", utc_now())
    with output.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return output


def restore_runtime_state(
    source_root: str | Path,
    destination_root: str | Path,
    allow_merge: bool = False,
) -> dict[str, int]:
    """Restore a prior Kaggle/Colab state tree without following symlinks."""

    source = Path(source_root).expanduser().resolve()
    destination = Path(destination_root).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Runtime restore source not found: {source}")
    if source == destination or source in destination.parents:
        raise ValueError("Runtime restore source and destination must be separate")
    allowed_roots = ("runs", "results", "outputs", "logs")
    existing_files = [
        path
        for root_name in allowed_roots
        for path in (destination / root_name).rglob("*")
        if path.is_file()
    ]
    if existing_files and not allow_merge:
        raise RuntimeError("Destination already contains runtime files; refusing an implicit overwrite")

    copied_files = 0
    copied_bytes = 0
    for root_name in allowed_roots:
        source_branch = source / root_name
        if not source_branch.is_dir():
            continue
        for path in sorted(source_branch.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Symlink is not allowed in runtime restore: {path}")
            if not path.is_file():
                continue
            relative = path.relative_to(source)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied_files += 1
            copied_bytes += path.stat().st_size
    return {"copied_files": copied_files, "copied_bytes": copied_bytes}
