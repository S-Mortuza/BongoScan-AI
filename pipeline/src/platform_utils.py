"""Platform detection, reproducibility, paths, and environment capture."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class PlatformInfo:
    name: str
    workspace: str
    gpu_available: bool
    gpu_name: str


def detect_platform() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or "google.colab" in sys.modules:
        return "colab"
    return "local"


def default_workspace(project_name: str = "BongoScan_AI_Final") -> Path:
    platform_name = detect_platform()
    if platform_name == "kaggle":
        return Path("/kaggle/working") / project_name
    if platform_name == "colab":
        return Path("/content") / project_name
    return Path.cwd().resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return data


def ensure_project_directories(root: str | Path) -> dict[str, Path]:
    root_path = Path(root).resolve()
    names = ("data", "runs", "results", "outputs")
    paths = {name: root_path / name for name in names}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def set_global_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        return


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def gpu_details() -> tuple[bool, str]:
    try:
        import torch

        if torch.cuda.is_available():
            return True, torch.cuda.get_device_name(0)
    except ImportError:
        return False, "CPU only"
    return False, "CPU only"


def collect_environment() -> dict[str, Any]:
    available, gpu_name = gpu_details()
    platform_name = detect_platform()
    workspace = default_workspace()
    workspace_label = (
        str(workspace)
        if platform_name in {"colab", "kaggle"}
        else f"<local-project>/{workspace.name}"
    )
    packages = [
        "torch",
        "torchvision",
        "ultralytics",
        "opencv-python-headless",
        "numpy",
        "pandas",
        "Pillow",
        "PyYAML",
        "gradio",
    ]
    info = PlatformInfo(
        name=platform_name,
        workspace=workspace_label,
        gpu_available=available,
        gpu_name=gpu_name,
    )
    return {
        "project_platform": asdict(info),
        "python": sys.version,
        "operating_system": platform.platform(),
        "packages": {name: _package_version(name) for name in packages},
    }


def save_environment(path: str | Path) -> dict[str, Any]:
    snapshot = collect_environment()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    return snapshot


def nvidia_smi_summary() -> str:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return "nvidia-smi unavailable"
    text = completed.stdout.strip()
    return text if text else "No NVIDIA GPU detected"


def resolve_device(requested: str = "auto") -> str | int:
    if requested != "auto":
        return requested
    available, _ = gpu_details()
    return 0 if available else "cpu"


def safe_run_mode(value: str) -> str:
    normalized = value.strip().upper()
    if normalized not in {"DEMO", "FULL"}:
        raise ValueError("RUN_MODE must be DEMO or FULL")
    return normalized
