"""Resolve BaDLAD data in Kaggle, Colab, or a user-supplied directory."""

from __future__ import annotations

import os
from pathlib import Path

from .dataset_inspection import IMAGE_SUFFIXES
from .platform_utils import detect_platform

KAGGLE_SLUG = "reasat/badlad-train"


def _looks_like_dataset(path: Path) -> bool:
    if not path.is_dir():
        return False
    has_json = any(
        candidate.is_file() and candidate.suffix.lower() == ".json"
        for candidate in path.rglob("*")
    )
    has_image = any(
        candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES
        for candidate in path.rglob("*")
    )
    return has_json and has_image


def find_kaggle_input() -> Path | None:
    root = Path("/kaggle/input")
    if not root.exists():
        return None
    preferred = sorted(
        [path for path in root.iterdir() if path.is_dir() and "badlad" in path.name.lower()]
    )
    for path in preferred:
        if _looks_like_dataset(path):
            return path
    for path in sorted(path for path in root.iterdir() if path.is_dir()):
        if _looks_like_dataset(path):
            return path
    return None


def download_with_kagglehub(slug: str = KAGGLE_SLUG) -> Path:
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is not installed. Run the notebook dependency cell first."
        ) from exc
    downloaded = Path(kagglehub.dataset_download(slug)).resolve()
    if not _looks_like_dataset(downloaded):
        raise RuntimeError(f"Downloaded directory does not look like BaDLAD: {downloaded}")
    return downloaded


def resolve_dataset_path(
    manual_path: str | Path | None = None,
    allow_download: bool = True,
    slug: str = KAGGLE_SLUG,
) -> Path:
    if manual_path:
        candidate = Path(manual_path).expanduser().resolve()
        if not _looks_like_dataset(candidate):
            raise FileNotFoundError(
                f"Manual dataset path must contain images and annotation JSON: {candidate}"
            )
        return candidate

    env_path = os.environ.get("BONGOSCAN_DATASET_PATH")
    if env_path:
        return resolve_dataset_path(env_path, allow_download=False, slug=slug)

    if detect_platform() == "kaggle":
        candidate = find_kaggle_input()
        if candidate is not None:
            return candidate.resolve()

    if allow_download:
        return download_with_kagglehub(slug)

    raise FileNotFoundError(
        "BaDLAD was not found. Add reasat/badlad-train as Kaggle input, set "
        "BONGOSCAN_DATASET_PATH, or enable KaggleHub download."
    )
