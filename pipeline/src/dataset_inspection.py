"""Dataset discovery and COCO-style BaDLAD inspection."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from . import CLASS_NAMES, CLASS_TO_ID

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
ALIASES = {
    "text-box": {"text-box", "text_box", "text box", "textbox", "textblock", "text-block"},
    "paragraph": {"paragraph", "para"},
    "image": {"image", "figure", "fig", "photo"},
    "table": {"table", "tabular"},
}


def normalized_category(name: str) -> str | None:
    clean = " ".join(name.strip().lower().replace("_", " ").replace("-", " ").split())
    for canonical, aliases in ALIASES.items():
        normalized_aliases = {
            " ".join(alias.replace("_", " ").replace("-", " ").split()) for alias in aliases
        }
        if clean in normalized_aliases:
            return canonical
    return None


def discover_images(root: str | Path) -> list[Path]:
    root_path = Path(root)
    return sorted(
        path for path in root_path.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _coco_score(path: Path) -> tuple[int, int]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, OSError):
        return (0, 0)
    if not isinstance(payload, dict):
        return (0, 0)
    required = sum(key in payload for key in ("images", "annotations", "categories"))
    annotations = payload.get("annotations", [])
    return required, len(annotations) if isinstance(annotations, list) else 0


def discover_annotation_json(root: str | Path) -> Path:
    candidates = []
    for path in Path(root).rglob("*.json"):
        score = _coco_score(path)
        if score[0] == 3:
            candidates.append((score, path))
    if not candidates:
        raise FileNotFoundError("No COCO-style JSON with images, annotations, and categories was found")
    candidates.sort(key=lambda item: (item[0][1], str(item[1])), reverse=True)
    return candidates[0][1].resolve()


def load_coco(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not all(isinstance(payload.get(key), list) for key in ("images", "annotations", "categories")):
        raise ValueError("Annotation JSON is not valid COCO-style data")
    return payload


def build_category_mapping(categories: Iterable[dict[str, Any]]) -> dict[int, int]:
    source_to_target: dict[int, int] = {}
    observed: dict[str, int] = {}
    seen_source_ids: set[int] = set()
    unknown: list[str] = []
    for category in categories:
        source_id = int(category["id"])
        if source_id in seen_source_ids:
            raise ValueError(f"Duplicate source category id {source_id}")
        seen_source_ids.add(source_id)
        name = str(category.get("name", ""))
        canonical = normalized_category(name)
        if canonical is None:
            unknown.append(name)
            continue
        if canonical in observed:
            raise ValueError(f"Duplicate canonical category {canonical!r} in source categories")
        observed[canonical] = source_id
        source_to_target[source_id] = CLASS_TO_ID[canonical]
    missing = [name for name in CLASS_NAMES if name not in observed]
    if missing:
        raise ValueError(f"Missing required BaDLAD categories: {missing}; unknown categories: {unknown}")
    return source_to_target


def locate_images(
    dataset_root: str | Path,
    image_records: Iterable[dict[str, Any]],
) -> dict[int, Path]:
    root = Path(dataset_root).resolve()
    all_images = discover_images(root)
    by_basename: dict[str, list[Path]] = {}
    for path in all_images:
        by_basename.setdefault(path.name.lower(), []).append(path)

    resolved: dict[int, Path] = {}
    missing: list[str] = []
    ambiguous: list[str] = []
    for record in image_records:
        image_id = int(record["id"])
        file_name = str(record["file_name"])
        direct_candidates = [root / file_name, root / Path(file_name).name]
        found = next(
            (
                resolved
                for path in direct_candidates
                if path.is_file()
                for resolved in (path.resolve(),)
                if resolved == root or root in resolved.parents
            ),
            None,
        )
        if found is None:
            matches = by_basename.get(Path(file_name).name.lower(), [])
            if len(matches) == 1:
                found = matches[0].resolve()
            elif len(matches) > 1:
                exact_suffix = [path for path in matches if str(path).replace("\\", "/").endswith(file_name)]
                if len(exact_suffix) == 1:
                    found = exact_suffix[0].resolve()
                else:
                    ambiguous.append(file_name)
        if found is None:
            missing.append(file_name)
        else:
            resolved[image_id] = found
    if missing or ambiguous:
        raise FileNotFoundError(
            f"Could not uniquely resolve images. missing={missing[:8]}, ambiguous={ambiguous[:8]}"
        )
    return resolved


def infer_domain(record: dict[str, Any], image_path: str | Path | None = None) -> str:
    for key in ("domain", "source", "document_domain", "category"):
        if record.get(key):
            return str(record[key])
    generic = {
        "content", "data", "dataset", "datasets", "image", "images", "input",
        "kaggle", "root", "tmp", "train", "training", "test", "val", "valid",
        "validation", "workspace",
    }

    def is_known_badlad_domain(value: str) -> bool:
        normalized = " ".join(value.lower().replace("_", " ").replace("-", " ").split())
        return any(
            all(token in normalized for token in tokens)
            for tokens in (
                ("historical", "newspaper"),
                ("new", "newspaper"),
                ("government",),
                ("govt",),
                ("liberation",),
                ("property", "deed"),
                ("book",),
                ("magazine",),
                ("literature",),
            )
        )

    file_parts = list(Path(str(record.get("file_name", "unknown"))).parts[:-1])
    source_parts = list(Path(image_path).resolve().parent.parts) if image_path is not None else []
    candidates = list(reversed(file_parts)) + list(reversed(source_parts))
    for part in candidates:
        if is_known_badlad_domain(part):
            return part
    for part in reversed(file_parts):
        if part.strip().lower() not in generic and part not in {"/", "\\"}:
            return part
    if image_path is not None:
        parent = Path(image_path).resolve().parent.name
        if parent.strip().lower() not in generic and parent not in {"/", "\\"}:
            return parent
    return "unspecified"


def summarize_coco(payload: dict[str, Any]) -> dict[str, Any]:
    category_names = {int(item["id"]): str(item.get("name", "")) for item in payload["categories"]}
    object_counts = Counter(category_names.get(int(item["category_id"]), "unknown") for item in payload["annotations"])
    domain_counts = Counter(infer_domain(item) for item in payload["images"])
    return {
        "images": len(payload["images"]),
        "annotations": len(payload["annotations"]),
        "source_categories": category_names,
        "objects_by_source_category": dict(sorted(object_counts.items())),
        "images_by_domain": dict(sorted(domain_counts.items())),
    }
