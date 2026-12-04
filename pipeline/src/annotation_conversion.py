"""Safe COCO polygon/bbox conversion to four-class YOLO detection labels."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image

from .dataset_inspection import build_category_mapping, infer_domain, locate_images


def segmentation_to_xyxy(segmentation: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(segmentation, list):
        return None
    xs: list[float] = []
    ys: list[float] = []
    polygons = segmentation if segmentation and isinstance(segmentation[0], list) else [segmentation]
    for polygon in polygons:
        if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
            continue
        try:
            values = [float(value) for value in polygon]
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in values):
            continue
        xs.extend(values[0::2])
        ys.extend(values[1::2])
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def coco_bbox_to_xyxy(bbox: Sequence[float]) -> tuple[float, float, float, float] | None:
    if len(bbox) != 4:
        return None
    try:
        x, y, width, height = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (x, y, width, height)):
        return None
    if width <= 0 or height <= 0:
        return None
    return x, y, x + width, y + height


def clip_xyxy(
    box: Sequence[float], image_width: int, image_height: int
) -> tuple[float, float, float, float] | None:
    if image_width <= 0 or image_height <= 0 or len(box) != 4:
        return None
    x1, y1, x2, y2 = (float(value) for value in box)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        return None
    x1 = min(max(x1, 0.0), float(image_width))
    y1 = min(max(y1, 0.0), float(image_height))
    x2 = min(max(x2, 0.0), float(image_width))
    y2 = min(max(y2, 0.0), float(image_height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def xyxy_to_yolo(
    class_id: int,
    box: Sequence[float],
    image_width: int,
    image_height: int,
) -> tuple[int, float, float, float, float]:
    clipped = clip_xyxy(box, image_width, image_height)
    if clipped is None:
        raise ValueError("Cannot convert an invalid or zero-area box")
    x1, y1, x2, y2 = clipped
    x_center = ((x1 + x2) / 2.0) / image_width
    y_center = ((y1 + y2) / 2.0) / image_height
    width = (x2 - x1) / image_width
    height = (y2 - y1) / image_height
    return int(class_id), x_center, y_center, width, height


def yolo_to_xyxy(
    box: Sequence[float], image_width: int, image_height: int
) -> tuple[float, float, float, float]:
    if len(box) != 4:
        raise ValueError("YOLO box must contain x_center, y_center, width, height")
    x_center, y_center, width, height = (float(value) for value in box)
    x1 = (x_center - width / 2.0) * image_width
    y1 = (y_center - height / 2.0) * image_height
    x2 = (x_center + width / 2.0) * image_width
    y2 = (y_center + height / 2.0) * image_height
    return x1, y1, x2, y2


def parse_yolo_label_line(line: str) -> tuple[int, float, float, float, float]:
    fields = line.strip().split()
    if len(fields) != 5:
        raise ValueError(f"Expected five YOLO fields, got {len(fields)}")
    class_id = int(fields[0])
    values = tuple(float(value) for value in fields[1:])
    return (class_id, *values)


def read_yolo_labels(path: str | Path) -> list[tuple[int, float, float, float, float]]:
    label_path = Path(path)
    if not label_path.exists() or not label_path.read_text(encoding="utf-8").strip():
        return []
    return [
        parse_yolo_label_line(line)
        for line in label_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_yolo_labels(
    path: str | Path,
    labels: Iterable[Sequence[float]],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for label in labels:
        class_id, x_center, y_center, width, height = label
        lines.append(
            f"{int(class_id)} {float(x_center):.6f} {float(y_center):.6f} "
            f"{float(width):.6f} {float(height):.6f}"
        )
    output.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _safe_stem(value: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return clean[:120] if clean else "image"


def copy_or_link(source: str | Path, destination: str | Path) -> None:
    """Materialize a runtime file without duplicating large image bytes when possible.

    Hard links are preferred on Colab/local storage.  Kaggle input and working
    directories are commonly different filesystems, so a read-only source
    symlink is the storage-safe fallback there.  A real copy remains the final
    portable fallback for platforms that reject both link types.
    """

    source_path = Path(source).resolve()
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    if destination_path.exists() or destination_path.is_symlink():
        return
    try:
        os.link(source_path, destination_path)
    except OSError:
        try:
            os.symlink(source_path, destination_path)
        except OSError:
            shutil.copy2(source_path, destination_path)


def _image_dimensions(record: dict[str, Any], image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as image:
        return int(image.width), int(image.height)


def convert_coco_to_yolo_all(
    payload: dict[str, Any],
    dataset_root: str | Path,
    output_root: str | Path,
) -> dict[str, Any]:
    output = Path(output_root).resolve()
    all_root = output / "all"
    if all_root.exists():
        shutil.rmtree(all_root)
    image_dir = output / "all" / "images"
    label_dir = output / "all" / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    category_mapping = build_category_mapping(payload["categories"])
    image_ids = [int(record["id"]) for record in payload["images"]]
    image_id_set = set(image_ids)
    if len(image_ids) != len(image_id_set):
        raise ValueError("COCO image IDs must be unique")
    annotation_ids = [int(annotation["id"]) for annotation in payload["annotations"]]
    if len(annotation_ids) != len(set(annotation_ids)):
        raise ValueError("COCO annotation IDs must be unique")
    orphan_image_ids = sorted(
        {
            int(annotation["image_id"])
            for annotation in payload["annotations"]
            if int(annotation["image_id"]) not in image_id_set
        }
    )
    if orphan_image_ids:
        raise ValueError(f"Annotations reference unknown image IDs: {orphan_image_ids[:8]}")
    image_paths = locate_images(dataset_root, payload["images"])
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in payload["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)

    records: list[dict[str, Any]] = []
    class_counts: Counter[int] = Counter()
    domain_counts: Counter[str] = Counter()
    rejection_counts: Counter[str] = Counter()

    for image_record in sorted(payload["images"], key=lambda item: int(item["id"])):
        image_id = int(image_record["id"])
        source_image = image_paths[image_id]
        width, height = _image_dimensions(image_record, source_image)
        suffix = source_image.suffix.lower() if source_image.suffix else ".jpg"
        unique_stem = f"{image_id:08d}_{_safe_stem(Path(str(image_record['file_name'])).stem)}"
        output_image = image_dir / f"{unique_stem}{suffix}"
        output_label = label_dir / f"{unique_stem}.txt"

        labels: list[tuple[int, float, float, float, float]] = []
        seen_labels: set[tuple[int, float, float, float, float]] = set()
        for annotation in annotations_by_image.get(image_id, []):
            source_category = int(annotation["category_id"])
            if source_category not in category_mapping:
                rejection_counts["unmapped_category"] += 1
                continue
            xyxy = coco_bbox_to_xyxy(annotation.get("bbox", []))
            if xyxy is None:
                xyxy = segmentation_to_xyxy(annotation.get("segmentation"))
            clipped = clip_xyxy(xyxy, width, height) if xyxy is not None else None
            if clipped is None:
                rejection_counts["invalid_bbox"] += 1
                continue
            class_id = category_mapping[source_category]
            label = xyxy_to_yolo(class_id, clipped, width, height)
            deduplication_key = (
                int(label[0]),
                round(label[1], 8),
                round(label[2], 8),
                round(label[3], 8),
                round(label[4], 8),
            )
            if deduplication_key in seen_labels:
                rejection_counts["duplicate_annotation"] += 1
                continue
            seen_labels.add(deduplication_key)
            labels.append(label)
            class_counts[class_id] += 1

        copy_or_link(source_image, output_image)
        write_yolo_labels(output_label, labels)
        domain = infer_domain(image_record, source_image)
        domain_counts[domain] += 1
        records.append(
            {
                "image_id": image_id,
                "source_file_name": str(image_record["file_name"]),
                "source_image": str(source_image),
                "image": str(output_image),
                "label": str(output_label),
                "width": width,
                "height": height,
                "domain": domain,
                "class_ids": sorted({int(label[0]) for label in labels}),
                "object_count": len(labels),
            }
        )

    manifest = {
        "records": records,
        "class_counts": {str(key): value for key, value in sorted(class_counts.items())},
        "domain_counts": dict(sorted(domain_counts.items())),
        "rejections": dict(sorted(rejection_counts.items())),
    }
    (output / "all" / "records.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
