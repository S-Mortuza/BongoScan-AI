"""Deterministic mobile-camera noise with label-aware geometric transforms."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import yaml
from PIL import Image, ImageFilter

from . import CLASS_NAMES
from .annotation_conversion import (
    clip_xyxy,
    copy_or_link,
    read_yolo_labels,
    write_yolo_labels,
    xyxy_to_yolo,
    yolo_to_xyxy,
)

SEVERITY_INDEX = {"mild": 0, "medium": 1, "strong": 2}
NOISE_TYPES = (
    "gaussian_blur",
    "motion_blur",
    "low_light",
    "shadow",
    "rotation",
    "perspective",
    "jpeg",
)

ROBUST_DATASET_FORMAT_VERSION = 2


def deterministic_seed(base_seed: int, identity: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{identity}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big", signed=False)


def noise_parameters(noise_type: str, severity: str, seed: int) -> dict[str, Any]:
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"Unsupported noise type: {noise_type}")
    if severity not in SEVERITY_INDEX:
        raise ValueError(f"Unsupported severity: {severity}")
    index = SEVERITY_INDEX[severity]
    rng = np.random.default_rng(seed)
    if noise_type == "gaussian_blur":
        return {"kernel": (3, 5, 7)[index]}
    if noise_type == "motion_blur":
        return {"length": (5, 9, 13)[index], "horizontal": bool(rng.integers(0, 2))}
    if noise_type == "low_light":
        return {"factor": (0.80, 0.60, 0.40)[index]}
    if noise_type == "shadow":
        return {
            "strength": (0.25, 0.42, 0.58)[index],
            "angle": float(rng.uniform(0.0, math.pi)),
            "offset": float(rng.uniform(-0.25, 0.25)),
        }
    if noise_type == "rotation":
        magnitude = (5.0, 10.0, 15.0)[index]
        return {"angle": magnitude if rng.random() >= 0.5 else -magnitude}
    if noise_type == "perspective":
        return {"fraction": (0.025, 0.055, 0.09)[index], "jitter_seed": seed}
    return {"quality": (75, 50, 25)[index]}


def _try_cv2() -> Any | None:
    try:
        import cv2

        return cv2
    except ImportError:
        return None


def gaussian_blur(image: np.ndarray, kernel: int) -> np.ndarray:
    cv2 = _try_cv2()
    if cv2 is not None:
        return cv2.GaussianBlur(image, (kernel, kernel), 0)
    radius = max((kernel - 1) / 2.0, 0.1)
    return np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=radius)))


def motion_blur(image: np.ndarray, length: int, horizontal: bool) -> np.ndarray:
    cv2 = _try_cv2()
    kernel = np.zeros((length, length), dtype=np.float32)
    if horizontal:
        kernel[length // 2, :] = 1.0 / length
    else:
        kernel[:, length // 2] = 1.0 / length
    if cv2 is not None:
        return cv2.filter2D(image, -1, kernel)
    pad = length // 2
    axis = 1 if horizontal else 0
    padded = np.pad(image.astype(np.float32), ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    slices = []
    for offset in range(length):
        if axis == 1:
            slices.append(padded[pad : pad + image.shape[0], offset : offset + image.shape[1]])
        else:
            slices.append(padded[offset : offset + image.shape[0], pad : pad + image.shape[1]])
    return np.clip(np.mean(slices, axis=0), 0, 255).astype(np.uint8)


def low_light(image: np.ndarray, factor: float) -> np.ndarray:
    gamma = 1.08
    normalized = np.clip(image.astype(np.float32) / 255.0, 0.0, 1.0)
    return np.clip((normalized**gamma) * factor * 255.0, 0, 255).astype(np.uint8)


def shadow(image: np.ndarray, strength: float, angle: float, offset: float) -> np.ndarray:
    height, width = image.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width]
    nx = (xx / max(width - 1, 1)) - 0.5
    ny = (yy / max(height - 1, 1)) - 0.5
    signed = nx * math.cos(angle) + ny * math.sin(angle) + offset
    softness = 0.12
    mask = np.clip((signed + softness) / (2.0 * softness), 0.0, 1.0)
    attenuation = 1.0 - strength * mask[..., None]
    return np.clip(image.astype(np.float32) * attenuation, 0, 255).astype(np.uint8)


def jpeg_compress(image: np.ndarray, quality: int) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=int(quality), optimize=False)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("RGB"))


def rotation_matrix(width: int, height: int, angle_degrees: float) -> np.ndarray:
    angle = math.radians(angle_degrees)
    cosine = math.cos(angle)
    sine = math.sin(angle)
    center_x = width / 2.0
    center_y = height / 2.0
    return np.array(
        [
            [cosine, sine, (1.0 - cosine) * center_x - sine * center_y],
            [-sine, cosine, sine * center_x + (1.0 - cosine) * center_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def compute_homography(source: np.ndarray, destination: np.ndarray) -> np.ndarray:
    if source.shape != (4, 2) or destination.shape != (4, 2):
        raise ValueError("Homography requires four source and four destination points")
    rows = []
    values = []
    for (x, y), (u, v) in zip(source, destination, strict=True):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        values.append(u)
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        values.append(v)
    coefficients = np.linalg.solve(np.asarray(rows, dtype=np.float64), np.asarray(values))
    return np.array(
        [
            [coefficients[0], coefficients[1], coefficients[2]],
            [coefficients[3], coefficients[4], coefficients[5]],
            [coefficients[6], coefficients[7], 1.0],
        ],
        dtype=np.float64,
    )


def perspective_matrix(width: int, height: int, fraction: float, seed: int) -> np.ndarray:
    source = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    scale = min(width, height) * fraction
    jitter = rng.uniform(-scale, scale, size=(4, 2))
    destination = source + jitter
    destination[:, 0] = np.clip(destination[:, 0], 0.0, width - 1.0)
    destination[:, 1] = np.clip(destination[:, 1], 0.0, height - 1.0)
    return compute_homography(source, destination)


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate([points.astype(np.float64), np.ones((len(points), 1))], axis=1)
    transformed = (matrix @ homogeneous.T).T
    denominator = transformed[:, 2:3]
    if np.any(np.abs(denominator) < 1e-12):
        raise ValueError("Geometric transform produced points at infinity")
    return transformed[:, :2] / denominator


def transform_yolo_labels(
    labels: Iterable[Sequence[float]],
    matrix: np.ndarray,
    width: int,
    height: int,
    min_visibility: float = 0.25,
) -> list[tuple[int, float, float, float, float]]:
    transformed_labels: list[tuple[int, float, float, float, float]] = []
    for label in labels:
        class_id = int(label[0])
        x1, y1, x2, y2 = yolo_to_xyxy(label[1:], width, height)
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
        warped = transform_points(corners, matrix)
        raw_box = (
            float(warped[:, 0].min()),
            float(warped[:, 1].min()),
            float(warped[:, 0].max()),
            float(warped[:, 1].max()),
        )
        raw_area = max(raw_box[2] - raw_box[0], 0.0) * max(raw_box[3] - raw_box[1], 0.0)
        clipped = clip_xyxy(raw_box, width, height)
        if clipped is None or raw_area <= 0:
            continue
        clipped_area = (clipped[2] - clipped[0]) * (clipped[3] - clipped[1])
        if clipped_area / raw_area < min_visibility:
            continue
        transformed_labels.append(xyxy_to_yolo(class_id, clipped, width, height))
    return transformed_labels


def _warp_image(image: np.ndarray, matrix: np.ndarray, perspective: bool) -> np.ndarray:
    height, width = image.shape[:2]
    cv2 = _try_cv2()
    if cv2 is not None:
        if perspective:
            return cv2.warpPerspective(
                image,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
        return cv2.warpAffine(
            image,
            matrix[:2],
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
    pil_image = Image.fromarray(image)
    inverse = np.linalg.inv(matrix)
    inverse = inverse / inverse[2, 2]
    coefficients = tuple(float(value) for value in inverse.flatten()[:8])
    return np.asarray(
        pil_image.transform(
            (width, height),
            Image.Transform.PERSPECTIVE,
            coefficients,
            resample=Image.Resampling.BILINEAR,
            fillcolor=(255, 255, 255),
        )
    )


def apply_noise(
    image: np.ndarray,
    labels: Iterable[Sequence[float]],
    noise_type: str,
    severity: str,
    seed: int,
    min_visibility: float = 0.25,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]], dict[str, Any]]:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape H x W x 3")
    labels_list = [tuple(label) for label in labels]
    parameters = noise_parameters(noise_type, severity, seed)
    height, width = image.shape[:2]

    if noise_type == "gaussian_blur":
        return gaussian_blur(image, parameters["kernel"]), labels_list, parameters
    if noise_type == "motion_blur":
        return motion_blur(image, parameters["length"], parameters["horizontal"]), labels_list, parameters
    if noise_type == "low_light":
        return low_light(image, parameters["factor"]), labels_list, parameters
    if noise_type == "shadow":
        return shadow(image, parameters["strength"], parameters["angle"], parameters["offset"]), labels_list, parameters
    if noise_type == "jpeg":
        return jpeg_compress(image, parameters["quality"]), labels_list, parameters
    if noise_type == "rotation":
        matrix = rotation_matrix(width, height, parameters["angle"])
        transformed = transform_yolo_labels(labels_list, matrix, width, height, min_visibility)
        return _warp_image(image, matrix, perspective=False), transformed, parameters
    matrix = perspective_matrix(width, height, parameters["fraction"], parameters["jitter_seed"])
    transformed = transform_yolo_labels(labels_list, matrix, width, height, min_visibility)
    return _warp_image(image, matrix, perspective=True), transformed, parameters


def _resize_long_edge(image: np.ndarray, max_long_edge: int | None) -> np.ndarray:
    if max_long_edge is None:
        return image
    if max_long_edge <= 0:
        raise ValueError("max_long_edge must be positive or None")
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_long_edge:
        return image
    scale = float(max_long_edge) / float(longest)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    return np.asarray(
        Image.fromarray(image).resize(
            (resized_width, resized_height),
            resample=Image.Resampling.LANCZOS,
        )
    )


def _save_image_atomic(image: np.ndarray, output: Path, jpeg_quality: int) -> None:
    if not 1 <= int(jpeg_quality) <= 100:
        raise ValueError("jpeg_quality must be between 1 and 100")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.tmp{output.suffix}")
    try:
        suffix = output.suffix.lower()
        if suffix in {".jpg", ".jpeg"}:
            Image.fromarray(image).save(
                temporary,
                format="JPEG",
                quality=int(jpeg_quality),
                optimize=True,
                subsampling=2,
            )
        elif suffix == ".png":
            Image.fromarray(image).save(temporary, format="PNG", optimize=False)
        else:
            Image.fromarray(image).save(temporary)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def _write_labels_atomic(
    output: Path,
    labels: Iterable[Sequence[float]],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    try:
        write_yolo_labels(temporary, labels)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def augment_file(
    image_path: str | Path,
    label_path: str | Path,
    output_image: str | Path,
    output_label: str | Path,
    noise_type: str,
    severity: str,
    seed: int,
    min_visibility: float = 0.25,
    max_long_edge: int | None = None,
    jpeg_quality: int = 95,
) -> dict[str, Any]:
    image = np.asarray(Image.open(image_path).convert("RGB"))
    labels = read_yolo_labels(label_path)
    augmented, transformed, parameters = apply_noise(
        image, labels, noise_type, severity, seed, min_visibility=min_visibility
    )
    augmented = _resize_long_edge(augmented, max_long_edge)
    image_output = Path(output_image)
    label_output = Path(output_label)
    _save_image_atomic(augmented, image_output, jpeg_quality)
    _write_labels_atomic(label_output, transformed)
    output_height, output_width = augmented.shape[:2]
    return {
        "source_image": str(Path(image_path).resolve()),
        "source_label": str(Path(label_path).resolve()),
        "output_image": str(image_output.resolve()),
        "output_label": str(label_output.resolve()),
        "noise_type": noise_type,
        "severity": severity,
        "seed": seed,
        "parameters": parameters,
        "input_boxes": len(labels),
        "output_boxes": len(transformed),
        "output_width": int(output_width),
        "output_height": int(output_height),
        "output_bytes": image_output.stat().st_size,
        "storage_max_long_edge": max_long_edge,
        "jpeg_quality": int(jpeg_quality),
    }


def _clean_dataset_inventory_fingerprint(clean: Path) -> str:
    digest = hashlib.sha256()
    digest.update(f"robust-format:{ROBUST_DATASET_FORMAT_VERSION}\0".encode("utf-8"))
    for split_name in ("train", "val", "test"):
        images = sorted(path for path in (clean / "images" / split_name).glob("*") if path.is_file())
        labels = sorted(path for path in (clean / "labels" / split_name).glob("*.txt") if path.is_file())
        if len(images) != len(labels):
            raise ValueError(
                f"Robust inventory found unmatched {split_name} files: "
                f"images={len(images)}, labels={len(labels)}"
            )
        label_by_stem = {path.stem: path for path in labels}
        for image_path in images:
            label_path = label_by_stem.get(image_path.stem)
            if label_path is None:
                raise ValueError(f"Missing label for robust source image: {image_path.name}")
            digest.update(
                f"image:{split_name}/{image_path.name}:{image_path.stat().st_size}\0".encode(
                    "utf-8"
                )
            )
            digest.update(f"label:{split_name}/{label_path.name}\0".encode("utf-8"))
            digest.update(label_path.read_bytes())
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_text_atomic(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(payload, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _valid_augmented_pair(image_path: Path, label_path: Path) -> bool:
    if not image_path.is_file() or not label_path.is_file():
        return False
    try:
        with Image.open(image_path) as image:
            image.verify()
        read_yolo_labels(label_path)
    except (OSError, ValueError):
        image_path.unlink(missing_ok=True)
        label_path.unlink(missing_ok=True)
        return False
    return image_path.stat().st_size > 0


def _existing_augmentation_record(
    image_path: Path,
    label_path: Path,
    output_image: Path,
    output_label: Path,
    noise_type: str,
    severity: str,
    seed: int,
    max_long_edge: int,
    jpeg_quality: int,
) -> dict[str, Any]:
    with Image.open(output_image) as image:
        output_width, output_height = image.size
    return {
        "source_image": str(image_path.resolve()),
        "source_label": str(label_path.resolve()),
        "output_image": str(output_image.resolve()),
        "output_label": str(output_label.resolve()),
        "noise_type": noise_type,
        "severity": severity,
        "seed": seed,
        "parameters": noise_parameters(noise_type, severity, seed),
        "input_boxes": len(read_yolo_labels(label_path)),
        "output_boxes": len(read_yolo_labels(output_label)),
        "output_width": int(output_width),
        "output_height": int(output_height),
        "output_bytes": output_image.stat().st_size,
        "storage_max_long_edge": int(max_long_edge),
        "jpeg_quality": int(jpeg_quality),
        "reused_existing": True,
    }


def build_robust_training_dataset(
    clean_root: str | Path,
    output_root: str | Path,
    seed: int = 42,
    min_visibility: float = 0.25,
    max_augmented: int | None = None,
    max_long_edge: int = 960,
    jpeg_quality: int = 82,
    max_augmented_bytes: int | None = 12 * 1024**3,
) -> Path:
    clean = Path(clean_root).resolve()
    output = Path(output_root).resolve()
    if clean == output or clean in output.parents or output in clean.parents:
        raise ValueError("clean_root and output_root must be separate, non-overlapping directories")
    if max_augmented is not None and max_augmented < 0:
        raise ValueError("max_augmented must be non-negative or None")
    if max_long_edge <= 0:
        raise ValueError("max_long_edge must be positive")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 1 and 100")
    if max_augmented_bytes is not None and max_augmented_bytes <= 0:
        raise ValueError("max_augmented_bytes must be positive or None")

    source_fingerprint = _clean_dataset_inventory_fingerprint(clean)
    contract = {
        "format_version": ROBUST_DATASET_FORMAT_VERSION,
        "source_fingerprint": source_fingerprint,
        "seed": int(seed),
        "min_visibility": float(min_visibility),
        "max_augmented": max_augmented,
        "max_long_edge": int(max_long_edge),
        "jpeg_quality": int(jpeg_quality),
        "noise_types": list(NOISE_TYPES),
        "severities": ["mild", "medium", "strong"],
        "classes": list(CLASS_NAMES),
    }
    contract_path = output / "build_contract.json"
    existing_contract: dict[str, Any] | None = None
    if contract_path.is_file():
        try:
            loaded = json.loads(contract_path.read_text(encoding="utf-8"))
            existing_contract = loaded if isinstance(loaded, dict) else None
        except (OSError, json.JSONDecodeError):
            existing_contract = None
    if output.exists() and existing_contract != contract:
        shutil.rmtree(output)

    for split_name in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (output / kind / split_name).mkdir(parents=True, exist_ok=True)
    _write_json_atomic(contract_path, contract)

    dataset_fingerprint = hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    _write_text_atomic(output / "dataset_fingerprint.sha256", dataset_fingerprint + "\n")

    for split_name in ("train", "val", "test"):
        for source in sorted((clean / "images" / split_name).glob("*")):
            if source.is_file():
                copy_or_link(source, output / "images" / split_name / source.name)
        for source in sorted((clean / "labels" / split_name).glob("*.txt")):
            copy_or_link(source, output / "labels" / split_name / source.name)

    training_images = sorted(
        path for path in (clean / "images" / "train").glob("*") if path.is_file()
    )
    if max_augmented is not None:
        training_images = training_images[:max_augmented]
    severities = ("mild", "medium", "strong")
    manifest: list[dict[str, Any]] = []
    reused_count = 0
    generated_count = 0
    augmented_bytes = 0
    for index, image_path in enumerate(training_images):
        label_path = clean / "labels" / "train" / f"{image_path.stem}.txt"
        noise_type = NOISE_TYPES[index % len(NOISE_TYPES)]
        severity = severities[(index // len(NOISE_TYPES)) % len(severities)]
        sample_seed = deterministic_seed(seed, image_path.name)
        augmented_stem = f"{image_path.stem}__mobile_{noise_type}_{severity}"
        output_image = output / "images" / "train" / f"{augmented_stem}.jpg"
        output_label = output / "labels" / "train" / f"{augmented_stem}.txt"
        if _valid_augmented_pair(output_image, output_label):
            record = _existing_augmentation_record(
                image_path,
                label_path,
                output_image,
                output_label,
                noise_type,
                severity,
                sample_seed,
                max_long_edge,
                jpeg_quality,
            )
            reused_count += 1
        else:
            record = augment_file(
                image_path,
                label_path,
                output_image,
                output_label,
                noise_type,
                severity,
                sample_seed,
                min_visibility,
                max_long_edge=max_long_edge,
                jpeg_quality=jpeg_quality,
            )
            generated_count += 1
        manifest.append(record)
        augmented_bytes += int(record["output_bytes"])
        if max_augmented_bytes is not None and augmented_bytes > max_augmented_bytes:
            if not record.get("reused_existing"):
                output_image.unlink(missing_ok=True)
                output_label.unlink(missing_ok=True)
            raise RuntimeError(
                "Compact robust augmentation exceeded its fixed disk budget: "
                f"{augmented_bytes / 1024**3:.2f} GiB > "
                f"{max_augmented_bytes / 1024**3:.2f} GiB. Existing deterministic "
                "outputs were retained; lower max_long_edge before retrying."
            )

    _write_json_atomic(output / "augmentation_manifest.json", manifest)
    _write_json_atomic(
        output / "augmentation_summary.json",
        {
            "format_version": ROBUST_DATASET_FORMAT_VERSION,
            "clean_train_images": len(training_images),
            "augmented_images": len(manifest),
            "generated_this_call": generated_count,
            "reused_this_call": reused_count,
            "augmented_bytes": augmented_bytes,
            "augmented_gib": round(augmented_bytes / 1024**3, 4),
            "max_long_edge": max_long_edge,
            "jpeg_quality": jpeg_quality,
            "dataset_fingerprint": dataset_fingerprint,
        },
    )
    data_yaml = {
        "path": str(output),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: name for index, name in enumerate(CLASS_NAMES)},
    }
    yaml_path = output / "data.yaml"
    _write_text_atomic(yaml_path, yaml.safe_dump(data_yaml, sort_keys=False))
    return yaml_path
