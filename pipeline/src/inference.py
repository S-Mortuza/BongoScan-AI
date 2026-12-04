"""Single-image inference, annotation, and OCR-ready region extraction."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = ((45, 108, 223), (34, 163, 84), (233, 91, 54), (143, 78, 194))


def run_inference(
    checkpoint: str | Path,
    image_source: str | Path | Image.Image,
    output_dir: str | Path,
    confidence: float = 0.25,
    image_size: int = 640,
) -> dict[str, Any]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is required for inference") from exc
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {checkpoint_path}")
    output = Path(output_dir).resolve()
    shutil.rmtree(output / "crops", ignore_errors=True)
    for generated_name in (
        "annotated_prediction.jpg",
        "detections.json",
        "ocr_ready_crops.zip",
    ):
        (output / generated_name).unlink(missing_ok=True)
    crop_dir = output / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    image = image_source.convert("RGB") if isinstance(image_source, Image.Image) else Image.open(image_source).convert("RGB")
    model = YOLO(str(checkpoint_path))
    result = model.predict(np.asarray(image), conf=confidence, imgsz=image_size, verbose=False)[0]
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()
    annotated_path = output / "annotated_prediction.jpg"

    names = result.names
    boxes = result.boxes
    detections = []
    if boxes is not None:
        coordinates = boxes.xyxy.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        confidences = boxes.conf.detach().cpu().numpy()
        for index, (xyxy, class_id, score) in enumerate(zip(coordinates, classes, confidences, strict=True), 1):
            x1, y1, x2, y2 = [int(round(value)) for value in xyxy]
            x1, y1 = max(x1, 0), max(y1, 0)
            x2, y2 = min(x2, image.width), min(y2, image.height)
            class_name = str(names[int(class_id)])
            color = COLORS[int(class_id) % len(COLORS)]
            draw.rectangle((x1, y1, x2, y2), outline=color, width=max(2, image.width // 500))
            box_text = f"{class_name} {float(score):.2f}"
            left, top, right, bottom = draw.textbbox((x1, y1), box_text, font=font)
            draw.rectangle((left, top, right + 4, bottom + 2), fill=color)
            draw.text((x1 + 2, y1 + 1), box_text, fill="white", font=font)
            class_dir = crop_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            crop_path = class_dir / f"{index:03d}_{class_name}_{float(score):.3f}.jpg"
            if x2 > x1 and y2 > y1:
                image.crop((x1, y1, x2, y2)).save(crop_path, quality=95)
            detections.append(
                {
                    "index": index,
                    "class_id": int(class_id),
                    "class_name": class_name,
                    "confidence": float(score),
                    "xyxy": [x1, y1, x2, y2],
                    "crop": str(crop_path),
                }
            )
    annotated.save(annotated_path, quality=95)
    metadata_path = output / "detections.json"
    metadata_path.write_text(json.dumps(detections, indent=2), encoding="utf-8")
    zip_path = output / "ocr_ready_crops.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(metadata_path, metadata_path.name)
        for crop in sorted(crop_dir.rglob("*.jpg")):
            archive.write(crop, crop.relative_to(output))
    return {
        "annotated_image": str(annotated_path),
        "crops_zip": str(zip_path),
        "detections": detections,
        "color_legend": {
            str(names[class_id]): "#{:02X}{:02X}{:02X}".format(*COLORS[class_id % len(COLORS)])
            for class_id in range(len(names))
        },
    }
