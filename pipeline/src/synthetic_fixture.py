"""Tiny deterministic COCO fixture for offline pipeline validation only."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw


def create_synthetic_badlad(root: str | Path, image_count: int = 20) -> tuple[Path, Path]:
    if image_count < 3:
        raise ValueError("image_count must be at least three")
    output = Path(root).resolve()
    shutil.rmtree(output, ignore_errors=True)
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    categories = [
        {"id": 17, "name": "paragraph"},
        {"id": 9, "name": "table"},
        {"id": 31, "name": "text-box"},
        {"id": 4, "name": "image"},
    ]
    category_ids = [31, 17, 4, 9]
    images = []
    annotations = []
    annotation_id = 1
    width, height = 420, 560

    for index in range(image_count):
        image_id = index + 100
        domain = ("books", "newspapers", "government", "property_deeds")[index % 4]
        file_name = f"{domain}/synthetic_{index:03d}.png"
        image_path = image_dir / domain / f"synthetic_{index:03d}.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        boxes = [
            (35, 35, 350, 70),
            (35, 125, 350, 160),
            (55, 315, 150, 115),
            (220, 305, 155, 140),
        ]
        for class_index, (x, y, box_width, box_height) in enumerate(boxes):
            offset = (index % 3) * 3
            x_adjusted = x + offset
            y_adjusted = y + (index % 2) * 4
            category_id = category_ids[class_index]
            if class_index in (0, 1):
                for line in range(4):
                    line_y = y_adjusted + 8 + line * 12
                    draw.line((x_adjusted + 8, line_y, x_adjusted + box_width - 8, line_y), fill=(90, 90, 90), width=2)
            elif class_index == 2:
                draw.rectangle(
                    (x_adjusted, y_adjusted, x_adjusted + box_width, y_adjusted + box_height),
                    fill=(215, 230, 244),
                    outline=(45, 108, 223),
                    width=3,
                )
            else:
                draw.rectangle(
                    (x_adjusted, y_adjusted, x_adjusted + box_width, y_adjusted + box_height),
                    outline=(34, 163, 84),
                    width=3,
                )
                for row in range(1, 4):
                    row_y = y_adjusted + row * box_height / 4
                    draw.line((x_adjusted, row_y, x_adjusted + box_width, row_y), fill=(34, 163, 84), width=1)
                for column in range(1, 3):
                    column_x = x_adjusted + column * box_width / 3
                    draw.line((column_x, y_adjusted, column_x, y_adjusted + box_height), fill=(34, 163, 84), width=1)

            x2 = x_adjusted + box_width
            y2 = y_adjusted + box_height
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [x_adjusted, y_adjusted, box_width, box_height],
                    "area": box_width * box_height,
                    "iscrowd": 0,
                    "segmentation": [[x_adjusted, y_adjusted, x2, y_adjusted, x2, y2, x_adjusted, y2]],
                }
            )
            annotation_id += 1
        draw.text((8, height - 18), f"fixture-{index:03d}", fill=(index % 251, 40, 80))
        image.save(image_path)
        images.append(
            {
                "id": image_id,
                "file_name": str(Path("images") / file_name),
                "width": width,
                "height": height,
                "domain": domain,
            }
        )
    payload = {"images": images, "annotations": annotations, "categories": categories}
    annotation_path = output / "annotations.json"
    annotation_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output, annotation_path
