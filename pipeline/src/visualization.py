"""Ground-truth inspection, result charts, and qualitative prediction utilities."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import CLASS_NAMES
from .annotation_conversion import read_yolo_labels, yolo_to_xyxy

COLORS = ((45, 108, 223), (34, 163, 84), (233, 91, 54), (143, 78, 194))


def draw_yolo_labels(
    image: Image.Image,
    labels: Iterable[Sequence[float]],
    class_names: Sequence[str] = CLASS_NAMES,
) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for label in labels:
        class_id = int(label[0])
        x1, y1, x2, y2 = yolo_to_xyxy(label[1:], canvas.width, canvas.height)
        color = COLORS[class_id % len(COLORS)]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=max(2, canvas.width // 500))
        text = class_names[class_id] if 0 <= class_id < len(class_names) else str(class_id)
        left, top, right, bottom = draw.textbbox((x1, y1), text, font=font)
        draw.rectangle((left, top, right + 4, bottom + 2), fill=color)
        draw.text((x1 + 2, y1 + 1), text, fill="white", font=font)
    return canvas


def create_ground_truth_grid(
    image_paths: Sequence[str | Path],
    labels_root: str | Path,
    output_path: str | Path,
    max_images: int = 12,
    seed: int = 42,
) -> Path:
    import matplotlib.pyplot as plt

    candidates = [Path(path) for path in image_paths]
    random.Random(seed).shuffle(candidates)
    selected = candidates[:max_images]
    if not selected:
        raise ValueError("At least one image is required for visualization")
    columns = 3
    rows = int(np.ceil(len(selected) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(15, 5 * rows))
    axes_array = np.atleast_1d(axes).ravel()
    for axis, image_path in zip(axes_array, selected, strict=False):
        labels = read_yolo_labels(Path(labels_root) / f"{image_path.stem}.txt")
        annotated = draw_yolo_labels(Image.open(image_path), labels)
        axis.imshow(annotated)
        axis.set_title(image_path.name, fontsize=9)
        axis.axis("off")
    for axis in axes_array[len(selected) :]:
        axis.axis("off")
    figure.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output


def generate_result_plots(
    metrics_csv: str | Path,
    output_dir: str | Path,
    per_class_csv: str | Path | None = None,
    speed_records: Iterable[dict[str, Any]] | None = None,
    training_records: Iterable[dict[str, Any]] | None = None,
) -> list[Path]:
    """Create the required comparison, robustness, class, speed, and training plots."""
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    source = Path(metrics_csv)
    if not source.is_file():
        return []
    data = pd.read_csv(source)
    if data.empty:
        return []
    data.columns = [str(column).strip() for column in data.columns]
    if not {"model_id", "noise_type", "map50"}.issubset(data.columns):
        raise ValueError("Metrics CSV is missing model_id, noise_type, or map50")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="talk")
    created = []

    clean = data[data["noise_type"] == "clean"].copy()
    if not clean.empty:
        figure, axis = plt.subplots(figsize=(9, 5))
        sns.barplot(data=clean, x="model_id", y="map50", color="#2D6CDF", ax=axis)
        axis.set(title="Clean test mAP@0.5", xlabel="Model", ylabel="mAP@0.5", ylim=(0, 1))
        path = output / "clean_map50_comparison.png"
        figure.tight_layout()
        figure.savefig(path, dpi=220)
        plt.close(figure)
        created.append(path)

    if not clean.empty:
        clean_mean = clean.groupby("model_id", as_index=False)["map50"].mean()
        clean_mean["condition"] = "Clean"
        noisy_mean = (
            data[data["noise_type"] != "clean"]
            .groupby("model_id", as_index=False)["map50"]
            .mean()
        )
        noisy_mean["condition"] = "Mean noisy"
        comparison = pd.concat([clean_mean, noisy_mean], ignore_index=True)
        if not comparison.empty:
            figure, axis = plt.subplots(figsize=(9, 5))
            sns.barplot(
                data=comparison,
                x="model_id",
                y="map50",
                hue="condition",
                palette=["#2D6CDF", "#E16B3B"],
                ax=axis,
            )
            axis.set(
                title="Clean versus mean noisy mAP@0.5",
                xlabel="Model",
                ylabel="mAP@0.5",
                ylim=(0, 1),
            )
            path = output / "clean_vs_noisy_map50.png"
            figure.tight_layout()
            figure.savefig(path, dpi=220)
            plt.close(figure)
            created.append(path)

    noisy = data[data["noise_type"] != "clean"].copy()
    if not noisy.empty and "degradation_percent" in noisy:
        pivot = noisy.pivot_table(
            index=["model_id", "noise_type"],
            columns="severity",
            values="degradation_percent",
            aggfunc="mean",
        )
        severity_order = [value for value in ("mild", "medium", "strong") if value in pivot.columns]
        pivot = pivot[severity_order or list(pivot.columns)]
        figure, axis = plt.subplots(figsize=(10, max(6, 0.38 * len(pivot))))
        sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd", ax=axis)
        axis.set(title="Robustness degradation (%)", xlabel="Severity", ylabel="Model / noise type")
        path = output / "robustness_degradation_heatmap.png"
        figure.tight_layout()
        figure.savefig(path, dpi=220)
        plt.close(figure)
        created.append(path)

    if per_class_csv and Path(per_class_csv).is_file():
        classes = pd.read_csv(per_class_csv)
        classes.columns = [str(column).strip() for column in classes.columns]
        required = {"model_id", "noise_type", "class_name", "ap50_95"}
        if required.issubset(classes.columns):
            class_clean = classes[classes["noise_type"] == "clean"].copy()
            class_clean["ap50_95"] = pd.to_numeric(class_clean["ap50_95"], errors="coerce")
            class_clean = class_clean.dropna(subset=["ap50_95"])
            if not class_clean.empty:
                figure, axis = plt.subplots(figsize=(11, 6))
                sns.barplot(
                    data=class_clean,
                    x="class_name",
                    y="ap50_95",
                    hue="model_id",
                    ax=axis,
                )
                axis.set(
                    title="Clean per-class AP@0.5:0.95",
                    xlabel="Layout class",
                    ylabel="AP@0.5:0.95",
                    ylim=(0, 1),
                )
                path = output / "per_class_ap_comparison.png"
                figure.tight_layout()
                figure.savefig(path, dpi=220)
                plt.close(figure)
                created.append(path)

    speed_list = list(speed_records or [])
    if speed_list and not clean.empty:
        speed = pd.DataFrame(speed_list)
        if {"model_id", "latency_mean_ms", "fps"}.issubset(speed.columns):
            speed["latency_mean_ms"] = pd.to_numeric(speed["latency_mean_ms"], errors="coerce")
            clean_speed = clean[["model_id", "map50"]].merge(speed, on="model_id", how="inner")
            clean_speed = clean_speed.dropna(subset=["latency_mean_ms", "map50"])
            if not clean_speed.empty:
                figure, axis = plt.subplots(figsize=(9, 6))
                sns.scatterplot(
                    data=clean_speed,
                    x="latency_mean_ms",
                    y="map50",
                    hue="model_id",
                    size="fps",
                    sizes=(120, 420),
                    ax=axis,
                )
                for row in clean_speed.to_dict("records"):
                    axis.annotate(
                        str(row["model_id"]),
                        (float(row["latency_mean_ms"]), float(row["map50"])),
                        xytext=(6, 5),
                        textcoords="offset points",
                    )
                axis.set(
                    title="Clean accuracy versus batch-one latency",
                    xlabel="Mean latency (ms; lower is better)",
                    ylabel="Clean mAP@0.5 (higher is better)",
                    ylim=(0, 1),
                )
                path = output / "speed_accuracy_scatter.png"
                figure.tight_layout()
                figure.savefig(path, dpi=220)
                plt.close(figure)
                created.append(path)

    training_list = list(training_records or [])
    if training_list:
        figure, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        plotted_loss = False
        plotted_map = False
        for record in training_list:
            model_id = str(record.get("spec", {}).get("experiment_id", "model"))
            results_csv = Path(str(record.get("run_dir", ""))) / "results.csv"
            if not results_csv.is_file():
                continue
            history = pd.read_csv(results_csv)
            history.columns = [str(column).strip() for column in history.columns]
            epochs = history["epoch"] if "epoch" in history else range(1, len(history) + 1)
            for column, style in (("train/box_loss", "-"), ("val/box_loss", "--")):
                if column in history:
                    axes[0].plot(epochs, history[column], style, label=f"{model_id} {column.split('/')[0]}")
                    plotted_loss = True
            for column, style in (("metrics/mAP50(B)", "-"), ("metrics/mAP50-95(B)", "--")):
                if column in history:
                    label = "mAP50" if "mAP50(B)" in column else "mAP50-95"
                    axes[1].plot(epochs, history[column], style, label=f"{model_id} {label}")
                    plotted_map = True
        if plotted_loss or plotted_map:
            axes[0].set(title="Training and validation box loss", xlabel="Epoch", ylabel="Loss")
            axes[1].set(title="Validation mAP during training", xlabel="Epoch", ylabel="Metric", ylim=(0, 1))
            for axis, plotted in zip(axes, (plotted_loss, plotted_map), strict=True):
                if plotted:
                    axis.legend(fontsize=8)
                axis.grid(alpha=0.25)
            path = output / "training_curves.png"
            figure.tight_layout()
            figure.savefig(path, dpi=220)
            created.append(path)
        plt.close(figure)

    manifest = output / "plot_manifest.json"
    manifest.write_text(
        json.dumps([path.name for path in created], indent=2), encoding="utf-8"
    )
    return created


def _prediction_rows(result: Any) -> list[dict[str, Any]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    coordinates = boxes.xyxy.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)
    confidences = boxes.conf.detach().cpu().numpy()
    return [
        {
            "class_id": int(class_id),
            "confidence": float(confidence),
            "xyxy": [float(value) for value in xyxy],
        }
        for xyxy, class_id, confidence in zip(coordinates, classes, confidences, strict=True)
    ]


def _draw_predictions(
    image: Image.Image,
    predictions: Iterable[dict[str, Any]],
    class_names: Sequence[str] = CLASS_NAMES,
) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for prediction in predictions:
        class_id = int(prediction["class_id"])
        x1, y1, x2, y2 = (float(value) for value in prediction["xyxy"])
        color = COLORS[class_id % len(COLORS)]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=max(2, canvas.width // 500))
        class_name = class_names[class_id] if 0 <= class_id < len(class_names) else str(class_id)
        text = f"{class_name} {float(prediction['confidence']):.2f}"
        left, top, right, bottom = draw.textbbox((x1, y1), text, font=font)
        draw.rectangle((left, top, right + 4, bottom + 2), fill=color)
        draw.text((x1 + 2, y1 + 1), text, fill="white", font=font)
    return canvas


def _iou(left: Sequence[float], right: Sequence[float]) -> float:
    x1 = max(float(left[0]), float(right[0]))
    y1 = max(float(left[1]), float(right[1]))
    x2 = min(float(left[2]), float(right[2]))
    y2 = min(float(left[3]), float(right[3]))
    intersection = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
    left_area = max(float(left[2]) - float(left[0]), 0.0) * max(float(left[3]) - float(left[1]), 0.0)
    right_area = max(float(right[2]) - float(right[0]), 0.0) * max(float(right[3]) - float(right[1]), 0.0)
    return intersection / max(left_area + right_area - intersection, 1e-12)


def _case_score(
    labels: Sequence[Sequence[float]],
    predictions: Sequence[dict[str, Any]],
    width: int,
    height: int,
    iou_threshold: float = 0.5,
) -> dict[str, float | int]:
    ground_truth = [
        {"class_id": int(label[0]), "xyxy": yolo_to_xyxy(label[1:], width, height)}
        for label in labels
    ]
    candidates = []
    for ground_index, ground in enumerate(ground_truth):
        for prediction_index, prediction in enumerate(predictions):
            if ground["class_id"] != prediction["class_id"]:
                continue
            overlap = _iou(ground["xyxy"], prediction["xyxy"])
            if overlap >= iou_threshold:
                candidates.append((overlap, ground_index, prediction_index))
    used_ground: set[int] = set()
    used_predictions: set[int] = set()
    matches = 0
    for _, ground_index, prediction_index in sorted(candidates, reverse=True):
        if ground_index in used_ground or prediction_index in used_predictions:
            continue
        used_ground.add(ground_index)
        used_predictions.add(prediction_index)
        matches += 1
    precision = matches / max(len(predictions), 1)
    recall = matches / max(len(ground_truth), 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        "ground_truth_boxes": len(ground_truth),
        "predicted_boxes": len(predictions),
        "matched_boxes": matches,
        "precision_at_iou50": precision,
        "recall_at_iou50": recall,
        "f1_at_iou50": f1,
    }


def _side_by_side(left: Image.Image, right: Image.Image) -> Image.Image:
    target_height = max(left.height, right.height)

    def resize(panel: Image.Image) -> Image.Image:
        scale = target_height / max(panel.height, 1)
        return panel.resize((max(1, int(round(panel.width * scale))), target_height))

    left_resized, right_resized = resize(left), resize(right)
    combined = Image.new("RGB", (left_resized.width + right_resized.width, target_height), "white")
    combined.paste(left_resized, (0, 0))
    combined.paste(right_resized, (left_resized.width, 0))
    return combined


def _caption_panel(image: Image.Image, caption: str) -> Image.Image:
    panel = image.convert("RGB")
    strip_height = max(28, panel.height // 16)
    canvas = Image.new("RGB", (panel.width, panel.height + strip_height), "white")
    canvas.paste(panel, (0, strip_height))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    left, top, right, bottom = draw.textbbox((0, 0), caption, font=font)
    draw.text(
        ((panel.width - (right - left)) / 2, (strip_height - (bottom - top)) / 2),
        caption,
        fill="black",
        font=font,
    )
    return canvas


def create_e2_e3_claim_panels(
    e2_checkpoint: str | Path,
    e3_checkpoint: str | Path,
    image_path: str | Path,
    label_path: str | Path,
    output_dir: str | Path,
    severity: str = "strong",
    confidence: float = 0.25,
    image_size: int = 640,
    seed: int = 42,
    evidence_label: str = "FULL CONTROLLED EVIDENCE",
) -> list[Path]:
    """Create same-input ground-truth/E2/E3 panels for every noise family."""

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is required for claim demonstration panels") from exc
    from .mobile_augmentation import NOISE_TYPES, apply_noise, deterministic_seed

    e2_path = Path(e2_checkpoint).expanduser().resolve()
    e3_path = Path(e3_checkpoint).expanduser().resolve()
    if not e2_path.is_file() or not e3_path.is_file():
        raise FileNotFoundError("Both E2 and E3 checkpoints are required for claim panels")
    source_path = Path(image_path).expanduser().resolve()
    source = Image.open(source_path).convert("RGB")
    labels = read_yolo_labels(label_path)
    models = {"E2": YOLO(str(e2_path)), "E3": YOLO(str(e3_path))}
    output = Path(output_dir).resolve()
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    for noise_type in NOISE_TYPES:
        sample_seed = deterministic_seed(seed, f"{source_path.name}:{noise_type}:{severity}")
        noisy_array, _, _ = apply_noise(
            np.asarray(source),
            labels,
            noise_type,
            severity,
            sample_seed,
        )
        noisy = Image.fromarray(noisy_array)
        predictions = {
            model_id: _draw_predictions(
                noisy,
                _prediction_rows(
                    model.predict(
                        noisy_array,
                        conf=confidence,
                        imgsz=image_size,
                        verbose=False,
                    )[0]
                ),
            )
            for model_id, model in models.items()
        }
        left = _side_by_side(
            _caption_panel(draw_yolo_labels(source, labels), "Original + ground truth"),
            _caption_panel(noisy, f"{noise_type} / {severity}"),
        )
        right = _side_by_side(
            _caption_panel(predictions["E2"], "E2 clean-trained prediction"),
            _caption_panel(predictions["E3"], "E3 robust prediction"),
        )
        panel = _caption_panel(_side_by_side(left, right), evidence_label)
        path = output / f"claim_E2_vs_E3_{noise_type}_{severity}.jpg"
        panel.save(path, quality=94)
        created.append(path)

    manifest = {
        "panel_order": [
            "original_with_ground_truth",
            "same_noisy_input",
            "E2_prediction",
            "E3_prediction",
        ],
        "severity": severity,
        "evidence_label": evidence_label,
        "source_image": str(source_path),
        "files": [path.name for path in created],
    }
    (output / "claim_visual_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return created


def create_prediction_case_gallery(
    checkpoint: str | Path,
    image_paths: Sequence[str | Path],
    labels_root: str | Path,
    output_dir: str | Path,
    max_candidates: int = 60,
    examples_per_group: int = 6,
    confidence: float = 0.25,
    image_size: int = 640,
    seed: int = 42,
) -> Path:
    """Rank held-out predictions and save six strongest and six weakest cases."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is required for qualitative case generation") from exc

    candidates = [Path(path) for path in image_paths]
    random.Random(seed).shuffle(candidates)
    candidates = candidates[:max_candidates]
    if len(candidates) < examples_per_group * 2:
        raise ValueError("At least twelve held-out images are required for the qualitative gallery")

    model = YOLO(str(Path(checkpoint).resolve()))
    scored: list[dict[str, Any]] = []
    label_root = Path(labels_root)
    for image_path in candidates:
        image = Image.open(image_path).convert("RGB")
        labels = read_yolo_labels(label_root / f"{image_path.stem}.txt")
        result = model.predict(
            np.asarray(image), conf=confidence, imgsz=image_size, verbose=False
        )[0]
        predictions = _prediction_rows(result)
        score = _case_score(labels, predictions, image.width, image.height)
        scored.append(
            {
                "image": str(image_path),
                "label": str(label_root / f"{image_path.stem}.txt"),
                "predictions": predictions,
                **score,
            }
        )

    ordered = sorted(scored, key=lambda row: (float(row["f1_at_iou50"]), row["image"]))
    weakest = ordered[:examples_per_group]
    weakest_paths = {row["image"] for row in weakest}
    strongest = [row for row in reversed(ordered) if row["image"] not in weakest_paths][
        :examples_per_group
    ]
    output = Path(output_dir)
    shutil.rmtree(output, ignore_errors=True)
    for group, rows in (("failure", weakest), ("success", strongest)):
        group_dir = output / group
        group_dir.mkdir(parents=True, exist_ok=True)
        for index, row in enumerate(rows, 1):
            image_path = Path(row["image"])
            image = Image.open(image_path).convert("RGB")
            labels = read_yolo_labels(row["label"])
            ground_truth = draw_yolo_labels(image, labels)
            prediction = _draw_predictions(image, row["predictions"])
            combined = _side_by_side(ground_truth, prediction)
            combined.save(group_dir / f"{group}_{index:02d}_{image_path.stem}.jpg", quality=94)

    manifest_path = output / "case_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "selection": "relative strongest/weakest held-out cases by class-aware F1 at IoU 0.5",
                "success": [{key: value for key, value in row.items() if key != "predictions"} for row in strongest],
                "failure": [{key: value for key, value in row.items() if key != "predictions"} for row in weakest],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


def create_noisy_prediction_triptychs(
    checkpoint: str | Path,
    image_path: str | Path,
    label_path: str | Path,
    output_dir: str | Path,
    severity: str = "medium",
    confidence: float = 0.25,
    image_size: int = 640,
    seed: int = 42,
) -> list[Path]:
    """Save original/noisy/prediction triptychs for every mobile-noise family."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is required for noisy prediction examples") from exc
    from .mobile_augmentation import NOISE_TYPES, apply_noise, deterministic_seed

    source = Image.open(image_path).convert("RGB")
    labels = read_yolo_labels(label_path)
    model = YOLO(str(Path(checkpoint).resolve()))
    output = Path(output_dir)
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True, exist_ok=True)
    created = []
    for noise_type in NOISE_TYPES:
        sample_seed = deterministic_seed(seed, f"{Path(image_path).name}:{noise_type}:{severity}")
        noisy_array, _, _ = apply_noise(
            np.asarray(source), labels, noise_type, severity, sample_seed
        )
        noisy = Image.fromarray(noisy_array)
        result = model.predict(
            noisy_array, conf=confidence, imgsz=image_size, verbose=False
        )[0]
        prediction = _draw_predictions(noisy, _prediction_rows(result))
        first_two = _side_by_side(source, noisy)
        triptych = _side_by_side(first_two, prediction)
        path = output / f"original_noisy_prediction_{noise_type}_{severity}.jpg"
        triptych.save(path, quality=94)
        created.append(path)
    return created
