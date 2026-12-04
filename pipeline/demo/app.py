"""Gradio demo for BongoScan AI inference and OCR-ready crop export."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import gradio as gr
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]

import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import run_inference


def predict(weights: str, image: Image.Image, confidence: float):
    if image is None:
        raise gr.Error("Upload a JPG, JPEG, or PNG document image.")
    weight_path = Path(weights).expanduser()
    if not weight_path.is_file():
        raise gr.Error("Weights were not found. Run training or select a saved best.pt file.")
    session_dir = Path(tempfile.mkdtemp(prefix="bongoscan_demo_"))
    result = run_inference(weight_path, image, session_dir, confidence=confidence)
    gallery = []
    for detection in result["detections"]:
        crop = Path(detection["crop"])
        if crop.is_file():
            gallery.append((str(crop), f"{detection['class_name']} | {detection['confidence']:.3f}"))
    summary = {
        "detections": len(result["detections"]),
        "classes": sorted({item["class_name"] for item in result["detections"]}),
        "color_legend": result["color_legend"],
    }
    return (
        result["annotated_image"],
        gallery,
        result["annotated_image"],
        result["crops_zip"],
        summary,
    )


def build_demo(default_weights: str = "outputs/checkpoints/best.pt") -> gr.Blocks:
    with gr.Blocks(title="BongoScan AI") as demo:
        gr.Markdown(
            "# BongoScan AI\n"
            "Upload a Bangla document image to detect **text-box, paragraph, image, and table** regions."
        )
        with gr.Row():
            with gr.Column(scale=1):
                weights = gr.Textbox(label="Model weights path", value=default_weights)
                image = gr.Image(label="Document image", type="pil", sources=["upload"])
                confidence = gr.Slider(0.05, 0.90, value=0.25, step=0.05, label="Confidence threshold")
                run_button = gr.Button("Detect layout", variant="primary")
            with gr.Column(scale=1):
                annotated = gr.Image(label="Detected layout", type="filepath")
                summary = gr.JSON(label="Detection summary")
        gallery = gr.Gallery(label="OCR-ready crops", columns=4, height="auto")
        with gr.Row():
            annotated_download = gr.File(label="Download annotated image")
            crops_download = gr.File(label="Download crops and metadata ZIP")
        run_button.click(
            predict,
            inputs=[weights, image, confidence],
            outputs=[annotated, gallery, annotated_download, crops_download, summary],
        )
        gr.Markdown(
            "Color legend: **blue = text-box, green = paragraph, orange = image, purple = table.** "
            "If external sharing is blocked on Kaggle, the app still renders inline."
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch BongoScan AI Gradio demo")
    parser.add_argument("--weights", default="outputs/checkpoints/best.pt")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--server-name", default="127.0.0.1")
    arguments = parser.parse_args()
    build_demo(arguments.weights).launch(share=arguments.share, server_name=arguments.server_name)


if __name__ == "__main__":
    main()
