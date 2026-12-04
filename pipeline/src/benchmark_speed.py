"""Batch-one latency and FPS benchmarking with correct CUDA synchronization."""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any


def benchmark_checkpoint(
    checkpoint: str | Path,
    image_path: str | Path,
    output_json: str | Path | None = None,
    image_size: int = 640,
    warmup: int = 10,
    runs: int = 50,
    device: str | int = "auto",
    model_id: str | None = None,
    run_mode: str | None = None,
) -> dict[str, Any]:
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("PyTorch and Ultralytics are required for speed benchmarking") from exc
    checkpoint_path = Path(checkpoint).resolve()
    image = Path(image_path).resolve()
    if not checkpoint_path.is_file() or not image.is_file():
        raise FileNotFoundError("Checkpoint and benchmark image must both exist")
    if warmup < 0 or runs <= 0 or image_size <= 0:
        raise ValueError("warmup must be non-negative; runs and image_size must be positive")
    selected_device: str | int = 0 if device == "auto" and torch.cuda.is_available() else device
    if selected_device == "auto":
        selected_device = "cpu"
    model = YOLO(str(checkpoint_path))

    def synchronize() -> None:
        if torch.cuda.is_available() and selected_device != "cpu":
            torch.cuda.synchronize()

    for _ in range(warmup):
        model.predict(str(image), imgsz=image_size, device=selected_device, verbose=False)
    synchronize()
    timings = []
    for _ in range(runs):
        start = time.perf_counter()
        model.predict(str(image), imgsz=image_size, device=selected_device, verbose=False)
        synchronize()
        timings.append((time.perf_counter() - start) * 1000.0)
    mean_ms = statistics.mean(timings)
    digest = hashlib.sha256()
    with checkpoint_path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    record = {
        "model_id": model_id or checkpoint_path.parent.parent.name,
        "run_mode": run_mode,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": digest.hexdigest(),
        "image": str(image),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() and selected_device != "cpu" else "CPU",
        "image_size": image_size,
        "warmup_runs": warmup,
        "timed_runs": runs,
        "latency_mean_ms": mean_ms,
        "latency_median_ms": statistics.median(timings),
        "latency_std_ms": statistics.pstdev(timings),
        "fps": 1000.0 / mean_ms,
        "checkpoint_size_mb": checkpoint_path.stat().st_size / (1024.0 * 1024.0),
    }
    if output_json:
        output = Path(output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record
