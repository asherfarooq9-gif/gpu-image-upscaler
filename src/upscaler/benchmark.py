"""Measure latency and peak GPU memory for each precision and batch size."""

import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .inference import Engine
from .registry import Registry


def measure(engine: Engine, image: Image.Image, repeats: int) -> tuple[float, float]:
    engine.upscale(image)  # Warm-up is excluded.
    if engine.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        engine.upscale(image)
        times.append(time.perf_counter() - started)
    peak = torch.cuda.max_memory_allocated() / 2**20 if engine.device == "cuda" else 0
    return statistics.median(times) * 1000, peak


def main() -> None:
    registry = Registry(Path("models"))
    noise = np.random.default_rng(0).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    image = Image.fromarray(noise)
    cases = [("cpu", False, 4, 3)]
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name())
        cases = [("cuda", h, b, 10) for h in (False, True) for b in (1, 4, 8)] + cases
    print("| Device | Precision | Tile batch | Median ms | Peak GPU MiB |")
    print("| --- | --- | --- | --- | --- |")
    for device, half, batch, repeats in cases:
        model, _ = registry.load(registry.active())
        engine = Engine(model, device=device, half=half, batch=batch)
        latency, peak = measure(engine, image, repeats)
        precision = "fp16" if half else "fp32"
        print(f"| {device} | {precision} | {batch} | {latency:.0f} | {peak:.0f} |", flush=True)


if __name__ == "__main__":
    main()
