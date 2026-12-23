"""Tiled inference that keeps GPU memory bounded for any image size."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .model import SCALE, Upscaler, receptive_radius

MIN_TILE = 32


class Engine:
    """Runs one model on one device. Call it from a single thread."""

    def __init__(
        self, model: Upscaler, *, device: str | None = None, tile: int = 192, batch: int = 4,
        half: bool | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = self.device == "cuda" if half is None else half
        self.tile = tile
        self.batch = batch
        # Overlap covers the full receptive field, so tile seams cannot appear. The extra
        # 2 pixels cover bicubic's own reach.
        self.overlap = receptive_radius(len(model.blocks)) + 2
        self.model = model.to(self.device).eval()

    def upscale(self, image: Image.Image) -> Image.Image:
        pixels = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float() / 255
        tile, batch = self.tile, self.batch
        while True:
            try:
                output = self._run(pixels, tile, batch)
                break
            except torch.cuda.OutOfMemoryError:
                if batch == 1 and tile // 2 < MIN_TILE:
                    raise
                batch, tile = (1, tile) if batch > 1 else (1, tile // 2)
            torch.cuda.empty_cache()
        array = (output.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
        return Image.fromarray(array)

    @torch.inference_mode()
    def _run(self, pixels: torch.Tensor, tile: int, batch: int) -> torch.Tensor:
        _, height, width = pixels.shape
        pad = self.overlap
        size = tile + 2 * pad
        # Pad so every tile has the same shape and can share a batch.
        extra_h, extra_w = -height % tile, -width % tile
        padded = F.pad(
            pixels[None], (pad, pad + extra_w, pad, pad + extra_h), mode="replicate"
        )[0]
        corners = [(y, x) for y in range(0, height, tile) for x in range(0, width, tile)]
        output = torch.empty(3, (height + extra_h) * SCALE, (width + extra_w) * SCALE)
        for start in range(0, len(corners), batch):
            group = corners[start : start + batch]
            tiles = torch.stack([padded[:, y : y + size, x : x + size] for y, x in group])
            with torch.autocast(self.device, dtype=torch.float16, enabled=self.half):
                result = self.model(tiles.to(self.device))
            result = result.float().cpu()
            keep = slice(pad * SCALE, (pad + tile) * SCALE)
            for (y, x), piece in zip(group, result, strict=True):
                rows = slice(y * SCALE, (y + tile) * SCALE)
                columns = slice(x * SCALE, (x + tile) * SCALE)
                output[:, rows, columns] = piece[:, keep, keep]
        return output[:, : height * SCALE, : width * SCALE]
