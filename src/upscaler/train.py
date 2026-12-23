"""Train, measure on held-out pixels, and register a new model version.

Data: the two CC BY sample photos that ship inside scikit-learn. That is enough to prove
the pipeline and beat bicubic on this holdout. It is not enough for a general-purpose model.
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.datasets import load_sample_images

from .model import SCALE, Upscaler, bicubic, psnr
from .registry import Registry

CROP = 96
TRAIN_SHARE = 0.75


def shrink(x: torch.Tensor) -> torch.Tensor:
    small = F.interpolate(x, scale_factor=1 / SCALE, mode="bicubic", antialias=True)
    return small.clamp(0, 1)


def load_split() -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """The left 75% of each photo trains. The right part, after a gap, is held out."""
    train, holdout = [], []
    for array in load_sample_images().images:
        image = torch.from_numpy(array.copy()).permute(2, 0, 1).float() / 255
        image = image[:, : image.shape[1] // 2 * 2]
        cut = int(image.shape[2] * TRAIN_SHARE) // 2 * 2
        train.append(image[:, :, :cut])
        holdout.append(image[:, :, cut + 16 :])
    return train, holdout


def sample(images: list[torch.Tensor], count: int, generator: torch.Generator) -> torch.Tensor:
    crops = []
    for _ in range(count):
        image = images[torch.randint(len(images), (1,), generator=generator).item()]
        top = torch.randint(image.shape[1] - CROP + 1, (1,), generator=generator).item()
        left = torch.randint(image.shape[2] - CROP + 1, (1,), generator=generator).item()
        crop = image[:, top : top + CROP, left : left + CROP]
        turn = torch.randint(8, (1,), generator=generator).item()
        crop = torch.rot90(crop, turn % 4, (1, 2))
        crops.append(crop.flip(2) if turn >= 4 else crop)
    return torch.stack(crops)


@torch.inference_mode()
def evaluate(model: Upscaler, holdout: list[torch.Tensor], device: str) -> tuple[float, float]:
    """Mean PSNR of the model and of bicubic on the same held-out pixels."""
    ours, baseline = [], []
    for image in holdout:
        target = image[None].to(device)
        small = shrink(target)
        ours.append(psnr(model(small), target))
        baseline.append(psnr(bicubic(small), target))
    return sum(ours) / len(ours), sum(baseline) / len(baseline)


def train(*, steps: int, width: int, blocks: int, batch: int, seed: int, device: str):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    images, holdout = load_split()
    model = Upscaler(width, blocks).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, total_steps=steps)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    for step in range(1, steps + 1):
        target = sample(images, batch, generator).to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            loss = F.l1_loss(model(shrink(target)), target)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        if step % 500 == 0:
            print(f"step {step} loss {loss.item():.5f}", flush=True)
    model.eval()
    return model, *evaluate(model, holdout, device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="for example v3")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.perf_counter()
    model, ours, baseline = train(
        steps=args.steps, width=args.width, blocks=args.blocks, batch=args.batch,
        seed=args.seed, device=device,
    )
    registry = Registry(args.models)
    card = registry.save(
        model, args.version, width=args.width, blocks=args.blocks,
        psnr_db=ours, bicubic_psnr_db=baseline,
    )
    print(f"{card} trained on {device} in {time.perf_counter() - started:.0f}s")
    if args.promote:
        registry.promote(args.version)
        print(f"{args.version} is live")


if __name__ == "__main__":
    main()
