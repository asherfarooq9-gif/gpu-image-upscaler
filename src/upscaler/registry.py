"""File-based model registry with a quality gate and rollback."""

import hashlib
import json
import os
import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .model import Upscaler

VERSION_PATTERN = re.compile(r"v[0-9]{1,6}")
MAX_REGRESSION_DB = 0.05


class RegistryError(RuntimeError):
    """A model could not be loaded, promoted or rolled back."""


@dataclass(frozen=True)
class ModelCard:
    version: str
    width: int
    blocks: int
    sha256: str
    psnr_db: float
    bicubic_psnr_db: float


class Registry:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._state = root / "active.json"
        self._lock = threading.Lock()

    def save(
        self, model: Upscaler, version: str, *, width: int, blocks: int,
        psnr_db: float, bicubic_psnr_db: float,
    ) -> ModelCard:
        folder = self._folder(version)
        if folder.exists():
            raise RegistryError(f"{version} already exists; versions are immutable")
        folder.mkdir(parents=True)
        weights = folder / "model.pt"
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, weights)
        card = ModelCard(
            version, width, blocks, _sha256(weights), round(psnr_db, 3), round(bicubic_psnr_db, 3)
        )
        (folder / "card.json").write_text(json.dumps(asdict(card), indent=2) + "\n")
        return card

    def card(self, version: str) -> ModelCard:
        path = self._folder(version) / "card.json"
        if not path.is_file():
            raise RegistryError(f"unknown model version {version}")
        return ModelCard(**json.loads(path.read_text()))

    def load(self, version: str) -> tuple[Upscaler, ModelCard]:
        card = self.card(version)
        weights = self._folder(version) / "model.pt"
        if _sha256(weights) != card.sha256:
            raise RegistryError(f"checksum mismatch for {version}")
        model = Upscaler(card.width, card.blocks)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        return model.eval(), card

    def history(self) -> list[str]:
        return json.loads(self._state.read_text())["history"] if self._state.exists() else []

    def active(self) -> str:
        history = self.history()
        if not history:
            raise RegistryError("no model has been promoted")
        return history[-1]

    def promote(self, version: str) -> None:
        """Make a version live, only if it beats bicubic and does not regress."""
        _, candidate = self.load(version)  # Damaged weights must fail here, not in the worker.
        if candidate.psnr_db <= candidate.bicubic_psnr_db:
            raise RegistryError(f"{version} does not beat bicubic")
        with self._lock:
            history = self.history()
            if history:
                if history[-1] == version:
                    raise RegistryError(f"{version} is already live")
                floor = self.card(history[-1]).psnr_db - MAX_REGRESSION_DB
                if candidate.psnr_db < floor:
                    raise RegistryError(f"{version} regresses: {candidate.psnr_db} < {floor:.3f}")
            self._write([*history, version])

    def rollback(self) -> str:
        with self._lock:
            history = self.history()
            if len(history) < 2:
                raise RegistryError("no earlier version to roll back to")
            self._write(history[:-1])
            return history[-2]

    def _write(self, history: list[str]) -> None:
        temporary = self._state.with_suffix(".tmp")
        temporary.write_text(json.dumps({"history": history}, indent=2) + "\n")
        os.replace(temporary, self._state)

    def _folder(self, version: str) -> Path:
        if not VERSION_PATTERN.fullmatch(version):
            raise RegistryError("version must look like v1")
        return self.root / version


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
