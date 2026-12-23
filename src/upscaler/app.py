"""HTTP API."""

import hmac
import io
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import torch
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from PIL import Image

from .jobs import JobStore, QueueFull
from .registry import Registry, RegistryError
from .worker import Worker

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 4_000_000
MAX_SIDE = 8192  # A one-pixel-high strip would otherwise need thousands of tiles.
FORMATS = ("PNG", "JPEG", "WEBP")


def create_app(
    *, api_key: str, admin_key: str, data_dir: Path, models_dir: Path, device: str | None = None
) -> FastAPI:
    if min(len(api_key), len(admin_key)) < 16 or api_key == admin_key:
        raise ValueError("set two different keys of at least 16 characters")
    store = JobStore(data_dir / "jobs.db")
    registry = Registry(models_dir)
    worker = Worker(store, registry, device=device)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        worker.start()
        yield
        worker.stop()

    def require(expected: str):
        def check(authorization: Annotated[str, Header()] = "") -> None:
            if not hmac.compare_digest(authorization.encode(), f"Bearer {expected}".encode()):
                raise HTTPException(401, "invalid key")
        return Depends(check)

    user, admin = require(api_key), require(admin_key)
    app = FastAPI(title="GPU Image Upscaler", lifespan=lifespan)

    @app.get("/healthz")
    def health(response: Response) -> dict:
        if not worker.alive:
            response.status_code = 503
        return {"worker": worker.alive}

    @app.post("/v1/jobs", status_code=202, dependencies=[user])
    async def create_job(request: Request) -> dict:
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BYTES:
                raise HTTPException(413, "image is larger than 10 MiB")
        _validate(bytes(body))
        try:
            job_id = store.add(bytes(body))
        except QueueFull:
            raise HTTPException(429, "queue is full", {"Retry-After": "5"}) from None
        worker.wake()
        return {"id": job_id, "status": "queued"}

    @app.get("/v1/jobs/{job_id}", dependencies=[user])
    def read_job(job_id: str) -> dict:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return asdict(job)

    @app.get("/v1/jobs/{job_id}/image", dependencies=[user])
    def read_image(job_id: str) -> Response:
        output = store.output(job_id)
        if output is None:
            raise HTTPException(404, "no image is ready for this job")
        return Response(output, media_type="image/png")

    @app.get("/v1/metrics", dependencies=[admin])
    def metrics() -> dict:
        peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0
        return {**store.stats(), "active_model": registry.active(), "peak_gpu_mib": round(peak)}

    @app.post("/v1/models/{version}/promote", dependencies=[admin])
    def promote(version: str) -> dict:
        return _change(lambda: registry.promote(version))

    @app.post("/v1/models/rollback", dependencies=[admin])
    def rollback() -> dict:
        return _change(registry.rollback)

    def _change(action) -> dict:
        try:
            action()
        except RegistryError as error:
            raise HTTPException(409, str(error)) from None
        return {"active_model": registry.active()}

    return app


def _validate(data: bytes) -> None:
    """Check the format and the size in the header before decoding any pixels."""
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as image:
            width, height = image.size
            if width * height > MAX_PIXELS or max(width, height) > MAX_SIDE:
                raise HTTPException(413, "image is over 4 million pixels or 8192 on one side")
            if image.mode.startswith(("I", "F")):
                raise HTTPException(422, "only 8-bit images are supported")
            image.load()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise HTTPException(422, "body must be a valid PNG, JPEG or WebP image") from None


def from_environment() -> FastAPI:
    """Entry point: uvicorn --factory upscaler.app:from_environment"""
    return create_app(
        api_key=os.environ["UPSCALER_API_KEY"],
        admin_key=os.environ["UPSCALER_ADMIN_KEY"],
        data_dir=Path(os.environ.get("UPSCALER_DATA", "data")),
        models_dir=Path(os.environ.get("UPSCALER_MODELS", "models")),
    )
