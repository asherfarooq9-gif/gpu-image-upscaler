"""Background thread that owns the GPU and processes the queue."""

import io
import logging
import threading
import time

from PIL import Image

from .inference import Engine
from .jobs import JobStore
from .registry import Registry

log = logging.getLogger(__name__)
RETENTION_SECONDS = 24 * 3600


class Worker:
    def __init__(self, store: JobStore, registry: Registry, *, device: str | None = None) -> None:
        self.store = store
        self.registry = registry
        self.device = device
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._engine: Engine | None = None
        self._version: str | None = None

    def start(self) -> None:
        self.store.recover()
        self._refresh_model()  # Fail at startup, not on the first customer's job.
        self._thread = threading.Thread(target=self._loop, name="gpu-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=30)

    def wake(self) -> None:
        self._wake.set()

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                busy = self.run_once()
                if not busy:
                    self.store.purge(RETENTION_SECONDS)
            except Exception:
                log.exception("worker iteration failed")
                busy = False
            if not busy:
                self._wake.wait(timeout=1)
                self._wake.clear()

    def run_once(self) -> bool:
        """Process one job. Returns False when the queue is empty."""
        claimed = self.store.claim()
        if claimed is None:
            return False
        job_id, data = claimed
        try:
            engine, version = self._refresh_model()
            started = time.perf_counter()
            buffer = io.BytesIO()
            engine.upscale(Image.open(io.BytesIO(data))).save(buffer, format="PNG")
            self.store.finish(job_id, buffer.getvalue(), version, time.perf_counter() - started)
        except Exception as error:
            log.exception("job %s failed", job_id)
            self.store.fail(job_id, type(error).__name__)
        return True

    def _refresh_model(self) -> tuple[Engine, str]:
        """Pick up a promotion or rollback between jobs, without a restart."""
        active = self.registry.active()
        if self._engine is None or active != self._version:
            model, _ = self.registry.load(active)
            self._engine, self._version = Engine(model, device=self.device), active
            log.info("loaded model %s on %s", active, self._engine.device)
        return self._engine, active
