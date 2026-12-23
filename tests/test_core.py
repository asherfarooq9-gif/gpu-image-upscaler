import numpy as np
import pytest
import torch
from PIL import Image

from upscaler.inference import Engine
from upscaler.jobs import JobStore, QueueFull
from upscaler.model import Upscaler, bicubic, psnr
from upscaler.registry import Registry, RegistryError


def make_model(seed=0):
    torch.manual_seed(seed)
    model = Upscaler(8, 2)
    torch.nn.init.normal_(model.tail.weight, std=0.02)
    return model


def save(registry, version, score, baseline=20.0):
    return registry.save(
        make_model(), version, width=8, blocks=2, psnr_db=score, bicubic_psnr_db=baseline
    )


def test_untrained_model_equals_bicubic():
    x = torch.rand(1, 3, 16, 20)
    assert torch.equal(Upscaler(8, 1)(x), bicubic(x))


def test_psnr_known_value():
    assert psnr(torch.zeros(1, 1, 2, 2), torch.full((1, 1, 2, 2), 0.1)) == pytest.approx(20, 1e-4)


@pytest.mark.parametrize("size", [(1, 1), (33, 70), (64, 64)])
def test_tiles_have_no_seams(size):
    pixels = np.random.default_rng(1).integers(0, 256, (*size, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    whole = Engine(make_model(), device="cpu", tile=128).upscale(image)
    tiled = Engine(make_model(), device="cpu", tile=32, batch=3).upscale(image)
    assert whole.size == (size[1] * 2, size[0] * 2)
    assert np.abs(np.asarray(whole, int) - np.asarray(tiled, int)).max() <= 1


def test_out_of_memory_falls_back_to_smaller_work(monkeypatch):
    engine = Engine(make_model(), device="cpu", tile=64, batch=4)
    real, seen = engine._run, []

    def flaky(pixels, tile, batch):
        seen.append((tile, batch))
        if len(seen) < 3:
            raise torch.cuda.OutOfMemoryError
        return real(pixels, tile, batch)

    monkeypatch.setattr(engine, "_run", flaky)
    assert engine.upscale(Image.new("RGB", (40, 40))).size == (80, 80)
    assert seen == [(64, 4), (64, 1), (32, 1)]


def test_out_of_memory_at_smallest_tile_is_raised(monkeypatch):
    engine = Engine(make_model(), device="cpu", tile=32, batch=1)

    def broken(*_):
        raise torch.cuda.OutOfMemoryError

    monkeypatch.setattr(engine, "_run", broken)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        engine.upscale(Image.new("RGB", (8, 8)))


def test_promotion_gate_and_rollback(tmp_path):
    registry = Registry(tmp_path)
    for version, score in [("v1", 25.0), ("v2", 26.0), ("v3", 25.5), ("v4", 19.0)]:
        save(registry, version, score)
    registry.promote("v1")
    registry.promote("v2")
    with pytest.raises(RegistryError, match="regresses"):
        registry.promote("v3")
    with pytest.raises(RegistryError, match="bicubic"):
        registry.promote("v4")
    with pytest.raises(RegistryError, match="already live"):
        registry.promote("v2")
    assert registry.active() == "v2"
    assert registry.rollback() == "v1"
    assert registry.active() == "v1"
    with pytest.raises(RegistryError, match="no earlier"):
        registry.rollback()


def test_registry_rejects_tampering_overwrites_and_bad_names(tmp_path):
    registry = Registry(tmp_path)
    save(registry, "v1", 25.0)
    registry.load("v1")
    with pytest.raises(RegistryError, match="immutable"):
        save(registry, "v1", 30.0)
    with pytest.raises(RegistryError, match="look like"):
        registry.card("../v1")
    with (tmp_path / "v1" / "model.pt").open("ab") as file:
        file.write(b"x")
    with pytest.raises(RegistryError, match="checksum"):
        registry.load("v1")
    with pytest.raises(RegistryError, match="checksum"):
        registry.promote("v1")
    assert registry.history() == []


def test_queue_order_retry_and_limit(tmp_path):
    store = JobStore(tmp_path / "q.db", max_queued=2)
    first, second = store.add(b"a"), store.add(b"b")
    with pytest.raises(QueueFull):
        store.add(b"c")
    assert store.claim() == (first, b"a")
    store.fail(first, "Boom")
    assert store.get(first).status == "queued"
    assert store.claim()[0] == first
    store.fail(first, "Boom")
    assert store.get(first).status == "failed"
    assert store.claim()[0] == second
    assert store.claim() is None


def test_restart_recovers_interrupted_jobs_once(tmp_path):
    store = JobStore(tmp_path / "q.db")
    job = store.add(b"a")
    store.claim()
    store.recover()
    assert store.get(job).status == "queued"
    store.claim()
    store.recover()
    assert store.get(job).status == "failed"


def test_purge_removes_only_old_finished_jobs(tmp_path):
    store = JobStore(tmp_path / "q.db")
    done, waiting = store.add(b"a"), store.add(b"b")
    store.claim()
    store.finish(done, b"out", "v1", 0.1)
    assert store.purge(3600) == 0
    assert store.purge(-1) == 1
    assert store.get(done) is None
    assert store.get(waiting).status == "queued"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_gpu_half_precision_matches_cpu():
    pixels = np.random.default_rng(2).integers(0, 256, (90, 130, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    cpu = Engine(make_model(), device="cpu", half=False).upscale(image)
    gpu = Engine(make_model(), device="cuda", half=True).upscale(image)
    assert np.abs(np.asarray(cpu, int) - np.asarray(gpu, int)).max() <= 2
