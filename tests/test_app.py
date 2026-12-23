import io
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_core import save

from upscaler import app as app_module
from upscaler.app import create_app
from upscaler.registry import Registry

USER = {"Authorization": "Bearer user-key-0123456789"}
ADMIN = {"Authorization": "Bearer admin-key-0123456789"}


def png(size=(20, 12)):
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 30, 90)).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def client(tmp_path):
    registry = Registry(tmp_path / "models")
    save(registry, "v1", 25.0)
    save(registry, "v2", 26.0)
    registry.promote("v1")
    app = create_app(
        api_key="user-key-0123456789", admin_key="admin-key-0123456789",
        data_dir=tmp_path / "data", models_dir=tmp_path / "models", device="cpu",
    )
    with TestClient(app) as test_client:
        yield test_client


def upscale(client):
    job = client.post("/v1/jobs", content=png(), headers=USER)
    assert job.status_code == 202
    url = f"/v1/jobs/{job.json()['id']}"
    deadline = time.time() + 20
    while time.time() < deadline:
        body = client.get(url, headers=USER).json()
        if body["status"] in ("done", "failed"):
            return url, body
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_image_goes_through_the_queue(client):
    url, body = upscale(client)
    assert (body["status"], body["model"]) == ("done", "v1")
    image = Image.open(io.BytesIO(client.get(f"{url}/image", headers=USER).content))
    assert image.size == (40, 24)
    assert client.get("/v1/metrics", headers=ADMIN).json()["jobs"]["done"] == 1


def test_promote_and_rollback_without_restart(client):
    assert client.post("/v1/models/v2/promote", headers=ADMIN).json() == {"active_model": "v2"}
    assert upscale(client)[1]["model"] == "v2"
    assert client.post("/v1/models/rollback", headers=ADMIN).json() == {"active_model": "v1"}
    assert upscale(client)[1]["model"] == "v1"
    assert client.post("/v1/models/rollback", headers=ADMIN).status_code == 409


def test_keys_are_separate(client):
    assert client.post("/v1/jobs", content=png()).status_code == 401
    assert client.post("/v1/models/rollback", headers=USER).status_code == 401
    assert client.get("/v1/metrics", headers=USER).status_code == 401
    assert client.get("/healthz").json() == {"worker": True}


def test_bad_uploads_are_rejected(client, monkeypatch):
    def status(data):
        return client.post("/v1/jobs", content=data, headers=USER).status_code

    assert status(b"") == 422
    assert status(b"not an image") == 422
    assert status(png()[:-30]) == 422
    assert status(png((2001, 2000))) == 413
    assert status(png((8193, 1))) == 413
    deep = io.BytesIO()
    Image.new("I;16", (8, 8), 30000).save(deep, "PNG")
    assert status(deep.getvalue()) == 422
    monkeypatch.setattr(app_module, "MAX_BYTES", 10)
    assert status(png()) == 413


def test_weak_or_shared_keys_are_refused(tmp_path):
    for api_key, admin_key in [("short", "admin-key-0123456789"), ("same-key-0123456789",) * 2]:
        with pytest.raises(ValueError, match="keys"):
            create_app(api_key=api_key, admin_key=admin_key, data_dir=tmp_path, models_dir=tmp_path)
