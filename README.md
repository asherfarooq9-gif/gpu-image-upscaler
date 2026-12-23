# GPU Image Upscaler

Doubles the width and height of an image with a neural network. The repository covers the whole
path: train on an NVIDIA GPU, release a version only if it passes a quality check, serve it
through a job queue, and roll back without a restart.

## Results

Trained and measured on a laptop Quadro RTX 3000 (6 GB).

| Method | Held-out PSNR | Training time |
| --- | --- | --- |
| Bicubic resize (baseline) | 37.18 dB | none |
| `v1`, 16 channels, 2 blocks | 37.65 dB | 14 s |
| `v2`, 48 channels, 6 blocks (live) | **37.73 dB** | 41 s |

PSNR measures how close the output is to the original image. Higher is better.

Upscaling 1280x720 to 2560x1440 with `v2`, median time including CPU pre- and post-processing:

| Device | Precision | Tile batch | Median ms | Peak GPU MiB |
| --- | --- | --- | --- | --- |
| cuda | fp32 | 1 | 367 | 39 |
| cuda | fp32 | 4 | 391 | 151 |
| cuda | fp32 | 8 | 389 | 302 |
| cuda | fp16 | 1 | 296 | 30 |
| cuda | fp16 | 4 | 295 | 114 |
| cuda | fp16 | 8 | 293 | 227 |
| cpu | fp32 | 4 | 5080 | 0 |

Half precision (fp16) is about 25% faster here and uses less memory. Larger tile batches use more
memory without a speed gain on this GPU.

**Read these numbers with care.** The training data is two photos that ship with scikit-learn. The
left 75% of each photo trains the model and the right side is held out. This shows the pipeline
works and beats the baseline on that holdout. It does not show quality on other images. The model
is a small network of my own, not Real-ESRGAN or a diffusion model.

## How it works

```
POST image -> validate -> SQLite queue -> one GPU worker -> PNG result
                                              ^
                       model registry: promote / rollback
```

- **Tiled inference.** Large images are split into overlapping tiles, so GPU memory depends on the
  tile size and not on the image size. A test compares tiled with whole-image output to prove
  there are no seams.
- **Out-of-memory handling.** If the GPU runs out of memory, the engine lowers the batch size, then
  the tile size, and tries again.
- **Durable queue.** Jobs survive a restart. A job gets two attempts. A full queue returns HTTP 429.
- **Quality gate.** A version must beat bicubic, and may not score more than 0.05 dB below the live
  version. Versions cannot be overwritten, and weights are checked against a SHA-256 checksum.
- **Rollback.** The worker checks the live version between jobs, so a rollback needs no restart.

## Run it

Python 3.11+. Install a [PyTorch build for your GPU](https://pytorch.org/get-started/locally/)
first. Without a GPU the service uses the CPU.

```sh
pip install -e ".[dev,train]"
export UPSCALER_API_KEY="$(openssl rand -hex 16)"
export UPSCALER_ADMIN_KEY="$(openssl rand -hex 16)"
uvicorn --factory upscaler.app:from_environment
```

```sh
curl -H "Authorization: Bearer $UPSCALER_API_KEY" --data-binary @photo.jpg localhost:8000/v1/jobs
curl -H "Authorization: Bearer $UPSCALER_API_KEY" localhost:8000/v1/jobs/JOB_ID
curl -H "Authorization: Bearer $UPSCALER_API_KEY" localhost:8000/v1/jobs/JOB_ID/image -o big.png
```

| Endpoint | Key | Purpose |
| --- | --- | --- |
| `POST /v1/jobs` | user | Queue an 8-bit PNG, JPEG or WebP (10 MiB, 4 megapixels, 8192 pixels a side) |
| `GET /v1/jobs/{id}` | user | Status, attempts, model version, time |
| `GET /v1/jobs/{id}/image` | user | The result |
| `GET /v1/metrics` | admin | Queue counts, p50 and p95 time, peak GPU memory |
| `POST /v1/models/{version}/promote` | admin | Release a version through the gate |
| `POST /v1/models/rollback` | admin | Return to the previous version |
| `GET /healthz` | none | 503 if the worker has stopped |

Train and measure:

```sh
python -m upscaler.train v3 --steps 4000 --width 64 --blocks 8 --promote
python -m upscaler.benchmark
pytest -q
```

## Limits

- One process and one GPU worker. Start a single Uvicorn worker. Several machines would need a
  shared queue such as RabbitMQ or Redis.
- All users share one API key, so any user who knows a job ID can read it. Finished jobs are
  deleted after 24 hours.
- GitHub Actions has no GPU, so CI runs the CPU tests. The GPU test runs locally.

Built with Claude Code as a coding assistant. Sample photos: `china.jpg` by Ultomatt and
`flower.jpg` by dany13, both CC BY, loaded from scikit-learn and not copied here.
