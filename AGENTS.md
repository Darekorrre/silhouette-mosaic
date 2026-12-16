# AGENTS.md

Guide for AI coding assistants (and humans) working on this repository.

## Layout

| Path | Role |
|---|---|
| `silhouette_mosaic.py` | The whole tool, a single file. numpy + Pillow + scipy; torch is optional (used for CUDA). `ffmpeg` only for video targets |
| `make_video.py` | Renders a result folder (`choices.npz`, `report.json`) into an MP4 or a single PNG. Pillow + ffmpeg. Panels are drawn at 3x and downsampled |
| `demo/fetch.py` | Downloads the public-domain / CC0 demo material listed in `demo/sources.json`, verifies SHA-1, and turns the Muybridge sheet into silhouette frames |
| `demo/samples/` | Pre-rendered demo outputs shown in the README |
| `tests/` | pytest suite on synthetic pictures (no ffmpeg, no torch needed) |

## Pipeline in `silhouette_mosaic.py`

1. `load_target` reads a video (ffmpeg, `--fps`) or a folder of frames, centre-crops to the `--size` aspect and returns grayscale frames. `load_picture` does the same crop for every library picture.
2. `edge_weights`: each pixel gets weight `sqrt(1 + 12 * exp(-(d / 3)^2))`, where `d` is the distance to the nearest pixel of the other colour. The 2 px band (`d <= 2`) is where **Match** is measured.
3. `Fitter.stage1` (per frame): greedy orthogonal matching pursuit on edge-weighted, centred luminance. At checkpoints (8, 12, 16, 24, 32, 40, 50 pictures) it calls `fit_colour` and stops once Match >= `--stage1-goal`. Identical target frames are fitted once.
4. `smooth_within_scenes`: Gaussian smoothing of the weights over time (`--smooth`), never across a scene cut (`scene_cuts`, mean change > 0.15).
5. `Fitter.stage3`: keep the `--max-images` pictures with the largest luminance weight and refit them with `fit_colour`.
6. `fit_colour`: per-channel weighted least squares (normal equations, `Backend.solve`), then `--steps` Adam steps on an edge-weighted logistic loss with sharpness 8. The gradient is written out by hand, so numpy and torch run the same maths.
7. `composite` renders `sigmoid(4 * (bias + sum w_i * picture_i - 0.5))`; `make_video.py` uses it at 960x720.

`Backend` wraps the handful of array ops that differ between numpy and torch. `--device auto` picks CUDA when torch sees a GPU, else numpy.

## Commands

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
python demo/fetch.py && python silhouette_mosaic.py demo/images/horse demo/images/library -o demo/out --fps 12
python make_video.py demo/out
```

## Conventions

- Keep `silhouette_mosaic.py` a single file. torch must stay optional: CI runs without it.
- `choices.npz` is sparse: `index` (frames x N, -1 = unused), `weight` (frames x N x 3), `bias` (frames x 3), `match` (frames, NaN when the frame has no edge), `pictures` (relative paths).
- Never commit copyrighted pictures or video. Only public-domain / CC0 files may go in `demo/`.

## Reuse

If you reuse or port this code, keep the MIT notice from `LICENSE` and link back to https://github.com/Darekorrre/silhouette-mosaic.
