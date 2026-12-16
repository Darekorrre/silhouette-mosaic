# silhouette-mosaic

[![CI](https://github.com/Darekorrre/silhouette-mosaic/actions/workflows/ci.yml/badge.svg)](https://github.com/Darekorrre/silhouette-mosaic/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

[日本語](README.ja.md)

Rebuilds a black-and-white silhouette video by adding and subtracting ordinary pictures.

https://github.com/user-attachments/assets/b245ad02-a410-4d6f-9cda-56c3b6481795

*Demo (sound off): Muybridge's galloping horse (1878) rebuilt from 300 paintings, at most 40 per frame. Made with `make_video.py`.*

Each frame of the target is approximated by at most 40 pictures from a library. Every picture gets one weight per colour channel, which may be negative, so a picture can be added or subtracted; a bias is added and the sum is passed through a sigmoid to push it towards black and white. The pictures and their weights are chosen again for every frame.

Video: [YouTube](https://youtu.be/Ryw6ny3tgbM) — *Bad Apple!!* rebuilt from Vocaloid song thumbnails.

## Demo

Target: the 11 gallop photographs of Eadweard Muybridge's *The Horse in Motion* (1878), turned into silhouettes and looped 4 times (44 frames at 12 fps). Library: 300 paintings from The Met Open Access. All public domain / CC0.

![Frame of the demo video](demo/samples/frame.png)

| File | |
|---|---|
| [mosaic.mp4](demo/samples/mosaic.mp4) | The demo video |
| [frame.png](demo/samples/frame.png) | One frame of it |

## Requirements

- Python 3.10+
- numpy, Pillow, scipy (installed by `pip install -e .`)
- [ffmpeg](https://ffmpeg.org/) on your `PATH`, for video targets and for `make_video.py`
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Debian / Ubuntu: `sudo apt install ffmpeg`
- Optional: [PyTorch](https://pytorch.org/get-started/locally/) with CUDA. If torch sees a GPU, it is used; otherwise everything runs on numpy.

## Quick start

```bash
git clone https://github.com/Darekorrre/silhouette-mosaic
cd silhouette-mosaic
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .

python demo/fetch.py
python silhouette_mosaic.py demo/images/horse demo/images/library -o demo/out --fps 12
python make_video.py demo/out
```

`fetch.py` downloads the Muybridge sheet and 300 paintings (~30 MB, about 3.5 minutes with pauses between requests), verifies their checksums and writes 44 silhouette frames to `demo/images/horse/`. Without torch the fit takes about 10 s on a CPU, the video about 20 s.

The video is written to `demo/out/mosaic.mp4`.

## Make a video

`make_video.py` turns a result into a video like the one above (1280x720): the rebuilt frame on the left; on the right the original frame, every picture used in this frame (blue border = added, red = subtracted, brighter = larger weight), the frame number and the Match score.

```bash
python make_video.py demo/out                 # demo/out/mosaic.mp4
python make_video.py demo/out --still 10      # demo/out/frame_0010.png
```

## Your own video

```bash
python silhouette_mosaic.py bad_apple.mp4 pictures/ -o out/ --duration 10
python make_video.py out/
```

The target should be black and white (a shadow-art video, a silhouette animation). It can be a video file or a folder of frames.

| Argument | Default | Description |
|---|---|---|
| `target` | | Video file (any format ffmpeg can read) or folder of frames |
| `pictures` | | Folder of pictures (searched recursively, `.jpg .png .webp .bmp`) |
| `-o`, `--out` | `mosaic_out` | Output folder |
| `-n`, `--max-images` | `40` | Pictures per frame |
| `--size` | `240x180` | Fitting resolution. Target and pictures are centre-cropped to this aspect |
| `--fps` | `30` | Frame rate to decode a video at / to play a folder of frames at |
| `--start`, `--duration` | | Part of the target to use, in seconds |
| `--frames` | | Frame range `FIRST:END` instead of `--start` / `--duration` |
| `--device` | `auto` | `auto` (CUDA if available, else numpy), `cuda`, `cpu` (torch) or `numpy` |
| `--stage1-goal` | `0.95` | Stop adding pictures in the first pass once Match reaches this |
| `--stage1-max` | `50` | Most pictures tried in the first pass |
| `--smooth` | `0.8` | Smoothing of the weights over time, in frames (0 = off). Never across a scene cut |
| `--steps` | `50` | Optimizer steps per refit |

## Output

| File | Contents |
|---|---|
| `choices.npz` | Per frame: picture index (`-1` = unused), colour weights, bias, Match |
| `report.json` | Mean / min Match, number of pictures used, most used pictures, time |

## How it works

```
target frame ──▶ black / white mask, edge weight per pixel (high within ~3 px of the edge)

for each frame:
  1. greedy pick: add the picture whose luminance best explains the residual,
     refit all weights by least squares, repeat
     every few pictures: refit colour weights (step 4) and stop once Match ≥ 0.95
2. smooth the weights over time inside each scene
3. keep the 40 pictures with the largest weight
4. refit: least squares per colour channel, then 50 Adam steps on an
   edge-weighted logistic loss

render: sigmoid(4 · (bias + Σ wᵢ · pictureᵢ − 0.5))
```

- Weights are per colour channel and can be negative: a picture can be added in red and subtracted in blue.
- Pixels near the edge of the silhouette weigh up to √13 ≈ 3.6 times more than flat areas, so the outline is fitted first.
- **Match** = share of pixels within 2 px of the silhouette's edge that land on the right side of 50 % grey (1 = perfect). Frames without an edge (all black or all white) have no Match.
- Smoothing over time keeps the same pictures from flickering in and out between neighbouring frames. Identical target frames are fitted once.

## How the video differs from this code

The video was made with the same steps, but on a much larger scale: the *Bad Apple!!* PV (6,572 frames) and 786 Vocaloid song thumbnails, fitted on a GPU for every frame and rendered at 1920x1080. That code was a set of one-off scripts; this repository is the general version, cleaned up into one file.

One fix: in the video's code the distance to the edge was computed as `min(edt(mask), edt(~mask))`, which is 0 everywhere. So the edge weighting was flat and its Match counted every pixel. This code measures the distance to the other colour, as intended; its Match only looks at the edge band, so it is a stricter number than the one shown in the video.

## Performance

Measured on the demo (44 frames, 11 of them unique, 300 pictures, 40 per frame), fitting time only. CPU = Ryzen 7 5700X (numpy), GPU = GeForce RTX 5070 (torch 2.11, CUDA 12.8).

| `--size` | Match | CPU (numpy) | GPU (CUDA) |
|---|---|---|---|
| `240x180` (default) | 0.61 | 10 s | 7 s |
| `480x360` | 0.54 | 47 s | 9 s |

`make_video.py` takes about 20 s for the demo video on the CPU.

In the demo the outline comes out soft (see the frame above): most of the paintings are dark and low in contrast, and the horse's legs are only a few pixels wide at `240x180`.

Time grows with (number of frames) × (number of pictures) × (fitting resolution).

## Rights

- The only pictures and video in this repository are the demo outputs, rendered from public-domain / CC0 material ([demo/sources.json](demo/sources.json)).
- The output is a derivative of both the target video and the pictures. Use material you own or are allowed to use.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

## About

This is the tool behind the video, published as is. Most of the code was written with [Claude](https://claude.com/claude-code); the method choices, testing and the video are ours.

If you use it in a video or a project, a link back to this repository or the video is appreciated.

Issues and pull requests are welcome. This is a side project, so replies may be slow.

More tools: [github.com/Darekorrre](https://github.com/Darekorrre)

## License

[MIT](LICENSE). Demo material is public domain / CC0 ([demo/sources.json](demo/sources.json)).
