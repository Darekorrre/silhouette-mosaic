"""Rebuild a black-and-white silhouette video from a folder of ordinary pictures.

Every frame is approximated by adding and subtracting at most N pictures (default 40),
each with its own weight per colour channel (negative weights allowed), plus a bias,
and passing the sum through a sigmoid:

    frame ~ sigmoid(A * (bias + sum_i w_i * picture_i - 0.5))

    python silhouette_mosaic.py target.mp4 pictures/ -o out --duration 10
    python silhouette_mosaic.py frames_dir/ pictures/ -o out --fps 12

Needs numpy, Pillow and scipy. Uses torch with CUDA when it is installed and a GPU is
available, otherwise numpy on the CPU. Video targets need an ``ffmpeg`` binary.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
STAGE1_CHECKPOINTS = (8, 12, 16, 24, 32, 40, 50, 64, 80, 100)


# ---------------------------------------------------------------- backend


class Backend:
    """The few array operations the fitter needs, on numpy (CPU) or torch (CPU / CUDA)."""

    def __init__(self, device: str = "auto"):
        """device: "auto" (CUDA if torch sees a GPU, else numpy), "cuda", "cpu" (torch) or "numpy"."""
        self.torch = None
        self.name = "numpy"
        if device == "numpy":
            return
        try:
            import torch
        except ImportError:
            if device == "auto":
                return
            raise SystemExit(f"--device {device} needs torch (pip install torch)") from None
        if device == "auto":
            if not torch.cuda.is_available():
                return
            device = "cuda"
        if device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda: torch does not see a CUDA GPU")
        self.torch = torch
        self.device = torch.device(device)
        self.name = f"torch-{device}"

    def asarray(self, a):
        if self.torch is None:
            return np.ascontiguousarray(a, dtype=np.float32)
        return self.torch.as_tensor(np.asarray(a, np.float32), device=self.device)

    def numpy(self, a) -> np.ndarray:
        if self.torch is None:
            return np.asarray(a)
        return a.detach().cpu().numpy()

    def with_bias(self, rows):
        """(k, n) rows -> (n, k + 1) design matrix with a column of ones."""
        if self.torch is None:
            return np.concatenate([rows.T, np.ones((rows.shape[1], 1), np.float32)], 1)
        one = self.torch.ones(rows.shape[1], 1, device=self.device)
        return self.torch.cat([rows.T, one], 1)

    def stack_cols(self, cols):
        if self.torch is None:
            return np.stack(cols, 1)
        return self.torch.stack(cols, 1)

    def solve(self, a, b):
        """Least squares via the normal equations with a tiny ridge (a is n x k)."""
        k = a.shape[1]
        g = a.T @ a
        eye = self.asarray(np.eye(k, dtype=np.float32))
        g = g + eye * (1e-6 * (float(g.diagonal().mean()) + 1e-12))
        if self.torch is None:
            return np.linalg.solve(g.astype(np.float64), (a.T @ b).astype(np.float64)).astype(np.float32)
        return self.torch.linalg.solve(g.double(), (a.T @ b).double()).float()

    def sigmoid(self, x):
        if self.torch is None:
            return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))
        return self.torch.sigmoid(x)

    def sqrt(self, x):
        return np.sqrt(x) if self.torch is None else self.torch.sqrt(x)


# ---------------------------------------------------------------- input


def parse_size(s: str) -> tuple[int, int]:
    w, h = s.lower().split("x")
    return int(w), int(h)


def center_crop(im: Image.Image, aspect: float) -> Image.Image:
    """Crop the largest centred box with width / height == aspect."""
    w, h = im.size
    if w / h > aspect:
        cw = round(h * aspect)
        x = (w - cw) // 2
        return im.crop((x, 0, x + cw, h))
    ch = round(w / aspect)
    y = (h - ch) // 2
    return im.crop((0, y, w, y + ch))


def load_picture(path: Path, size: tuple[int, int]) -> np.ndarray:
    """RGB uint8 array (h, w, 3), centre-cropped to the aspect of ``size``."""
    im = Image.open(path).convert("RGB")
    return np.asarray(center_crop(im, size[0] / size[1]).resize(size, Image.LANCZOS), np.uint8)


def list_pictures(folder: Path) -> list[Path]:
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXT)
    if not files:
        raise SystemExit(f"no pictures found in {folder}")
    return files


def load_target(
    path: Path,
    size: tuple[int, int],
    fps: float,
    start: float = 0.0,
    duration: float | None = None,
    frames: tuple[int, int] | None = None,
) -> np.ndarray:
    """Grayscale target frames as float32 (F, h, w) in 0..1.

    ``path`` is a video (decoded with ffmpeg at ``fps``) or a folder of images (one per frame).
    ``frames`` (first, end) selects frames by index and overrides ``start`` / ``duration``.
    """
    w, h = size
    if path.is_dir():
        files = list_pictures(path)
        if frames is not None:
            files = files[frames[0] : frames[1]]
        else:
            first = round(start * fps)
            end = None if duration is None else first + round(duration * fps)
            files = files[first:end]
        arr = [
            np.asarray(center_crop(Image.open(p).convert("L"), w / h).resize(size, Image.LANCZOS))
            for p in files
        ]
        out = np.stack(arr) if arr else np.zeros((0, h, w), np.uint8)
    else:
        if shutil.which("ffmpeg") is None:
            raise SystemExit("ffmpeg not found on PATH (needed to read a video target)")
        cmd = ["ffmpeg", "-v", "error"]
        crop = f"crop='min(iw,ih*{w}/{h})':'min(ih,iw*{h}/{w})'"
        vf = f"fps={fps},{crop},scale={w}:{h}:flags=lanczos,format=gray"
        if frames is not None:
            vf += f",select='between(n\\,{frames[0]}\\,{frames[1] - 1})'"
            cmd += ["-i", str(path), "-vf", vf, "-fps_mode", "passthrough"]
        else:
            cmd += ["-ss", f"{start:.3f}"] + (["-t", f"{duration:.3f}"] if duration else [])
            cmd += ["-i", str(path), "-vf", vf]
        raw = subprocess.run([*cmd, "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        out = np.frombuffer(raw, np.uint8).reshape(-1, h, w)
    if len(out) == 0:
        raise SystemExit("the selected range of the target has no frames")
    return out.astype(np.float32) / 255.0


# ---------------------------------------------------------------- fitting


def edge_weights(binary: np.ndarray, gain: float = 12.0, radius: float = 3.0):
    """Per-pixel weight that is high near the silhouette edge, and the 2 px band used for Match."""
    if binary.all() or not binary.any():
        d = np.full(binary.shape, 99.0)
    else:
        # distance to the nearest pixel of the other colour (1 on both sides of the edge)
        d = np.where(binary, distance_transform_edt(binary), distance_transform_edt(~binary))
    s = np.sqrt(1.0 + gain * np.exp(-((d / radius) ** 2))).astype(np.float32)
    return s.ravel(), (d <= 2).ravel()


@dataclass
class Fit:
    weights: object  # (k, 3) colour weights of the chosen pictures
    bias: object  # (3,)
    match: float


class Fitter:
    """Holds the picture library on the chosen backend and fits single frames."""

    def __init__(self, pictures: np.ndarray, be: Backend, sharpness: float = 8.0, steps: int = 50):
        self.be = be
        p = pictures.shape[0]
        self.X = be.asarray(pictures.reshape(p, -1, 3).astype(np.float32) / 255.0)  # (P, n, 3)
        self.luma = be.asarray(LUMA)
        self.Y = self.X @ self.luma  # (P, n) luminance
        self.Yc = self.Y - self.Y.mean(1)[:, None]
        self.sharpness = sharpness
        self.steps = steps

    def fit_colour(self, sel, tv, s, band) -> Fit:
        """Per-channel weighted least squares, then Adam on an edge-weighted logistic loss."""
        be = self.be
        Xs = self.X[sel]
        A = [be.with_bias(Xs[:, :, c]) for c in range(3)]  # (n, k + 1) per channel
        p = be.stack_cols([be.solve(A[c] * s[:, None], tv * s) for c in range(3)])  # (k + 1, 3)

        def luminance(p):
            return sum(self.luma[c] * (A[c] @ p[:, c]) for c in range(3))

        ww = s * s / (s * s).mean()
        m = p * 0
        v = p * 0
        b1, b2, lr, eps, a = 0.9, 0.999, 0.02, 1e-8, self.sharpness
        n = tv.shape[0]
        for it in range(1, self.steps + 1):
            q = be.sigmoid(a * (luminance(p) - 0.5))
            g = ww * (q - tv) * (a / n)  # d(loss) / d(luminance) of the weighted cross-entropy
            grad = be.stack_cols([self.luma[c] * (A[c].T @ g) for c in range(3)])
            m = b1 * m + (1 - b1) * grad
            v = b2 * v + (1 - b2) * grad * grad
            p = p - lr * (m / (1 - b1**it)) / (be.sqrt(v / (1 - b2**it)) + eps)
        match = float("nan")
        bn = be.numpy(band) > 0
        if bn.any():
            ok = be.numpy((luminance(p) > 0.5) == (tv > 0.5))
            match = float(ok[bn].mean())
        return Fit(p[:-1], p[-1], match)

    def stage1(self, target: np.ndarray, goal: float, max_images: int) -> np.ndarray:
        """Greedy pick (orthogonal matching pursuit on edge-weighted luminance) until Match >= goal.

        Returns a dense row (P + 1, 3): colour weights per picture, bias in the last row.
        """
        be = self.be
        binary = target > 0.5
        s_np, band_np = edge_weights(binary)
        s, band, tv = be.asarray(s_np), be.asarray(band_np), be.asarray(binary.ravel())
        Yw = self.Yc * s
        Yw = Yw / ((Yw * Yw).sum(1)[:, None] ** 0.5 + 1e-6)
        sel: list[int] = []
        res = (tv - tv.mean()) * s
        fit = None
        while len(sel) < max_images:
            c = be.numpy(abs(Yw @ res)).copy()
            c[sel] = -1
            sel.append(int(c.argmax()))
            B = be.with_bias(self.Y[sel]) * s[:, None]
            res = tv * s - B @ be.solve(B, tv * s)
            if len(sel) in STAGE1_CHECKPOINTS or len(sel) == max_images:
                fit = self.fit_colour(sel, tv, s, band)
                if not fit.match < goal:  # also stops on NaN (no edge in this frame)
                    break
        row = np.zeros((self.Y.shape[0] + 1, 3), np.float32)
        row[sel] = be.numpy(fit.weights)
        row[-1] = be.numpy(fit.bias)
        return row

    def stage3(self, target: np.ndarray, row: np.ndarray, n_max: int):
        """Keep the n_max pictures with the largest luminance weight and refit them."""
        be = self.be
        wl = row[:-1] @ LUMA
        nz = np.nonzero(np.abs(wl) > 1e-4)[0]
        top = nz[np.argsort(-np.abs(wl[nz]))[:n_max]]
        binary = target > 0.5
        s_np, band_np = edge_weights(binary)
        if not band_np.any() or len(top) == 0:  # no edge: keep the smoothed weights
            return top, row[top], row[-1], float("nan")
        fit = self.fit_colour(
            [int(i) for i in top], be.asarray(binary.ravel()), be.asarray(s_np), be.asarray(band_np)
        )
        return top, be.numpy(fit.weights), be.numpy(fit.bias), fit.match


def scene_cuts(target: np.ndarray, threshold: float = 0.15) -> list[int]:
    """Frame indices where a new scene starts (mean absolute change above ``threshold``)."""
    f = len(target)
    diff = np.abs(np.diff(target.reshape(f, -1), axis=0)).mean(1)
    return [0, *[int(i) + 1 for i in np.nonzero(diff > threshold)[0]], f]


def smooth_within_scenes(rows: np.ndarray, cuts: list[int], sigma: float) -> np.ndarray:
    out = rows.copy()
    if sigma <= 0:
        return out
    for a, b in itertools.pairwise(cuts):
        if b - a > 2:
            out[a:b] = gaussian_filter1d(rows[a:b], sigma, axis=0, mode="nearest")
    return out


def run(
    target: np.ndarray,
    pictures: np.ndarray,
    be: Backend,
    n_max: int = 40,
    stage1_goal: float = 0.95,
    stage1_max: int = 50,
    sigma: float = 0.8,
    steps: int = 50,
    log=print,
) -> dict:
    """Fit every target frame. Returns arrays for choices.npz."""
    fitter = Fitter(pictures, be, steps=steps)
    nf = len(target)
    rows = np.zeros((nf, len(pictures) + 1, 3), np.float32)
    cache: dict[bytes, np.ndarray] = {}
    t0 = time.time()
    for f in range(nf):
        key = np.packbits(target[f] > 0.5).tobytes()
        if key not in cache:
            cache[key] = fitter.stage1(target[f], stage1_goal, max(stage1_max, n_max))
        rows[f] = cache[key]
        if f % 25 == 0 or f == nf - 1:
            log(f"  stage 1  frame {f + 1}/{nf}  {time.time() - t0:.1f}s")
    rows = smooth_within_scenes(rows, scene_cuts(target), sigma)
    index = np.full((nf, n_max), -1, np.int32)
    weight = np.zeros((nf, n_max, 3), np.float32)
    bias = np.zeros((nf, 3), np.float32)
    match = np.full(nf, np.nan, np.float32)
    t1 = time.time()
    for f in range(nf):
        top, w, b, m = fitter.stage3(target[f], rows[f], n_max)
        index[f, : len(top)], weight[f, : len(top)], bias[f], match[f] = top, w, b, m
        if f % 25 == 0 or f == nf - 1:
            log(f"  stage 3  frame {f + 1}/{nf}  {time.time() - t1:.1f}s")
    return {"index": index, "weight": weight, "bias": bias, "match": match}


def composite(pictures: np.ndarray, index, weight, bias, sharpness: float = 4.0) -> np.ndarray:
    """Render one frame: sigmoid(sharpness * (bias + sum_i w_i * picture_i - 0.5)) as uint8 RGB.

    ``pictures`` is indexable by picture id and gives (h, w, 3) uint8 arrays.
    """
    acc = None
    for i, w in zip(index, weight, strict=True):
        if i < 0:
            continue
        term = pictures[int(i)].astype(np.float32) * (np.asarray(w, np.float32) / 255.0)
        acc = term if acc is None else acc + term
    if acc is None:
        acc = np.zeros((1, 1, 3), np.float32)
    acc = acc + np.asarray(bias, np.float32)
    out = 1.0 / (1.0 + np.exp(-sharpness * (acc - 0.5)))
    return (out * 255 + 0.5).clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("target", type=Path, help="black-and-white video, or a folder of frames")
    ap.add_argument("pictures", type=Path, help="folder of pictures to combine (searched recursively)")
    ap.add_argument("-o", "--out", type=Path, default=Path("mosaic_out"))
    ap.add_argument("--size", default="240x180", help="fitting resolution WxH (default 240x180)")
    ap.add_argument("-n", "--max-images", type=int, default=40, help="pictures per frame (default 40)")
    ap.add_argument("--fps", type=float, default=30.0, help="frame rate to decode / play the target at")
    ap.add_argument("--start", type=float, default=0.0, help="start of the target, seconds")
    ap.add_argument("--duration", type=float, default=None, help="length of the target, seconds")
    ap.add_argument("--frames", default=None, help="frame range FIRST:END (overrides --start/--duration)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "numpy"])
    ap.add_argument("--stage1-goal", type=float, default=0.95, help="stop the greedy pick at this Match")
    ap.add_argument("--stage1-max", type=int, default=50, help="most pictures tried in the greedy pick")
    ap.add_argument("--smooth", type=float, default=0.8, help="sigma (frames) of smoothing inside a scene")
    ap.add_argument("--steps", type=int, default=50, help="Adam steps of each refit")
    args = ap.parse_args(argv)

    size = parse_size(args.size)
    frames = None
    if args.frames:
        a, b = args.frames.split(":")
        frames = (int(a), int(b))
    be = Backend(args.device)
    t_start = time.time()
    print(f"backend: {be.name}")
    target = load_target(args.target, size, args.fps, args.start, args.duration, frames)
    files = list_pictures(args.pictures)
    print(f"target: {len(target)} frames at {size[0]}x{size[1]}  pictures: {len(files)}")
    pics = np.stack([load_picture(p, size) for p in files])
    t_fit = time.time()
    res = run(target, pics, be, args.max_images, args.stage1_goal, args.stage1_max, args.smooth, args.steps)
    t_end = time.time()

    args.out.mkdir(parents=True, exist_ok=True)
    rel = [str(p.relative_to(args.pictures)).replace("\\", "/") for p in files]
    np.savez_compressed(args.out / "choices.npz", pictures=np.array(rel), **res)
    m = res["match"][~np.isnan(res["match"])]
    used = res["index"][res["index"] >= 0]
    counts = np.bincount(used, minlength=len(files))
    report = {
        "target": str(args.target),
        "pictures": str(args.pictures),
        "frames": len(target),
        "first_frame": frames[0] if frames else round(args.start * args.fps),
        "fps": args.fps,
        "size": list(size),
        "max_images": args.max_images,
        "library_size": len(files),
        "backend": be.name,
        "match_mean": round(float(m.mean()), 4) if len(m) else None,
        "match_min": round(float(m.min()), 4) if len(m) else None,
        "frames_below_0.95": round(float((m < 0.95).mean()), 4) if len(m) else None,
        "pictures_used": int((counts > 0).sum()),
        "most_used": [[rel[i], int(counts[i])] for i in np.argsort(-counts)[:10] if counts[i] > 0],
        "seconds_fit": round(t_end - t_fit, 1),
        "seconds_total": round(t_end - t_start, 1),
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"Match mean {report['match_mean']}  min {report['match_min']}  fit {report['seconds_fit']} s")
    print(args.out / "choices.npz")


if __name__ == "__main__":
    main()
