"""Render a silhouette_mosaic result as a video, in the style of the original video.

Left: the frame rebuilt from the pictures.
Right: the original frame, every picture used in this frame (blue border = added,
red border = subtracted, brighter = larger weight), the frame number and the Match score.

    python make_video.py demo/out
    python make_video.py demo/out --still 10      # one PNG instead of the video

Needs Pillow and ffmpeg. Panels are drawn at 3x and downsampled, so lines and text stay smooth.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import silhouette_mosaic as sm

W, H, SS = 1280, 720, 3
LEFT_W = 960  # the rebuilt frame, 4:3
BG = (18, 20, 24)
TEXT = (226, 228, 232)
SUB = (160, 165, 175)
BLUE = (80, 150, 255)
RED = (255, 80, 90)
FONT_CANDIDATES = [
    "C:/Windows/Fonts/segoeui.ttf",
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
BOLD_CANDIDATES = [
    "C:/Windows/Fonts/seguisb.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


class Canvas:
    """A 3x RGB canvas of a given 1x size. Coordinates are given at 1x; ``image()`` downsamples."""

    def __init__(self, size: tuple[int, int], fill=BG):
        self.size = size
        self.im = Image.new("RGB", (size[0] * SS, size[1] * SS), fill)
        self.d = ImageDraw.Draw(self.im)
        self._fonts: dict[tuple[int, bool], object] = {}

    def font(self, size: int, bold: bool = False):
        key = (size, bold)
        if key not in self._fonts:
            self._fonts[key] = load_font(BOLD_CANDIDATES if bold else FONT_CANDIDATES, size * SS)
        return self._fonts[key]

    def rect(self, box, fill=None, outline=None, width=0, radius=0):
        xy = [v * SS for v in box]
        self.d.rounded_rectangle(xy, radius * SS, fill, outline, int(width * SS))

    def label(self, xy, s, size, fill, bold=False, anchor="la"):
        pos = (xy[0] * SS, xy[1] * SS)
        self.d.text(pos, s, fill, self.font(size, bold), anchor)

    def image(self) -> Image.Image:
        return self.im.resize(self.size, Image.LANCZOS)


def mix(c, a):
    """Colour ``c`` faded towards the background by 1 - a."""
    return tuple(int(b + (v - b) * a) for v, b in zip(c, BG, strict=True))


class Pictures:
    """Library pictures at one size, loaded on demand and kept in a small cache."""

    def __init__(self, root: Path, names: list[str], size: tuple[int, int], keep: int = 160):
        self.root, self.names, self.size, self.keep = root, names, size, keep
        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def __getitem__(self, i: int) -> np.ndarray:
        if i in self.cache:
            self.cache.move_to_end(i)
        else:
            self.cache[i] = sm.load_picture(self.root / self.names[i], self.size)
            if len(self.cache) > self.keep:
                self.cache.popitem(last=False)
        return self.cache[i]


class SidePanel:
    """The right-hand column: original frame, legend, grid of pictures, frame number, Match."""

    def __init__(self, x0: int, pictures: Pictures, n_frames: int, max_images: int):
        self.x0, self.w = x0, W - x0 - 12
        self.pictures, self.n_frames = pictures, n_frames
        self.fs = 24
        self.orig_h = self.w * 3 // 4
        self.legend_y = 12 + self.orig_h + 40
        self.grid = (0, self.legend_y + 40, self.w, H - 12 - 2 * (self.fs + 12))
        self.cols = self._cols(max_images)
        base = Canvas((self.w, H))
        base.label((0, 12 + self.orig_h + 8), "Original", self.fs, SUB)
        sq, y = 16, self.legend_y + self.fs / 2
        base.rect((0, y - sq / 2, sq, y + sq / 2), fill=BLUE, radius=3)
        base.label((sq + 8, y), "Positive", self.fs, SUB, anchor="lm")
        x = sq + 8 + base.d.textlength("Positive", base.font(self.fs)) / SS + 20
        base.rect((x, y - sq / 2, x + sq, y + sq / 2), fill=RED, radius=3)
        base.label((x + sq + 8, y), "Negative", self.fs, SUB, anchor="lm")
        self.base = base

    def _cols(self, n: int) -> int:
        gx0, gy0, gx1, gy1 = self.grid
        cols = 4
        while True:
            cw = (gx1 - gx0 - (cols - 1) * 6) // cols
            if ((n + cols - 1) // cols) * (cw * 3 // 4 + 6) <= gy1 - gy0:
                return cols
            cols += 1

    def render(self, frame: int, original: np.ndarray, index, weight, match: float) -> Image.Image:
        c = Canvas((self.w, H))
        c.im.paste(self.base.im)
        used = [(int(i), float(np.asarray(w) @ sm.LUMA)) for i, w in zip(index, weight, strict=True)]
        used = [t for t in used if t[0] >= 0]
        used.sort(key=lambda t: -abs(t[1]))
        gx0, gy0, _, _ = self.grid
        cw = (self.grid[2] - gx0 - (self.cols - 1) * 6) // self.cols
        ch = cw * 3 // 4
        mx = max((abs(w) for _, w in used), default=1.0) or 1.0
        cells = []
        for m, (i, w) in enumerate(used):
            r, k = divmod(m, self.cols)
            x, y = gx0 + k * (cw + 6), gy0 + r * (ch + 6)
            a = abs(w) / mx
            border = mix(BLUE if w > 0 else RED, 0.25 + 0.75 * a)
            c.rect((x - 2, y - 2, x + cw + 2, y + ch + 2), fill=border, radius=3)
            cells.append((i, a, x, y))
        bottom = H - 12 - self.fs
        c.label((0, bottom - self.fs - 12), f"Frame {frame + 1} / {self.n_frames}", self.fs, SUB)
        score = "-" if np.isnan(match) else f"{match:.2f}"
        c.label((0, bottom), f"Match {score}", self.fs, TEXT, bold=True)
        im = c.image()
        # photographs are pasted at 1x after the downsample, straight from the source size
        im.paste(Image.fromarray(original).resize((self.w, self.orig_h), Image.LANCZOS), (0, 12))
        for i, a, x, y in cells:
            t = Image.fromarray(self.pictures[i]).resize((cw, ch), Image.LANCZOS)
            im.paste(Image.blend(Image.new("RGB", (cw, ch), BG), t, 0.35 + 0.65 * a), (x, y))
        return im


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("result", type=Path, help="output folder of silhouette_mosaic.py")
    ap.add_argument("-o", "--out", type=Path, default=None, help="video file (default: <result>/mosaic.mp4)")
    ap.add_argument("--sharpness", type=float, default=4.0, help="contrast of the rebuilt frame (default 4)")
    ap.add_argument("--still", type=int, default=None, help="write only this frame (0-based) as a PNG")
    args = ap.parse_args(argv)

    res = args.result
    ch = np.load(res / "choices.npz")
    rep = json.loads((res / "report.json").read_text(encoding="utf-8"))
    names = [str(n) for n in ch["pictures"]]
    index, weight, bias, match = ch["index"], ch["weight"], ch["bias"], ch["match"]
    nf, fps = len(index), float(rep["fps"])
    first = int(rep["first_frame"])
    left = Pictures(Path(rep["pictures"]), names, (LEFT_W, H))
    side = SidePanel(LEFT_W + 18, Pictures(Path(rep["pictures"]), names, (240, 180)), nf, index.shape[1])
    orig_size = (side.w * 2, side.orig_h * 2)
    target = sm.load_target(Path(rep["target"]), orig_size, fps, frames=(first, first + nf))
    target = (np.repeat(target[..., None], 3, -1) * 255 + 0.5).astype(np.uint8)

    def frame(f: int) -> np.ndarray:
        out = np.empty((H, W, 3), np.uint8)
        out[:] = BG
        out[:, :LEFT_W] = sm.composite(left, index[f], weight[f], bias[f], args.sharpness)
        panel = side.render(f, target[f], index[f], weight[f], float(match[f]))
        out[:, side.x0 : side.x0 + side.w] = np.asarray(panel)
        return out

    if args.still is not None:
        path = args.out or res / f"frame_{args.still:04d}.png"
        Image.fromarray(frame(args.still)).save(path)
        print(path)
        return

    out = args.out or res / "mosaic.mp4"
    enc = ["-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p"]
    enc += ["-movflags", "+faststart"]
    src = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps:g}", "-i", "-"]
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", *src, *enc, str(out)], stdin=subprocess.PIPE)
    for f in range(nf):
        ff.stdin.write(frame(f).tobytes())
        if f % 30 == 0:
            print(f"  frame {f}/{nf}", file=sys.stderr)
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed while encoding the video")
    print(out)


if __name__ == "__main__":
    main()
