"""Download the demo material listed in sources.json and build the target frames.

    python demo/fetch.py

- demo/images/horse_sheet.jpg: Muybridge, *The Horse in Motion* (1878), public domain
- demo/images/library/NNN.jpg: ~300 paintings from The Met Open Access (CC0)
- demo/images/horse/NNNN.png: the 11 gallop photographs as black-on-white silhouettes,
  looped (written by this script)

Everything goes to demo/images/ (ignored by git). Files that are already there and
match their checksum are skipped, so the script can be re-run safely.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
IMAGES = HERE / "images"
USER_AGENT = "silhouette-mosaic-demo-fetch/0.1 (+https://github.com/Darekorrre/silhouette-mosaic)"
FRAME_SIZE = (480, 360)


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, expected_sha1: str) -> bool:
    """Download ``url`` to ``dest`` unless it is already there. Returns True if it fetched."""
    if dest.exists() and sha1(dest) == expected_sha1:
        return False
    tmp = dest.with_suffix(dest.suffix + ".part")
    for wait in (5, 20, 60, 120):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r, tmp.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503):
                raise
            print(f"    server busy ({e.code}), retrying in {wait}s")
            time.sleep(wait)
    else:
        raise SystemExit(f"could not download {url}")
    if sha1(tmp) != expected_sha1:
        tmp.unlink()
        raise SystemExit(f"checksum mismatch for {dest.name}")
    tmp.replace(dest)
    return True


def silhouette(panel: np.ndarray, dark: float = 95, min_hole: int = 80) -> np.ndarray:
    """Boolean mask of the horse and rider in one grayscale panel of the sheet."""
    m = ndi.gaussian_filter(panel, 1.0) < dark
    m = ndi.binary_opening(m, np.ones((3, 3)))
    lab, n = ndi.label(m)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    m = lab == int(np.argmax(sizes)) + 1  # the largest dark blob; drops numbers and track lines
    holes, nh = ndi.label(~m)
    areas = ndi.sum(np.ones_like(m), holes, range(1, nh + 1))
    return m | np.isin(holes, 1 + np.nonzero(areas < min_hole)[0])  # fill specks, keep gaps between legs


def build_frames(sheet: Path, target: dict, out: Path) -> int:
    """Cut the gallop panels out of the sheet and write a looped silhouette sequence."""
    out.mkdir(parents=True, exist_ok=True)
    gray = np.asarray(Image.open(sheet).convert("L"), np.float32)
    poses = []
    for x0, y0, x1, y1 in target["panels"]:
        mask = silhouette(gray[y0:y1, x0:x1])
        h, w = mask.shape
        cw = round(w * target["frame_scale"])
        ch = max(h, round(cw * FRAME_SIZE[1] / FRAME_SIZE[0]))
        cw = round(ch * FRAME_SIZE[0] / FRAME_SIZE[1])
        canvas = np.ones((ch, cw), np.uint8) * 255  # white margin around the panel
        oy, ox = (ch - h) // 2, (cw - w) // 2
        canvas[oy : oy + h, ox : ox + w] = np.where(mask, 0, 255)
        poses.append(Image.fromarray(canvas).resize(FRAME_SIZE, Image.LANCZOS))
    n = 0
    for _ in range(target["loops"]):
        for im in poses:
            im.save(out / f"{n:04d}.png")
            n += 1
    return n


def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # titles may not fit the console encoding
        stream.reconfigure(errors="replace")
    src = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    (IMAGES / "library").mkdir(parents=True, exist_ok=True)
    tg = src["target"]
    jobs = [(tg, IMAGES / "horse_sheet.jpg")]
    jobs += [(s, IMAGES / "library" / s["file"]) for s in src["library"]]
    for n, (s, dest) in enumerate(jobs, 1):
        if download(s["url"], dest, s["sha1"]):
            print(f"[{n}/{len(jobs)}] {dest.name}  {s.get('title', '')[:60]}")
            time.sleep(0.5)  # be polite to the servers
    frames = build_frames(IMAGES / "horse_sheet.jpg", tg, IMAGES / "horse")
    print(f"done: {len(jobs) - 1} paintings, {frames} target frames in {IMAGES}")


if __name__ == "__main__":
    main()
