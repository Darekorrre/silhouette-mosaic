import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_video as mv


def test_canvas_draws_and_downsamples():
    c = mv.Canvas((200, 100))
    c.rect((10, 10, 100, 40), fill=(200, 0, 0), radius=4)
    c.label((20, 60), "Match 0.97", 24, (255, 255, 255))
    im = c.image()
    assert im.size == (200, 100)
    assert im.getpixel((50, 25))[0] > 150


class _FakePictures:
    def __getitem__(self, i):
        return np.full((180, 240, 3), (40 * i) % 256, np.uint8)


def test_side_panel_fits_forty_pictures():
    side = mv.SidePanel(mv.LEFT_W + 18, _FakePictures(), n_frames=10, max_images=40)
    index = np.arange(40)
    weight = np.linspace(-1, 1, 120, dtype=np.float32).reshape(40, 3)
    original = np.zeros((side.orig_h, side.w, 3), np.uint8)
    im = side.render(3, original, index, weight, 0.93)
    assert im.size == (side.w, mv.H)
    gx0, gy0, gx1, gy1 = side.grid
    cw = (gx1 - gx0 - (side.cols - 1) * 6) // side.cols
    rows = (40 + side.cols - 1) // side.cols
    assert gy0 + rows * (cw * 3 // 4 + 6) <= gy1
