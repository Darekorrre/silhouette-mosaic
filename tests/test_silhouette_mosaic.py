import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import silhouette_mosaic as sm

W, H = 48, 36


def _pictures(n=60, seed=0):
    """Smooth random colour pictures (low-frequency noise), uint8 (n, H, W, 3)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W] / max(W, H)
    out = []
    for _ in range(n):
        img = np.zeros((H, W, 3))
        for _ in range(4):
            fx, fy, ph = [*rng.uniform(0.5, 4, 2).tolist(), rng.uniform(0, 6)]
            img += np.sin(2 * np.pi * (fx * xx + fy * yy) + ph)[..., None] * rng.uniform(-1, 1, 3)
        img = (img - img.min()) / (np.ptp(img) + 1e-6)
        out.append((img * 255).astype(np.uint8))
    return np.stack(out)


def _disk(cx, cy, r=10):
    yy, xx = np.mgrid[0:H, 0:W]
    return (((xx - cx) ** 2 + (yy - cy) ** 2) > r * r).astype(np.float32)  # black disk on white


def test_edge_weights_peak_on_the_edge():
    s, band = sm.edge_weights(_disk(24, 18) > 0.5)
    s = s.reshape(H, W)
    assert s[18, 24 - 10] > s[18, 24] and s[18, 24 - 10] > s[0, 0]
    assert band.reshape(H, W)[18, 24 - 10] and not band.reshape(H, W)[18, 24]


def test_backend_solve_matches_lstsq():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(200, 6)).astype(np.float32)
    b = rng.normal(size=200).astype(np.float32)
    be = sm.Backend("numpy")
    x = be.numpy(be.solve(be.asarray(a), be.asarray(b)))
    assert np.allclose(x, np.linalg.lstsq(a, b, rcond=None)[0], atol=1e-3)


def test_scene_cuts_and_smoothing():
    t = np.stack([_disk(20, 18)] * 5 + [1 - _disk(20, 18)] * 5)
    assert sm.scene_cuts(t) == [0, 5, 10]
    rows = np.arange(10, dtype=np.float32)[:, None, None] * np.ones((10, 3, 3), np.float32)
    out = sm.smooth_within_scenes(rows, [0, 5, 10], 0.8)
    assert out[4, 0, 0] < 4.0 and out[5, 0, 0] > 5.0  # smoothed, but not across the cut


def test_run_reaches_a_good_match():
    pics = _pictures()
    target = np.stack([_disk(18 + 2 * k, 18) for k in range(4)])
    res = sm.run(target, pics, sm.Backend("numpy"), n_max=12, stage1_max=20, steps=30, log=lambda *_: None)
    assert res["index"].shape == (4, 12) and res["weight"].shape == (4, 12, 3)
    assert (res["index"] >= 0).sum(1).max() <= 12
    assert np.nanmean(res["match"]) > 0.6  # Match only counts the 2 px band around the edge
    frame = sm.composite(pics, res["index"][0], res["weight"][0], res["bias"][0])
    assert frame.shape == (H, W, 3) and frame.dtype == np.uint8
    dark = frame.mean(2) < 128
    assert (dark == (target[0] < 0.5)).mean() > 0.85


def test_uniform_frame_has_no_match_score():
    pics = _pictures(20)
    target = np.ones((1, H, W), np.float32)
    res = sm.run(target, pics, sm.Backend("numpy"), n_max=5, steps=5, log=lambda *_: None)
    assert np.isnan(res["match"][0])


def test_torch_backend_matches_numpy():
    pytest.importorskip("torch")
    pics = _pictures(30)
    target = np.stack([_disk(20, 18)])
    kw = {"n_max": 8, "stage1_max": 12, "steps": 20, "log": lambda *_: None}
    a = sm.run(target, pics, sm.Backend("numpy"), **kw)
    b = sm.run(target, pics, sm.Backend("cpu"), **kw)
    assert (a["index"] == b["index"]).all()
    assert np.allclose(a["match"], b["match"], atol=0.02)
