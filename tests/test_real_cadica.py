"""Runs on: M4 (CPU only). Tests for src/flowsplat/real/cadica.py (Step 6.1)."""

import numpy as np

from flowsplat.real import cadica as rc


def _synthetic_video(u_px_s=200.0, t0=0.6, n=40, size=128, wobble=0):
    """Dark curved vessel that fills from its left end at u px/s (plug flow)."""
    t = np.arange(n) / rc.FPS
    cols = np.arange(10, size - 10)
    rows0 = 64 + 15 * np.sin(cols / 25.0)
    frames = np.full((n, size, size), 150.0, np.float32)
    rr, cc = np.mgrid[0:size, 0:size]
    for k in range(n):
        dy = wobble * np.sin(2 * np.pi * 1.2 * t[k])  # heartbeat-like motion
        front = u_px_s * (t[k] - t0)
        for c, r in zip(cols, rows0):
            seg = np.hypot(np.diff(rows0[: c - cols[0] + 1]), 1).sum()  # arc length to this column
            if seg <= front:
                frames[k][(np.abs(rr[:, c] - (r + dy)) <= 2), c] = 90.0
    seeds = [(rows0[0], cols[0]), (rows0[-1], cols[-1])]
    return frames, t, seeds


def test_plug_velocity_recovered_on_synthetic_video():
    frames, t, seeds = _synthetic_video(u_px_s=200.0)
    con = rc.vessel_contrast(frames)
    path, s = rc.centerline_2d(con[-1], seeds)
    ky = rc.subtract_baseline(rc.kymograph(con, path), rc.pre_contrast_frames(rc.kymograph(con, path)))
    u, lo, hi, n = rc.plug_velocity_px(s, rc.arrival_times(ky, t))
    assert n > 50
    assert abs(u - 200.0) / 200.0 < 0.1
    assert lo <= u <= hi


def test_motion_tolerance():
    frames, t, seeds = _synthetic_video(u_px_s=150.0, wobble=3)
    con = rc.vessel_contrast(frames)
    path, s = rc.centerline_2d(con[-1], seeds)
    raw = rc.kymograph(con, path)
    ky = rc.subtract_baseline(raw, rc.pre_contrast_frames(raw))
    u, *_ = rc.plug_velocity_px(s, rc.arrival_times(ky, t))
    assert abs(u - 150.0) / 150.0 < 0.15


def test_timi_frame_count():
    s = np.arange(0, 200.0)
    t_arr = 0.5 + s / 250.0  # 0.8 s transit over the path
    tfc, ctfc, transit = rc.timi_frame_count(s, t_arr)
    # medians of the first / last 10 % of the path: s about 10 and 189
    assert abs(transit - (189.5 - 9.5) / 250.0) < 0.02
    assert abs(tfc - transit * 30) < 1e-9 and abs(ctfc - tfc / 1.7) < 1e-9
