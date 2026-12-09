"""Step 6.1: plug-flow transport fit on real monoplane angiograms (CADICA).

Runs on: M4 (CPU, numpy / scipy / scikit-image).

Plan, Step 6.1 (no 4DRGS or PUNCH data arrived): "CADICA (monoplane):
select 5 to 10 LAD videos with clear contrast, fit the transport model
(bolus arrival time) on the real vessel, compare velocity with TIMI frame
count, and check the physiological range (rest 10 to 20 cm/s)."

CADICA has one view per video, so the 3D part of FlowSplat (Gaussian
geometry from a rotational sequence) cannot run here. What runs is the
transport model of FlowSplat reduced to the projected vessel: plug flow,
arrival time t(s) = t0 + s / u along the 2D LAD centerline. The projected
length is shorter than the true length (foreshortening), so u is a lower
bound of the true mean velocity.

Pipeline per video:
  1. vessel contrast per frame: local background minus intensity;
  2. LAD centerline on a filled reference frame: minimal path on a Frangi
     vesselness cost between two seed points (ostium, distal LAD);
  3. kymograph along the centerline, with a search along the local normal
     to tolerate cardiac motion;
  4. arrival time per point (half rise) and plug-flow velocity;
  5. velocity in cm/s with a nominal pixel size range (no calibration);
  6. TIMI frame count from the arrival times at the two ends.
"""

from __future__ import annotations

import glob
import os

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.stats import theilslopes


# CADICA acquisition: DICOM at 10 frames per second, 512 x 512 PNG frames.
# Ref: Jimenez-Partinen et al., CADICA, Expert Systems 2024 (arXiv:2402.00570),
# acquisition protocol section; also the Mendeley data record (p9bpx9ctcv).
FPS = 10.0

# Pixel size at the vessel. CADICA gives no DICOM spacing and the guiding
# catheter could not be identified reliably at 512 x 512 for a catheter
# calibration, so a nominal range is used: 0.25 to 0.40 mm per pixel at the
# heart (Artis zee flat detector, cardiac fields of view of about 20 to 25 cm
# at a 512 matrix, geometric magnification about 1.3 to 1.5). UNVERIFIED
# assumption; velocities are reported in px/s and as this range.
MM_PER_PX_RANGE = (0.25, 0.40)

# TIMI frame count. Ref: Gibson et al., Circulation 1996, "TIMI frame count:
# a quantitative method of assessing coronary artery flow": frames counted
# at 30 fps; LAD count divided by 1.7 (corrected TFC); normal corrected TFC
# about 21 +- 3 frames. Section / table numbers UNVERIFIED.
TFC_FPS = 30.0
TFC_LAD_CORRECTION = 1.7

BG_SIGMA_PX = 12.0  # OURS: background scale, larger than a coronary (about 3 to 10 px)
MOTION_RADIUS_PX = 15  # OURS: normal search radius for cardiac motion (about 3 to 5 mm)
END_TRIM_PX = 8  # OURS: ends excluded from the fit (catheter tip, distal taper)
END_FRAC = 0.1  # OURS: first / last 10 % of the path for the TIMI frame count


def list_frames(video_dir):
    """Sorted PNG frame paths of one CADICA video folder (`.../pX/vY`).

    Ref: CADICA readme (folder layout `pX/vY/input/pX_vY_000ZZ.png`)."""
    return sorted(glob.glob(os.path.join(video_dir, "input", "*.png")))


def load_video(video_dir):
    """Frames as float32 (T, H, W) in [0, 255] and times in seconds.

    Ref: CADICA readme (layout), FPS above (timing)."""
    from PIL import Image

    paths = list_frames(video_dir)
    frames = np.stack([np.asarray(Image.open(p).convert("L"), dtype=np.float32) for p in paths])
    return frames, np.arange(len(frames)) / FPS


def vessel_contrast(frames, bg_sigma=BG_SIGMA_PX):
    """Contrast agent signal per frame: local background minus intensity.

    Contrast-filled vessels are darker than their surroundings; a Gaussian
    background removes the slowly varying anatomy. Ref: OURS (simple
    background subtraction; no mask frame exists in CADICA, unlike DSA)."""
    f = np.asarray(frames, np.float32)
    if f.ndim == 2:
        f = f[None]
    out = np.empty_like(f)
    for i in range(len(f)):
        sm = gaussian_filter(f[i], 1.0)
        out[i] = np.clip(gaussian_filter(f[i], bg_sigma) - sm, 0, None)
    return out


def centerline_2d(contrast_ref, seeds, step_px=1.0, smooth_px=2.0):
    """2D centerline between seed points on a filled reference frame.

    Minimal path on the cost 1 / (vesselness + eps) through the ordered
    seeds (ostium first). Returns (N, 2) points (row, col) resampled at
    `step_px` arc length, and the arc length s in pixels.

    Ref: Frangi et al., MICCAI 1998 (vesselness, as in skimage.filters.frangi);
    minimal path: skimage.graph.route_through_array (Dijkstra). Seeds and
    their order: OURS (manual)."""
    from skimage.filters import frangi
    from skimage.graph import route_through_array

    v = frangi(contrast_ref, sigmas=(1.5, 2.5, 3.5, 5.0), black_ridges=False)
    v = v / (v.max() + 1e-12)
    cost = 1.0 / (v + 1e-3)
    pts = []
    for a, b in zip(seeds[:-1], seeds[1:]):
        path, _ = route_through_array(cost, tuple(int(x) for x in a), tuple(int(x) for x in b),
                                      fully_connected=True, geometric=True)
        pts.extend(path if not pts else path[1:])
    p = np.asarray(pts, float)
    p = gaussian_filter1d(p, smooth_px, axis=0, mode="nearest")
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = np.arange(0.0, seg[-1], step_px)
    out = np.stack([np.interp(s, seg, p[:, 0]), np.interp(s, seg, p[:, 1])], axis=1)
    return out, s


def path_normals(path):
    """Unit normals (row, col) of a 2D polyline. Ref: OURS."""
    d = np.gradient(path, axis=0)
    d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    return np.stack([-d[:, 1], d[:, 0]], axis=1)


def kymograph(contrast, path, radius=MOTION_RADIUS_PX):
    """Signal along the centerline for every frame, (N points, T frames).

    For each point the frame is sampled along the local normal within
    +- `radius` pixels and the maximum is kept, so a vessel that moves
    sideways with the heartbeat by up to `radius` pixels is still sampled.
    Frames are lightly smoothed first. Ref: OURS (motion tolerance);
    kymograph along the vessel as in PUNCH (Fig 2)."""
    nrm = path_normals(path)
    offs = np.arange(-radius, radius + 1, 1.0)
    pts = path[:, None, :] + offs[None, :, None] * nrm[:, None, :]  # (N, O, 2)
    flat = pts.reshape(-1, 2).T
    rows = np.empty((len(path), len(contrast)), np.float32)
    for t in range(len(contrast)):
        f = gaussian_filter(contrast[t], 1.0)
        rows[:, t] = map_coordinates(f, flat, order=1, mode="nearest").reshape(len(path), len(offs)).max(axis=1)
    return rows


def arrival_times(kymo, t, frac=0.5, plateau_pct=90.0):
    """Arrival time per point: first crossing of `frac` x plateau, where the
    plateau is the `plateau_pct` percentile of the 3-frame median-filtered
    curve (robust to single bright frames from cardiac motion). Linear
    interpolation between frames; NaN for flat curves.

    Ref: half-rise arrival as in baselines/tdc.half_rise_times (B1);
    median filter and percentile plateau: OURS (real data)."""
    from scipy.ndimage import median_filter

    k = median_filter(np.asarray(kymo, float), size=(1, 3), mode="nearest")
    plateau = np.percentile(k, plateau_pct, axis=1)
    gmax = np.nanmax(plateau) if len(plateau) else 0.0
    out = np.full(len(k), np.nan)
    for i in range(len(k)):
        if plateau[i] <= 0.2 * gmax:
            continue
        thr = frac * plateau[i]
        j = int(np.argmax(k[i] >= thr))
        if j == 0:
            continue  # already above threshold in the first frame: no arrival seen
        a, b = k[i, j - 1], k[i, j]
        out[i] = t[j - 1] + (thr - a) * (t[j] - t[j - 1]) / (b - a) if b > a else t[j]
    return out


def subtract_baseline(kymo, n_pre):
    """Remove each point's pre-contrast level (median of the first n_pre frames).

    Ref: OURS (no DSA mask frame in CADICA)."""
    base = np.median(kymo[:, :max(1, n_pre)], axis=1, keepdims=True)
    return np.clip(kymo - base, 0, None)


def pre_contrast_frames(kymo, frac=0.2):
    """Number of frames before contrast enters the traced vessel.

    First frame where the mean over all points (3-frame median filtered)
    exceeds `frac` of its rise above the first frame. The whole path is
    used, not only the ostium, because the first pixels often lie on the
    contrast-filled catheter tip. Ref: OURS."""
    from scipy.ndimage import median_filter

    c = median_filter(np.asarray(kymo, float).mean(axis=0), size=3, mode="nearest")
    c = c - c[0]
    if c.max() <= 0:
        return 1
    return max(1, int(np.argmax(c >= frac * c.max())))


def plug_velocity_px(s_px, t_arr, trim_px=END_TRIM_PX):
    """Plug-flow velocity (px/s) from arrival times, robust (Theil-Sen).

    Fit t = t0 + s / u on the trimmed vessel. Returns (u, u_low, u_high,
    n_used) with the 95 % interval of the slope.
    Ref: FlowSplat transport model (plan: tau = int A / Q ds) with constant
    area, i.e. PUNCH Eq 2 in the advection limit; Theil-Sen: OURS (robust to
    arrival outliers at crossings)."""
    s = np.asarray(s_px, float)
    ta = np.asarray(t_arr, float)
    m = np.isfinite(ta) & (s >= s[0] + trim_px) & (s <= s[-1] - trim_px)
    if m.sum() < 10:
        return float("nan"), float("nan"), float("nan"), int(m.sum())
    slope, _, lo, hi = theilslopes(ta[m], s[m])
    if slope <= 0:
        return float("nan"), float("nan"), float("nan"), int(m.sum())
    u_lo = 1.0 / hi if hi > 0 else float("nan")
    u_hi = 1.0 / lo if lo > 0 else float("inf")
    return float(1.0 / slope), float(u_lo), float(u_hi), int(m.sum())


def timi_frame_count(s_px, t_arr, end_frac=END_FRAC):
    """TIMI frame count from the arrival times at the two ends of the path.

    Frames at 30 fps between contrast arrival at the proximal end (median
    arrival over the first `end_frac` of the traced length) and at the
    distal end (last `end_frac`); corrected LAD count = count / 1.7.
    Ref: Gibson et al., Circulation 1996 (30 fps convention, LAD correction
    1.7). Measured from the arrival map instead of visually, and the distal
    landmark is the end of the traced LAD, not the standard distal
    "mustache" branch: OURS."""
    s = np.asarray(s_px, float)
    ta = np.asarray(t_arr, float)
    L = s[-1] - s[0]
    head = np.isfinite(ta) & (s <= s[0] + end_frac * L)
    tail = np.isfinite(ta) & (s >= s[-1] - end_frac * L)
    if head.sum() < 3 or tail.sum() < 3:
        return float("nan"), float("nan"), float("nan")
    a = np.median(ta[head])
    b = np.median(ta[tail])
    tfc = (b - a) * TFC_FPS
    return float(tfc), float(tfc / TFC_LAD_CORRECTION), float(b - a)


def analyse_video(video_dir, seeds, ref_frame, mm_per_px_range=MM_PER_PX_RANGE):
    """Full Step 6.1 pipeline for one video. Returns a dict of results and
    the arrays needed for the figure. seeds: list of (row, col), ostium
    first. Ref: see the module docstring."""
    frames, t = load_video(video_dir)
    con = vessel_contrast(frames)
    path, s_px = centerline_2d(con[ref_frame], seeds)
    raw = kymograph(con, path)
    n_pre = pre_contrast_frames(raw)
    ky = subtract_baseline(raw, n_pre)
    t_arr = arrival_times(ky, t)
    u_px, u_lo, u_hi, n_used = plug_velocity_px(s_px, t_arr)
    tfc, ctfc, transit_s = timi_frame_count(s_px, t_arr)
    lo, hi = mm_per_px_range
    res = {
        "n_frames": int(len(frames)),
        "ref_frame": int(ref_frame),
        "n_pre_contrast_frames": int(n_pre),
        "path_length_px": float(s_px[-1]),
        "path_length_mm_range": [float(s_px[-1] * lo), float(s_px[-1] * hi)],
        "arrival_points_used": int(n_used),
        "u_px_s": u_px,
        "u_px_s_95ci": [u_lo, u_hi],
        "ci_ratio": float(u_hi / u_lo) if np.isfinite(u_lo) and u_lo > 0 else float("inf"),
        "u_cm_s_range": [u_px * lo / 10.0, u_px * hi / 10.0],
        "tfc_frames_30fps": tfc,
        "ctfc_lad": ctfc,
        "transit_s": transit_s,
    }
    arrays = {"t": t, "s_px": s_px, "path": path, "kymo": ky, "t_arr": t_arr, "ref": frames[ref_frame]}
    return res, arrays
