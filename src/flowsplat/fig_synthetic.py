"""Overview figure of one synthetic benchmark case (README).

Runs on: M4 (CPU). Reads the Step 1.1 case file, the Step 1.2 bolus file and
the Step 1.2 TIGRE render of one case (all local, gitignored data/).

Usage:
  python -m flowsplat.fig_synthetic --case 121_0 --out results/synthetic_case_121_0.png
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def make_figure(case_npz, bolus_npz, render_npz, out_png, n_frames=6):
    """Three panels (geometry, radius with stenosis, simulated contrast along
    the vessel) and a row of rendered X-ray frames at increasing time.

    Ref: OURS (figure only; data from data_gen.py, bolus_sim.py and
    render_tigre.py, whose sources are in REFERENCES.md)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = np.load(case_npz)
    b = np.load(bolus_npz)
    r = np.load(render_npz)
    p = json.loads(str(g["params"]))
    s, xyz, rr, rref = g["s"], g["xyz_mm"], g["r_mm"], g["r_ref_mm"]
    c, t = b["c"].astype(float), b["t_s"]
    proj, ang = r["proj"].astype(float), r["angles_deg"]

    fig = plt.figure(figsize=(14, 7.2))
    top, bot = fig.subfigures(2, 1, height_ratios=[1.2, 1.0])
    axs = top.subplots(1, 3, gridspec_kw={"width_ratios": [1.1, 1.0, 1.0], "wspace": 0.35})
    axs[0].remove()
    ax = top.add_subplot(1, 3, 1, projection="3d")
    lo, hi = p["stenosis_center_mm"] - p["stenosis_len_mm"] / 2, p["stenosis_center_mm"] + p["stenosis_len_mm"] / 2
    m = (s >= lo) & (s <= hi)
    sc = ax.scatter(xyz[~m, 0], xyz[~m, 1], xyz[~m, 2], c=rr[~m], cmap="viridis", s=8 + 14 * rr[~m],
                    vmin=rr.min(), vmax=rr.max())
    ax.scatter(xyz[m, 0], xyz[m, 1], xyz[m, 2], c="red", s=8 + 14 * rr[m])
    ax.set_title("LAD geometry (ImageCAS), stenosis in red", fontsize=9)
    ax.set_xticks([]), ax.set_yticks([]), ax.set_zticks([])
    top.colorbar(sc, ax=ax, shrink=0.55, pad=0.0, location="left", label="radius (mm)")

    ax = axs[1]
    ax.plot(s, rref, "k--", lw=1, label="healthy reference")
    ax.plot(s, rr, "b-", lw=1.5, label="with stenosis")
    ax.axvspan(lo, hi, color="0.85")
    ax.set_xlabel("arc length (mm)")
    ax.set_ylabel("radius (mm)")
    ax.set_title(f"{100 * p['stenosis_degree']:.0f} % stenosis (grey); ground truth\n"
                 f"Q = {p['q_rest_mls']:.2f} mL/s at rest, FFR = {p['ffr']:.2f}", fontsize=9)
    ax.legend(fontsize=8)

    ax = axs[2]
    ax.imshow(c, aspect="auto", cmap="magma", origin="upper", extent=[t[0], t[-1], s[-1], s[0]])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("arc length (mm)")
    ax.set_title("simulated contrast along the vessel\n(advection-dispersion, plug-flow front)", fontsize=9)

    filled = (c > 0.5 * c.max()).mean(axis=0)
    first = int(np.argmax(filled > 0.0)) - 6
    last = int(np.argmax(filled > 0.99)) + 30
    idx = np.linspace(max(first, 0), min(last, len(t) - 1), n_frames).astype(int)
    vmax = np.percentile(proj[idx], 99.8)
    bx = bot.subplots(1, n_frames)
    for k, j in enumerate(idx):
        ax = bx[k]
        ax.imshow(-proj[j], cmap="gray", vmin=-vmax, vmax=0)
        ax.set_title(f"t = {t[j]:.1f} s, {ang[j]:.0f} deg", fontsize=8)
        ax.axis("off")
    bot.suptitle("rendered X-ray frames: contrast fills the vessel while the gantry rotates "
                 "(TIGRE cone beam, with noise)", fontsize=10)
    fig.savefig(out_png, dpi=90, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="121_0")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = a.out or f"results/synthetic_case_{a.case}.png"
    make_figure(f"{a.data}/cases_v1/cases/{a.case}.npz", f"{a.data}/bolus_v1/bolus/{a.case}.npz",
                f"{a.data}/render_v1/{a.case}.npz", out)
    print(out)


if __name__ == "__main__":
    main()
