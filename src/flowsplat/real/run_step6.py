"""Step 6.1 runner: all selected CADICA videos, JSON record and figure.

Runs on: M4 (CPU), about 1 min.

Usage (CADICA extracted to data/cadica, see SETUP.md / reports/step6.1.md):
  python -m flowsplat.real.run_step6 --cadica data/cadica/CADICA \
      --out results/step6.1_cadica.json --fig results/step6.1_cadica.png

Acceptance rule (OURS, fixed after the first runs, see reports/step6.1.md):
a video is accepted when the 95 % interval of the plug-flow velocity is
narrower than a factor 1.5 (CI_RATIO_MAX) and at least 70 % of the traced
points have an arrival time (MIN_ARRIVAL_FRAC).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from flowsplat.real import cadica as rc

CI_RATIO_MAX = 1.5  # OURS
MIN_ARRIVAL_FRAC = 0.7  # OURS
SEEDS = Path(__file__).with_name("seeds_v1.json")


def accepted(res):
    """Acceptance rule of Step 6.1. Ref: OURS (see module docstring)."""
    frac = res["arrival_points_used"] / max(res["path_length_px"], 1.0)
    return bool(np.isfinite(res["u_px_s"]) and res["ci_ratio"] <= CI_RATIO_MAX and frac >= MIN_ARRIVAL_FRAC)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cadica", default="data/cadica/CADICA")
    ap.add_argument("--seeds", default=str(SEEDS))
    ap.add_argument("--out", default="results/step6.1_cadica.json")
    ap.add_argument("--fig", default="results/step6.1_cadica.png")
    a = ap.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds = {k: v for k, v in json.load(open(a.seeds)).items() if not k.startswith("_")}
    out = {"fps": rc.FPS, "mm_per_px_range": list(rc.MM_PER_PX_RANGE), "ci_ratio_max": CI_RATIO_MAX,
           "min_arrival_frac": MIN_ARRIVAL_FRAC, "videos": {}}
    arrays = {}
    for k, v in seeds.items():
        p, vid = k.split("_")
        res, arr = rc.analyse_video(os.path.join(a.cadica, "selectedVideos", p, vid), v["seeds"], v["ref_frame"])
        res["accepted"] = accepted(res)
        out["videos"][k] = res
        arrays[k] = arr
        print(k, "accepted" if res["accepted"] else "rejected",
              f"u {res['u_px_s']:.0f} px/s, CI ratio {res['ci_ratio']:.2f}, cTFC {res['ctfc_lad']:.1f}")
    acc = [k for k, r in out["videos"].items() if r["accepted"]]
    out["accepted"] = acc
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, default=float))

    fig, ax = plt.subplots(len(acc), 3, figsize=(13, 3.6 * len(acc)), squeeze=False)
    for i, k in enumerate(acc):
        r, d = out["videos"][k], arrays[k]
        ax[i, 0].imshow(d["ref"], cmap="gray")
        ax[i, 0].plot(d["path"][:, 1], d["path"][:, 0], "r-", lw=1)
        ax[i, 0].set_title(f"{k}: traced LAD (frame {r['ref_frame']})", fontsize=9)
        ax[i, 0].axis("off")
        ax[i, 1].imshow(d["kymo"], aspect="auto", cmap="magma",
                        extent=[d["t"][0], d["t"][-1], d["s_px"][-1], 0])
        ax[i, 1].plot(d["t_arr"], d["s_px"], "c.", ms=1.5)
        ax[i, 1].set_xlabel("time (s)")
        ax[i, 1].set_ylabel("arc length (px)")
        ax[i, 1].set_title("contrast along the vessel (kymograph) and arrival", fontsize=9)
        s, ta, u = d["s_px"], d["t_arr"], r["u_px_s"]
        m = np.isfinite(ta)
        t0 = np.median(ta[m] - s[m] / u)
        ax[i, 2].plot(s, ta, ".", ms=1.5, color="0.4")
        ax[i, 2].plot(s, t0 + s / u, "r-")
        lo, hi = r["u_cm_s_range"]
        ax[i, 2].set_title(f"plug flow: {u:.0f} px/s ({lo:.0f} to {hi:.0f} cm/s), cTFC {r['ctfc_lad']:.0f}",
                           fontsize=9)
        ax[i, 2].set_xlabel("arc length (px)")
        ax[i, 2].set_ylabel("arrival time (s)")
    fig.tight_layout()
    fig.savefig(a.fig, dpi=90)
    print("accepted:", acc)


if __name__ == "__main__":
    main()
