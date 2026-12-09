# FlowSplat

Physics-based recovery of coronary blood flow and FFR from dynamic X-ray
angiography with transport-constrained 3D Gaussian splatting.

Somayeh Bahrami, Georgia Institute of Technology. Advisor: Dr. Bo Zhu.

**Status:** research code, synthetic evaluation complete. Evaluation on real
angiograms is in progress: a first 2D pilot on public monoplane angiograms
(CADICA) is in `reports/step6.1.md`. The manuscript is in progress.

## Problem

Fractional flow reserve (FFR) decides whether a coronary stenosis is treated,
but measuring it needs a pressure wire. Image-based estimates from routine
angiography either work in 2D, where an out-of-plane vessel looks shorter and
its velocity is underestimated, or reconstruct the vessel in 3D without a
physical model of how contrast moves, so blood flow cannot be read from them.

FlowSplat asks: from a sparse sequence of X-ray projections taken while
contrast fills a vessel, can we recover the 3D lumen, the volumetric blood
flow Q, and FFR?

## Method

FlowSplat works in two stages.

1. **Geometry.** The vessel is reconstructed from the dynamic projections
   with 4DRGS (official code, 10k iterations). From its time-averaged volume
   we extract the centerline and a half-maximum radius profile, scaled by a
   factor k = 1.086 calibrated on training cases only. The lumen is then
   represented by tube-aligned 3D Gaussians whose width gives the local area,
   A = 2 pi sigma^2.
2. **Flow.** With the geometry fixed, the contrast in every Gaussian follows
   plug-flow transport,

   c_i(t) = C_in(t - tau_i),   tau_i = integral from 0 to s_i of A(s) / Q ds,

   so each point sees the inlet curve C_in delayed by the upstream volume
   divided by Q. Projections are rendered with the R2-Gaussian X-ray
   rasterizer, and only Q (one per branch) and the gamma-variate inlet C_in
   are fitted to the observed images. Plug flow is justified by the high
   Peclet number of coronary flow (PUNCH).

FFR follows from the recovered area and flow through the Young-Tsai pressure
drop. At a bifurcation the fit enforces continuity, Q_parent = Q_1 + Q_2.

A fully joint variant (geometry and flow optimized together) was also tested
and missed the target on flow error (10.5 % vs 8.3 % for the fixed-geometry
fit on the same 20 validation cases, `reports/step2.2.md`); the two-stage
method is the one reported everywhere below.

## Data

Synthetic benchmark with ground truth, built on real coronary anatomy:

- 200 LAD cases from 40 ImageCAS patients (5 per vessel), each with an
  inserted stenosis, a flow rate in the PUNCH rest range, and ground-truth
  FFR (`src/flowsplat/data_gen.py`).
- Contrast bolus from a 1D advection-dispersion simulator that is richer
  than the fitted plug-flow model (area term, dispersion, noisy inlet), to
  avoid an inverse crime (`src/flowsplat/bolus_sim.py`).
- Cone-beam X-ray sequences rendered with TIGRE, 4DRGS protocol (133 frames
  over 198 deg, 60 views used by default), with Poisson and Gaussian noise
  (`src/flowsplat/render_tigre.py`).
- Patient-level splits: 140 train / 30 validation / 30 test cases
  (`results/splits_v1.json`). The test split was used once, for the main
  table.
- 40 Y-bifurcations (LAD + diagonal) for the bifurcation experiment
  (16 development, 24 test, `src/flowsplat/tree.py`).

![One synthetic benchmark case](results/synthetic_case_121_0.png)

*Validation case 121_0. Top: LAD geometry from ImageCAS with the inserted
stenosis, its radius profile and ground truth, and the simulated contrast
moving down the vessel. Bottom: rendered X-ray frames, the input to
FlowSplat, as the contrast fills the vessel during the gantry rotation.
Figure: `python -m flowsplat.fig_synthetic --case 121_0`.*

## Results

All numbers are synthetic. Sources are the reports in `reports/` and the
JSON files in `results/`.

**Validation (20 cases, 60 views):** flow error 5.3 % (median 4.3 %, 19 of 20
below 10 %), stenosis diameter error 0.104 mm, FFR MAE 0.030
(`reports/step2.2.md`, `reports/step3.1.md`).

**Main table, held-out test split (30 cases, 60 views)**
(`reports/step4.1.md`, `results/step4.1_test_table.json`):

| Method | Flow error mean (median) | Diameter error | FFR MAE | FFR accuracy at 0.80 |
|---|---|---|---|---|
| **FlowSplat** | **5.5 % (5.5 %)** | 0.091 mm | **0.031** | **96.7 %** |
| B1: 4DRGS + time-density-curve velocity | 6.4 % (6.7 %) | 0.091 mm (same geometry) | 0.033 | 96.7 % |
| B2: PUNCH-style 1D fit on a 2D kymograph | 24.3 % (23.2 %) | 0.091 mm (same geometry) | 0.039 | 90.0 % |
| B3: static R2-Gaussian + fixed 0.35 m/s | 43.1 % (45.9 %), hyperemic | 0.519 mm | 0.591 (clipped) | 26.7 % |
| B4: oracle geometry and flow | 0 | 0 | 0 | 100 % |

B1 and B2 use FlowSplat's geometry, so they differ from it only in how flow
is estimated. Against B1 the margin is small and not significant at 60 views
(17 of 30 cases better, Wilcoxon p = 0.52).

**Hard regimes vs B1 (30 test cases each, `docs/process/gate2.md`):**

| Regime | FlowSplat | B1 | Wilcoxon p |
|---|---|---|---|
| Fast flow (0.40 m/s) | **7.0 %** | 10.7 % | 0.023 (0.07 after Bonferroni) |
| 30 views | 9.0 % | 8.3 % | 0.23 |
| High noise | 14.1 % | 13.4 % | 0.69 |

**Bifurcations (test, `reports/step5.1.md`).** Flow-split error 3.8 %
(median 2.1 %) with the continuity constraint, on the 20 of 24 test
Y-bifurcations where the vessel tree was extracted; the other 4 (all with a
short parent segment) failed extraction. The pre-registered primary variant,
continuity plus a soft Murray-law prior, gave 6.3 %; continuity alone was
chosen afterwards (Gate 2, `docs/process/gate2.md`), and all four variants are
reported:

| Variant | Split error mean (median) |
|---|---|
| independent flows | 17.2 % (12.8 %) |
| Murray prior only | 18.2 % (13.7 %) |
| **continuity** | **3.8 % (2.1 %)** |
| continuity + Murray (pre-registered) | 6.3 % (4.6 %) |

**Robustness (validation, `reports/step3.1.md`):** flow error stays between
1.7 and 7.8 % across view count (30 to 133), dispersion, flow speed up to
0.40 m/s, out-of-plane angle, and repeated 4DRGS runs.

![Radius profile of validation case 121_0](results/step2.2_val20_4drgs_cal_k15_figs/step2.2_121_0_v60_4drgs_cal.png)

*Radius along the vessel for validation case 121_0: ground truth (line) and
the calibrated 4DRGS geometry (dots); grey band: stenosis. Flow error 3.0 %
for this case.*

**Real angiograms (pilot, `reports/step6.1.md`).** On public monoplane
clinical angiograms (CADICA, 10 frames/s), the transport model runs in 2D
along the traced LAD: contrast arrival time against position gives a
plug-flow velocity. 4 of 7 videos give a clean arrival front; 3 of them
overlap the rest range of 10 to 20 cm/s, and 2 have a corrected TIMI frame
count near the normal value of about 21. Uncalibrated (assumed 0.25 to
0.40 mm per pixel) and 2D only, so these are plausibility checks, not
validation.

![Plug-flow fit on four CADICA angiograms](results/step6.1_cadica.png)

*Each row is one patient. Left: frame with the traced LAD (red). Middle:
contrast along the vessel over time (kymograph) with the detected arrival
(cyan). Right: arrival time against position and the plug-flow fit (red);
the slope gives the velocity.*

## Limitations

- All quantitative results are on synthetic data. Real-angiogram evaluation
  is in progress: the pilot on CADICA is 2D only (monoplane, no 3D
  reconstruction), uncalibrated, and gives a clean arrival front on 4 of 7
  left coronary videos, 3 of them overlapping the rest range of 10 to 20 cm/s
  (`reports/step6.1.md`).
- The radius calibration factor k is learned per protocol and does not
  transfer to high noise, where flow error rises to 14 to 21 %.
- The advantage over B1 is significant only at fast flow.
- Static geometry and steady flow: cardiac and respiratory motion and
  pulsatile flow are out of scope.
- The ground-truth-free lesion finder misplaces some mild lesions (6 of 30
  test cases), and tree extraction fails for short parent segments.

## Repository

| Path | Contents | Runs on |
|---|---|---|
| `src/flowsplat/` | data generation, bolus simulation, rendering, model, transport fit, FFR, bifurcation, metrics | CPU (M4) and GPU |
| `src/flowsplat/baselines/` | B1 to B4 | CPU and GPU |
| `src/flowsplat/real/` | real-angiogram pilot (CADICA): 2D plug-flow transport fit, TIMI frame count | CPU (M4) |
| `notebooks/` | marimo notebooks for the GPU runs, one per step | GPU (molab, RTX PRO 6000 Blackwell) |
| `tests/` | pytest suite, CPU only | CPU |
| `reports/` | per-step reports with protocols, numbers and decisions | |
| `results/` | result JSON files and figures | |
| `paper/references.bib` | citations for the codes and papers used (the manuscript itself is in preparation and not public) | |
| `REFERENCES.md` | source of every equation and design choice | |
| `NEGATIVE_RESULTS.md` | what did not work | |
| `docs/process/` | gate decisions, progress notes, out-of-scope ideas, and how the work was run | |

Setup and run instructions: `SETUP.md`. Quick check on a CPU:

```bash
pip install numpy scipy torch nibabel scikit-image pillow matplotlib pytest
pytest -q
```

## Built on

[R2-Gaussian](https://github.com/Ruyi-Zha/r2_gaussian) (X-ray rasterizer),
[4DRGS](https://github.com/ShanghaiTech-IMPACT/4DRGS) (dynamic
reconstruction), [TIGRE](https://github.com/CERN/TIGRE) (projection),
PUNCH (transport model and flow ranges), and the
[ImageCAS](https://github.com/XiaoweiXu/ImageCAS-A-Large-Scale-Dataset-and-Benchmark-for-Coronary-Artery-Segmentation-based-on-CT)
dataset. Full citations: `paper/references.bib`.

## License

MIT (code). External repositories and datasets keep their own licenses.
