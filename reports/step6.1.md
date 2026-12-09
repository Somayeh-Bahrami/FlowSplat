# Step 6.1: Real angiography (CADICA, monoplane)

Dates: Nov 2 to Nov 6, 2026 (plan); run Dec 9, 2026 on the M4. Status:
**pilot done, preliminary.** The transport fit runs on real angiograms and
gives a clean arrival front on 4 of 7 videos; 3 of these 4 overlap the rest
velocity range. The traced LADs were checked by the author, who corrected 3
of the 4 paths (see "Seed check").

Plan text: "If 4DRGS or PUNCH data arrived: run the full method and report
quantitatively. Otherwise, CADICA (monoplane): select 5 to 10 LAD videos with
clear contrast, fit the transport model (bolus arrival time) on the real
vessel, compare velocity with TIMI frame count, and check the physiological
range (rest 10 to 20 cm/s)."
Plan DoD: "One real-data figure plus a short table showing the method runs
and gives plausible values on real angiography."
Plan fallback: "If it fails on real data: synthetic-only paper with an honest
limitations section; decide at Gate 3."

No 4DRGS or PUNCH data was received (the data-request emails of Step 0.1 were
skipped), so the CADICA route applies.

## What runs on real data, and what does not

CADICA has one view per video. The 3D part of FlowSplat (Gaussian geometry
from a rotational sequence) needs many views and cannot run here. What runs
is FlowSplat's transport model reduced to the projected vessel: plug flow,
arrival time t(s) = t0 + s / u along the 2D LAD centerline. The projected
length is shorter than the true length, so u is a lower bound of the true
mean velocity (foreshortening).

## Data

CADICA (Jimenez-Partinen et al., Expert Systems 2024; Mendeley p9bpx9ctcv):
42 patients, Siemens Artis zee, 512 x 512 PNG frames, 10 frames per second,
no DICOM spacing. Local archive `CADICA.zip`; the 216 selected left coronary
videos (`CADICAprojections.json`, key `videosLCA`) extracted to
`data/cadica/` (gitignored, 994 MB).

## Protocol

Where things run: everything on the M4 (`src/flowsplat/real/`, about 1 min).

1. **Filling scan (automatic).** For each left coronary video with at least
   25 frames, the 99th percentile of a top-hat vessel signal per frame;
   candidates have a clear rise (peak / start >= 1.35), at least 4 frames
   before the half rise and 15 after it: 47 of 212 videos
   (`data/cadica/filling_scan.json`).
2. **Selection (visual, one video per patient).** From the filled frame of
   the 47 candidates, videos where a long LAD is visible: 8 chosen, 1 dropped
   for low contrast (p22_v37), 7 analysed: p18_v5, p38_v7, p15_v4, p25_v12,
   p32_v6, p24_v2, p42_v1.
3. **Seeds.** Ostium, one or two waypoints and the distal LAD on the
   reference frame (half rise + 10 frames), placed by visual inspection of
   the images (`src/flowsplat/real/seeds_v1.json`), then checked by the
   author on the overlay figure (see "Seed check").
4. **Pipeline** (`src/flowsplat/real/cadica.py`): vessel contrast = local
   Gaussian background minus intensity; centerline = minimal path on a
   Frangi vesselness cost through the seeds; kymograph with a +-15 px search
   along the local normal (cardiac motion); baseline = median of the frames
   before contrast enters the vessel; arrival = first crossing of half the
   plateau (90th percentile, 3-frame median filter); plug-flow velocity =
   Theil-Sen fit of t on s (ends trimmed by 8 px), with its 95 % interval.
5. **Units.** No calibration is possible: CADICA has no pixel spacing, and
   the guiding catheter could not be identified reliably at 512 x 512.
   Velocities are given in px/s and as a range for a nominal 0.25 to
   0.40 mm per pixel at the heart (UNVERIFIED assumption, see
   `MM_PER_PX_RANGE`).
6. **TIMI frame count** (Gibson et al., Circulation 1996): arrival times at
   the first and last 10 % of the traced LAD, converted to frames at 30 fps,
   divided by 1.7 for the LAD (corrected TFC, cTFC; normal about 21 +- 3).
   It is computed from the same arrival map as the velocity, so it is a
   consistency check, not an independent measurement, and its distal
   landmark is the end of the traced LAD, not the standard distal branch.
7. **Acceptance rule (fixed after the first runs, before this table):**
   95 % interval of u narrower than a factor 1.5, and at least 70 % of the
   traced points with an arrival time (`run_step6.py`).

Development history: the first version (fixed sampling with a 4 px disk, all
videos) gave near-vertical arrival fronts set by the heart phase; the normal
search, the robust arrival rule and a pre-contrast estimate from the whole
vessel (the first pixels lie on the contrast-filled catheter) were added
after looking at those kymographs. Catheter calibration was attempted and
dropped (step 5).

## Results

`python -m flowsplat.real.run_step6` (PYTHONPATH=src); record
`results/step6.1_cadica.json`, figure `results/step6.1_cadica.png`.

| Video | Accepted | u (px/s), 95 % interval | u (cm/s), 0.25 to 0.40 mm/px | Traced length (mm) | cTFC (frames) |
|---|---|---|---|---|---|
| p18_v5 | yes | 604 (566 to 646) | 15.1 to 24.2 | 154 to 246 | 23.3 |
| p25_v12 | yes | 369 (344 to 400) | 9.2 to 14.8 | 150 to 240 | 49.8 |
| p24_v2 | yes | 401 (391 to 412) | 10.0 to 16.0 | 156 to 250 | 20.8 |
| p32_v6 | yes | 1133 (1068 to 1199) | 28.3 to 45.3 | 160 to 256 | 11.2 |
| p38_v7 | no | 6985 (4743 to 12299) | | | |
| p42_v1 | no | 2969 (1749 to n.a.) | | | |
| p15_v4 | no | no positive slope | | | |

![Step 6.1 accepted videos](../results/step6.1_cadica.png)

- **Plausibility.** 3 of the 4 accepted videos give velocities inside or
  overlapping the 10 to 20 cm/s rest range (p25_v12, p24_v2, p18_v5).
  Foreshortening would raise the true velocity. cTFC is near the normal
  21 +- 3 for p24_v2 (20.8) and p18_v5 (23.3). For p25_v12 it is 49.8: the
  extended distal end is faint and its arrival times are late and scattered
  (3.5 to 5 s, figure), and the TIMI count uses the last 10 % of the path,
  so it is driven by this tail; the velocity fit (Theil-Sen over the whole
  path) is less affected.
- **p32_v6** is fast (28 to 45 cm/s, cTFC 11.2): outside the rest range,
  also after the path correction, so a wrong vessel is unlikely. Possible
  reasons, not resolved: the injection pushed the contrast faster than the
  blood, or the vessel is hyperemic.

### Seed check (author, Dec 9)

The author marked corrections on the overlay figure of the first run:
p18_v5, the start ran up a crossing vessel instead of coming from the left
main (start moved to the left main, waypoint at row 90, col 240); p25_v12
and p32_v6, the path stopped short of the distal LAD (end extended to
row 498, col 358 and row 455, col 410); p24_v2 unchanged. The table above is
after the correction. First run, before the check:
p18_v5 10.6 to 17.0 cm/s, p25_v12 13.3 to 21.3, p32_v6 32.1 to 51.3,
p24_v2 10.0 to 16.0.
- **Rejected videos.** p38_v7: almost simultaneous arrival along the whole
  vessel; the vessels are faintly opacified before the main filling
  (residual contrast from an earlier injection). p42_v1: two groups of
  arrival times, likely overlap with other branches and motion. p15_v4:
  arrival times fall along the vessel (distal before proximal), likely a
  wrong path or overlap. Not investigated further.

## DoD

| DoD part | Result | Met |
|---|---|---|
| One real-data figure | `results/step6.1_cadica.png` (4 videos) | Yes |
| Short table | Table above | Yes |
| Method runs and gives plausible values on real angiography | Runs on 7 of 7; clean front on 4; rest-range velocity on 3, near-normal cTFC on 2 | Partly: preliminary until the open checks are done |

**DoD: partly met (pilot). Fallback: not used.** The plan fallback ("If it
fails on real data: synthetic-only paper with an honest limitations section;
decide at Gate 3") is not triggered by this result, but Gate 3 has not been
held.

## Open checks

1. Seeds checked by the author (done, Dec 9); a check by a cardiologist
   would still strengthen the LAD identification, especially p32_v6.
2. Calibration: pixel spacing from the original DICOM headers, if the
   CADICA authors can share them, or a verified catheter size.
3. A visual TIMI frame count by a human reader, for an independent check.
4. More videos with the filling phase recorded from its start.

## Limitations

- 2D only: the 3D FlowSplat reconstruction does not run on monoplane data;
  the velocity is a projected lower bound.
- No calibration: cm/s values depend on an assumed pixel size.
- 10 frames per second: a LAD transit of about 1 s spans about 10 frames.
- Seeds, the acceptance rule and the method changes listed above were set
  after looking at these videos (no held-out real set).
- Cardiac motion is handled only by a sideways search of +-15 px.
