# Monocular Visual Odometry

Track where a single camera went, from nothing but the pictures it took.

```
frame -> ORB features -> match to previous -> essential matrix (RANSAC)
      -> cheirality check -> R, unit t -> triangulate -> trajectory + sparse map
```

OpenCV and NumPy only. The scenes are rendered by the project through a real
pinhole camera along a **known** path, so every claim below is an error measured
against ground truth rather than a trajectory that looks about right.

On the default curved path, 60 frames through a corridor: **ATE 0.030 m over
7.56 m travelled — 0.39% drift**, with 0.071° of rotation error per frame.

## Features

- Webcam, video file, image directory, or a rendered sequence with ground truth
- ORB, SIFT, AKAZE or BRISK features, ratio test and cross-check
- Essential matrix via the five-point solver inside MAGSAC, then cheirality
- **Both monocular degeneracies detected rather than suffered**: pure rotation
  and planar scenes
- Triangulation into a sparse map, bird's-eye live plot beside the video
- Optional relative-scale recovery from three-frame feature tracks
- Sim(3)-aligned ATE and RPE against ground truth, TUM-format trajectory export
- A synthetic corridor renderer with five camera paths, including two degenerate
  ones built specifically to break the pipeline
- A benchmark producing every number in this README

## Requirements and setup

- Python 3.10 or newer (verified with Python 3.12)
- A webcam for live use
- No GPU required

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r python/requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate`.

## Run

The quickest useful thing — a rendered sequence, scored against truth:

```powershell
python python/odometry.py --synthetic curved --frames 60
```

```text
--- odometry ---
frames 60, tracked 60, lost 0
median matches 492, median inliers 238
map points 14717, path length 59.00

--- accuracy against ground truth ---
ATE rmse 0.0296 m  (mean 0.0275, max 0.0520)
RPE 0.0088 m/frame, 0.071 deg/frame
Alignment scale 0.1286; path 7.58 estimated vs 7.56 true
Drift 0.39% of distance travelled over 60 frames
```

Live from a webcam:

```powershell
python python/odometry.py --camera 0 --fov 60
```

While the window is open: **SPACE** pauses, **S** saves the view, **Q** quits.

Render a sequence to disk and replay it:

```powershell
python scripts/make_sequence.py --path curved --frames 60 --out assets/input/curved
python python/odometry.py --images assets/input/curved
```

Break it on purpose:

```powershell
python python/odometry.py --synthetic rotation          # no baseline at all
python python/odometry.py --synthetic curved --planar   # one flat wall
```

Reproduce every measurement:

```powershell
python scripts/benchmark.py --out results
```

`--help` lists every option.

## How it works

### The essential matrix, and the one thing it cannot tell you

For a calibrated camera, rays `x` and `x'` to the same world point from two
views satisfy

```
x' E x = 0
```

That is one linear equation per match. It constrains **E** to five degrees of
freedom — three for rotation, two for the *direction* of translation — so five
matches determine it, and OpenCV's `findEssentialMat` runs that five-point
solver inside RANSAC.

Five, not six. **The length of the translation is not in there.** The same
images come from a small camera motion in a small room and a large motion in a
large room; nothing in the pixels distinguishes them. This is not a gap in the
implementation, it is the shape of the problem, and it is why the output is a
path whose scale is unknown.

Decomposing E gives four candidate (R, t) pairs. Three of them place
triangulated points behind one camera or the other, which no real observation
can do; `recoverPose` applies that **cheirality check** and keeps the one
solution where points sit in front of both. The check also happens to be an
excellent degeneracy alarm, as the rotation experiment below shows.

### Why calibration is not optional

The *fundamental* matrix needs no calibration but only maps points to epipolar
lines; you cannot get a rotation out of it. The *essential* matrix can give you
one, and the price is that it works in calibrated coordinates. So the focal
length and principal point have to come from somewhere.

For a webcam they come from a guess at the field of view. That guess costs
something, and the cost is mostly in rotation rather than in position:

| Assumed FOV | fx error | Drift | Rotation error/frame |
|---|---:|---:|---:|
| 40° | +59% | 1.79% | 0.436° |
| 50° | +24% | 1.13% | 0.256° |
| 55° | +11% | 0.92% | 0.122° |
| **60° (correct)** | 0% | **0.60%** | **0.063°** |
| 65° | −9% | 0.52% | 0.120° |
| 75° | −25% | 1.20% | 0.297° |
| 90° | −42% | 1.56% | 0.517° |

Rotation error rises cleanly and symmetrically with the calibration error — a
factor of eight across the range — while position drift stays within a couple of
percent, because the Sim(3) alignment used for ATE absorbs a good deal of what a
wrong focal length does. The practical reading: a rough field-of-view guess gets
you a usable trajectory, and if you care about the rotations, calibrate properly.

### How far the camera should move between frames

Both ends of this hurt, for opposite reasons, and the middle is wide:

| Baseline | Drift | Tracked | Median matches |
|---|---:|---:|---:|
| 0.03 m/frame | 20.33% | **4/50** | 745 |
| 0.06 m/frame | 3.17% | **23/50** | 612 |
| 0.12 m/frame | 0.36% | 50/50 | 507 |
| 0.25 m/frame | **0.02%** | 50/50 | 355 |
| 0.50 m/frame | **0.03%** | 50/50 | 381 |
| 1.00 m/frame | 11.61% | **28/50** | 147 |

Move too little and there is plenty of matching but no **parallax**: the rays to
a point are nearly identical from both views, triangulation is numerically
hopeless, and the cheirality check throws nearly everything out — 4 frames in 50
survive. Move too much and the parallax is excellent but the *appearance*
changes too fast to match: 147 matches, and tracking fails for a different
reason.

Between those, accuracy is flat and very good. A pipeline that drops frames when
the camera is slow and keeps them when it is fast — keyframing — is the standard
answer, and this project does not implement it.

### Degeneracy 1: spinning on the spot

Turn the camera without moving it and there is no baseline, no parallax, and no
direction of travel to find. The solver will still return something.

What happens here instead: the cheirality check keeps between 0 and 19 points
out of 600–900 matches, so 43 of the 49 pairs are refused and the pose is held.
Median residual parallax is reported as **0.00 px**, but only because those 43
refusals never reach the parallax measurement. Across a 50-frame spin, 7 frames
are "tracked" and 6 of them do report motion: the pairs that survive cheirality
carry 1.1–1.9 px of residual, above the 0.5 px gate, so the chain picks up six
spurious unit steps on a camera that never left the origin.

That is mostly the right behaviour, and the part that works falls out of the
geometry rather than needing a special case: when there is no translation,
triangulated points go to infinity or behind the camera, and cheirality notices.
Six times in 49 it does not, and the parallax gate does not catch those either.

The parallax test matters because **raw optical flow is the wrong signal**. A
camera spinning in place moves every pixel a long way. Only after undoing the
rotation does the useful question — did the camera actually translate? — have an
answer, which is what `median_parallax` computes.

### Degeneracy 2: a flat wall

If every point lies on one plane, the correspondences are explained exactly by a
homography, **E is no longer determined by the data**, and the five-point solver
returns confident nonsense. Pointing a monocular system at a blank wall is one
of the standard ways to break it.

Same camera path, same code, only the scene changes:

| Scene | Drift | Rotation error/frame | Tracked |
|---|---:|---:|---:|
| corridor (five planes) | **1.31%** | **0.090°** | 30/30 |
| one flat wall | **16.60%** | **1.864°** | 8/30 |

Thirteen times the drift, twenty times the rotation error, and two thirds of the
frames lost. This is why the test scene is a corridor and not a wall.

**Detecting it is harder than it looks.** The obvious test is to fit a
homography as well and see how much of the data it explains. Measured:

| Scene and path | Homography support |
|---|---|
| corridor, curved path | median 0.80, range 0.57–0.95 |
| corridor, **straight** path | median 0.98, range 0.94–0.99 |
| one flat wall | median 1.00, range 0.99–1.00 |

The ranges **overlap**. Driving straight down a well-separated corridor looks
nearly as planar to this test as an actual plane does, because a dominant
distant surface plus a short baseline is fitted well by one homography. So the
value is reported as a warning at 0.98 and is deliberately not used to refuse a
step — treating it as a classifier would mean refusing to track a perfectly good
corridor. Doing this properly means comparing symmetric transfer *error scores*
for H and F, the way ORB-SLAM selects between the two models, rather than
counting inliers at one threshold.

### Scale drift, and why relative-scale recovery is off by default

Each pair of frames gives a unit-length translation, so a path built by chaining
them is only the right shape where the camera moved at constant speed. Features
seen in three consecutive frames can fix the ratio between consecutive step
lengths: triangulate them from the first pair and from the second, and the two
clouds describe the same piece of world at two different scales.

It is implemented, it works in the sense that it tracks the truth, and it is
**off by default** because measuring it says it does more harm than good:

| Path | Scale recovery | Drift |
|---|---|---:|
| constant speed (straight) | on | 5.11% |
| constant speed (straight) | **off** | **0.36%** |
| speed ×10 (accelerating) | on | **4.81%** |
| speed ×10 (accelerating) | off | 5.61% |

Over a 20-frame run on a path that accelerates tenfold, the per-step estimates
correlate with the truth at **0.96** — the trend is clearly there. But the
estimates are combined by *multiplying*, so every error is permanent and they
compound: even on that short run the recovered speed-up was only about **2.4×
against a true 9.5×**, and most of the loss happens in the first few steps,
where the camera is slowest and the parallax weakest. Stretch the same path over
the 50 frames the table above measures and both numbers go with it: correlation
0.63 (0.80 by rank), recovered speed-up 1.3×. On a constant-speed path the true
ratio is exactly 1.0 every time, so the noise is all there is, and it turns
0.36% drift into 5.11%.

That is scale drift. It is the defining weakness of monocular odometry, not a
bug to be tidied away, and fixing it properly needs an absolute reference — a
second camera, an IMU, a known object size — or bundle adjustment over a window
of frames instead of a running product of independent estimates.

### Does error grow with distance?

Holding the path's spatial wavelength constant so that more frames means a
genuinely longer journey:

| Frames | Distance | ATE | Drift |
|---|---:|---:|---:|
| 10 | 1.3 m | 0.024 m | 1.91% |
| 20 | 2.6 m | 0.040 m | 1.51% |
| 40 | 5.4 m | 0.042 m | 0.78% |
| 80 | 10.8 m | 0.062 m | 0.57% |
| 160 | 21.8 m | 0.070 m | 0.32% |

Absolute error does grow monotonically, and nothing ever corrects it — that is
what makes this odometry rather than SLAM. But it grows **sub-linearly** here, so
error as a percentage of distance *falls*: a largely fixed startup error is being
amortised over a longer path. The textbook statement that odometry error grows
without bound is about the absolute column, not the percentage one, and over
20 m on a clean synthetic sequence the growth is gentle.

### Which features

| Detector | Drift | Rotation error/frame | Cost vs ORB | Median matches |
|---|---:|---:|---:|---:|
| ORB | 0.60% | 0.063° | 1.00× | 497 |
| SIFT | 0.47% | **0.004°** | 1.9× | 949 |
| AKAZE | 0.46% | 0.015° | 0.86× | 136 |
| BRISK | 0.55% | 0.044° | **0.72×** | 206 |

Position drift barely separates them. **Rotation accuracy separates them by a
factor of fifteen**: SIFT's sub-pixel keypoint refinement shows up directly as
cleaner rotations, which is exactly what you would expect and exactly where it
matters for a long trajectory. AKAZE gets close at roughly 85% of ORB's cost on
a third as many matches.

ORB remains the default because it is fast, unencumbered, and in the main OpenCV
module, and because on this scene the difference in *position* is small. If you
are integrating over hundreds of frames, the rotation column is the one to read.

Absolute timings vary by roughly two-fold between runs on a loaded laptop, which
is why the cost column is a ratio: medians of eight interleaved runs with scene
rendering excluded. Only SIFT's roughly twofold penalty held across all of them.
Among ORB, AKAZE and BRISK the cheapest changed from run to run, so read those
three as one cost band; the accuracy columns reproduced to the digit every time.

### What the ratio test is actually worth here

| Ratio | Drift | Rotation error/frame | Median matches |
|---|---:|---:|---:|
| 0.6 | 0.55% | 0.076° | 355 |
| 0.7 | 0.57% | 0.062° | 441 |
| 0.75 | 0.60% | 0.063° | 497 |
| 0.8 | 1.13% | 0.086° | 538 |
| 0.9 | 0.65% | 0.077° | 650 |
| **1.0 (disabled)** | 0.70% | 0.117° | 883 |

Barely anything, on this scene — turning the ratio test off entirely costs
0.1 percentage points of drift. That is worth saying plainly, because the ratio
test is usually presented as essential. It is essential when nothing downstream
checks the matches; here **RANSAC on the essential matrix is doing the outlier
rejection**, and doing it with a geometric model rather than a descriptor
heuristic. The one column that does move is rotation error, which nearly doubles
without it. The sweep is not monotone either: 0.8 is the worst threshold
measured, at 1.13% drift, so 0.75 is a measured choice rather than a point on a
smooth curve.

Cross-checking is similarly marginal (0.60% against 0.67%) and is kept on
because it is cheap. Both would matter much more on real imagery with repetitive
texture, where the descriptor ambiguity the ratio test measures is real rather
than synthetic.

### Making a scene worth testing on

Two things about the renderer took measurement to get right, and both were
silent failures rather than crashes.

**The corridor walls run past the camera.** Projecting a point behind the lens
divides by a negative depth and lands it, mirrored, in front — painting the wall
across the frame as a smear of texture that ORB finds hundreds of features in.
Skipping any plane with a corner behind the camera is no better: the side walls
vanish and the scene becomes the single distant wall that the corridor exists to
avoid. The fix is to clip each polygon against the near plane first, which is
one Sutherland–Hodgman pass, and to derive the texture-to-image homography from
the plane's own parametrisation so it stays valid where corners cannot be
projected at all.

**Band-pass noise is the wrong texture.** It is corner-rich — ORB happily
returns its full budget — but the corners are not *distinctive*. Every patch of
filtered noise resembles every other, so each descriptor's best match is barely
closer than its second best and the ratio test, doing precisely its job, discards
nearly all of them. Measured on frames 0.3 m apart: median best-match distance
70 bits of 256, median ratio 0.93, and **2 surviving matches out of 2000
keypoints**. Replacing the noise with scattered blobs and bars at a range of
sizes — landmarks rather than grain — took that to 269 matches and 225 inliers on
the same pair. Textures are also sized from each plane's real dimensions so
texel density is uniform; a square texture on a 32 m wall stretches tenfold and
produces smeared corners that slide between frames.

## Test

From `python/`:

```powershell
python -m unittest discover -s tests -v
```

120 tests, no fixture files — every frame is rendered by the project.

Covered: intrinsics, field-of-view round trips, and rescaling that moves the
principal point; pose inversion by transpose, orthonormalisation repairing drift
and rejecting reflections, quaternion conversion including the half-turn branch;
near-plane clipping, and that the side walls survive running past the camera;
every camera path, including that the rotation path does not move and the
accelerating one speeds up; feature detection, matching, and that **cross-check
keeps most matches rather than collapsing them**; rotation recovered to under
0.5° and translation direction to a dot product above 0.99 against ground truth;
unit-length translation; **pure rotation refused rather than guessed**; a flat
wall scoring as planar and a corridor scoring lower; parallax near zero for
rotation and substantial for translation, both measured against the *true*
rotation; triangulated points in front of both cameras, depth limits, relative
scale recovering a known factor and refusing an implausible one; trajectory
composition in the right direction, rotations staying orthonormal over 400 steps,
holding a pose rather than dropping a frame; Umeyama alignment recovering a known
rotation, scale and offset, never mirroring, forgiving scale but not shape; the
pipeline tracking every frame on clean paths, degrading measurably on a planar
one, and surviving blank frames; plot geometry and outlier trimming; CLI
validation; and end-to-end runs that write and re-read results.

## Project layout

```text
11-visual-odometry/
├── README.md
├── assets/input/                # rendered sequences
├── results/                     # trajectory, map, benchmark, figures
├── scripts/
│   ├── make_sequence.py         # render frames + ground-truth poses
│   └── benchmark.py             # every number in this README
└── python/
    ├── odometry.py              # entry point
    ├── requirements.txt
    ├── src/
    │   ├── app.py               # CLI, frame loops, live view
    │   ├── camera.py            # intrinsics, rigid transforms, look-at
    │   ├── features.py          # ORB/SIFT/AKAZE, ratio test, cross-check
    │   ├── pose.py              # essential matrix, cheirality, parallax, scale
    │   ├── odometry.py          # the per-frame loop, sparse map
    │   ├── trajectory.py        # pose chaining, Umeyama, ATE and RPE
    │   ├── render.py            # bird's-eye plot and frame overlay
    │   ├── synth.py             # corridor renderer and camera paths
    │   └── errors.py
    └── tests/
        └── test_odometry.py
```

## Common problems

**Tracking is lost constantly —** most often too little camera motion. Move
further between frames, or point at something with depth variation rather than a
wall.

**The trajectory is a wild scribble —** the scene is probably planar or nearly
so. Check the `H` value in the overlay; near 1.00 means a homography explains
everything and the essential matrix has nothing to work with.

**The estimated path is a different size from the truth —** that is correct and
unavoidable. Monocular odometry has no scale. The plot aligns the estimate with
a similarity transform before drawing, as the error metrics do.

**It says "rotation only" and stops moving —** the camera turned without
translating. There is genuinely no translation to recover; move sideways.

**Rotations look slightly wrong on a webcam —** the field of view is a guess.
Calibrate and pass `--calibration camera.json`, or try `--detector sift`.

**It is too slow —** lower `--features` to 1000 and the resolution to 640×480.
The feature budget table shows 1000 costs little accuracy.

## Limitations and possible improvements

- **This is odometry, not SLAM.** Nothing revisits an earlier estimate, there is
  no loop closure and no bundle adjustment, so every error is permanent. Those
  additions are what would turn this into the Stage 8 of the roadmap.
- **No keyframing.** Every consecutive pair is used, which wastes work when the
  camera is still and loses tracking when it is slow. Selecting keyframes on
  parallax is the single highest-value change available here.
- **Scale is unknown and drifts.** Measured above; the honest fix needs a sensor
  or a known reference, not better code.
- **The sparse map is write-once.** Points are triangulated from one pair and
  never refined or merged, so the same surface appears several times at slightly
  different depths. Real systems track each point across many views.
- **The planarity test is a warning, not a classifier**, with a measured overlap
  between a straight corridor and a genuine plane. Proper model selection
  between H and F would fix it.
- **Accuracy is measured on rendered scenes.** The geometry is genuine — real
  pinhole projection, real homographies, exact ground truth — but the images have
  no motion blur, no rolling shutter, no exposure changes and no moving objects,
  all of which a webcam has and all of which make matching harder.
- **No distortion model.** A wide-angle or action camera breaks the pinhole
  assumption; the frames would need undistorting first.
- **Dynamic objects are not handled.** A person walking through the frame
  contributes matches that RANSAC may or may not reject, depending on how much
  of the image they occupy.
