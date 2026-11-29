# Feature Matching + Image Stitching

Turn a handful of overlapping photographs into one panorama, and measure how
accurately it was done.

```
images -> features -> matches -> ratio test -> RANSAC homography
       -> chain onto a reference -> canvas bounds -> warp
       -> gain compensation -> blend -> panorama
```

OpenCV and NumPy only — no `cv2.Stitcher`, because the point is to build the
pipeline rather than call it. The test views are rendered from a known camera,
so **the exact homography between every pair is available** and an estimate can
be scored in pixels instead of judged by eye.

On a five-view rotational sweep: **0.09 px mean corner error** against ground
truth, panorama assembled in 1.2 s.

## Features

- Pairwise matching with ORB, SIFT, AKAZE or BRISK; brute-force or FLANN search
- Lowe ratio test and cross-checking
- RANSAC, LMedS or MAGSAC++ homography fitting, with plausibility checks that
  reject reflections, collapses and absurd scale changes
- Multi-image composition onto a **middle** reference, with images that cannot
  be related dropped rather than attached at a wrong position
- Exposure compensation, and three blenders: overwrite, feather, multi-band
- Three rendered scene types, two where a homography is exactly right and one
  where it provably cannot work
- Two independent error measures — geometric and photometric — because one of
  them cannot see the failure the other one is for
- A benchmark producing every number below

## Requirements and setup

- Python 3.10 or newer (verified with Python 3.12)
- No GPU required

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r python/requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate`.

## Run

Stitch your own photographs, given in sweep order:

```powershell
python python/stitch.py left.jpg middle.jpg right.jpg --out panorama.jpg
python python/stitch.py --dir photos/ --out panorama.jpg --show
```

Or render a sweep with known geometry and stitch that, which also prints the
error against truth:

```powershell
python python/stitch.py --synthetic rotating --count 5 --out assets/output/panorama.jpg
```

```text
Stitched 5 of 5 image(s) in 1.23 s
Panorama: 1527x708 px
Median 1186 inliers per pair, residual 0.07 px
Seam strength 1.12 (1.00 is invisible)
Overlap disagreement 0.54 grey levels
Corner error against truth: 0.09 px mean, 0.10 px worst
```

See what the matcher found, and what RANSAC kept:

```powershell
python python/stitch.py --synthetic rotating --count 2 --save-matches results/matches.png
```

Watch it fail on a scene no homography can describe:

```powershell
python python/stitch.py --synthetic parallax --count 3 --out results/ghosting.jpg
```

Reproduce every measurement:

```powershell
python scripts/benchmark.py --out results
```

`--help` lists every option.

## How it works

### When a homography is the right model, and when it is not

A homography is the projective map between two views **of a plane**, or between
two views from a camera that **only rotated about its optical centre**. Eight
degrees of freedom, four point pairs to determine it.

Those two cases are not a simplification — they are the complete list. If the
camera translates while looking at objects at different depths, near things
shift more than far ones. That is **parallax**, and no single homography can
describe both depths at once.

Rendering all three situations and stitching them:

| Scene | Corner error | Overlap disagreement |
|---|---:|---:|
| camera rotating about its centre | 0.09 px | 0.39 |
| flat scene, camera moving | 0.07 px | 0.40 |
| camera moving, two depths | **0.01 px** | **9.78** |

The parallax row is the interesting one, and it is why there are two columns.
The **corner error** — how far the estimated homography differs from the true
one — is the *best of the three*. The **overlap disagreement** — how far the
warped images differ from each other where they overlap — is twenty-five times
worse.

Both numbers are correct. RANSAC found the background plane, which supplies
most of the matches, and fitted it beautifully; the foreground, at a different
depth, is simply outliers. The geometry is excellent and the picture is
doubled.

**A geometric check cannot detect parallax**, because the model fits whichever
surface won. This is the practical reason panoramas are shot by pivoting the
camera rather than stepping sideways, and why tripod panorama heads rotate
about the lens's entrance pupil rather than the camera body.

### Why RANSAC, and when it does not help

Least squares spreads the error over every correspondence, which is right when
errors are small and random, and catastrophic when some matches are simply
wrong. RANSAC takes minimal samples of four, scores each candidate by how many
matches it explains within a few pixels, and refits on the inliers alone.

With wrong matches injected deliberately:

| Wrong matches | RANSAC | Least squares |
|---|---:|---:|
| 0% | 0.91 px | **0.3 px** |
| 10% | **0.47 px** | 39.3 px |
| 20% | 0.84 px | 123.0 px |
| 40% | 0.61 px | 430.2 px |

At 10% contamination least squares is already off by 39 pixels, and at 40% by
430 — the panorama would be unrecognisable. RANSAC barely moves.

The first row is worth noticing too. With no outliers, **least squares is the
more accurate of the two**, because it uses every point while RANSAC's final
refit is restricted to the inliers its random sample happened to select. Robust
fitting is insurance, and insurance has a premium.

On rendered views, where matches are unusually clean, the choice of robust
estimator matters more than it would on photographs:

| Estimator | Corner error |
|---|---:|
| least squares | 3.18 px |
| RANSAC | 0.83 px |
| LMedS | 0.48 px |
| **MAGSAC++** | **0.32 px** |

MAGSAC++ does best because it does not need a hard inlier threshold at all; it
marginalises over the noise scale instead of asking the user to guess it.

### The inlier threshold

| Threshold | Corner error | Inliers |
|---|---:|---:|
| 0.5 px | 1.58 px | 328 |
| 1 px | 0.98 px | 772 |
| 2 px | 1.13 px | 1123 |
| 3 px | 0.83 px | 1159 |
| 5 px | 0.35 px | 1167 |
| 10 px | 0.36 px | 1168 |

Counter-intuitively, a *looser* band is more accurate here. A tight threshold
rejects correct matches whose keypoints are a pixel out, leaving a third of the
data and a fit supported by too few points; a loose one keeps everything, and
since this scene has almost no genuine outliers there is nothing bad to let in.
On real photographs with repetitive texture the trade-off runs the other way,
which is why the default is a middling 3 px rather than the 10 that wins here.

### Which features

| Detector | Corner error | Inliers | Cost |
|---|---:|---:|---:|
| ORB | 0.65 px | 1189 | 401 ms |
| **SIFT** | **0.09 px** | 963 | 248 ms |
| AKAZE | 0.13 px | 404 | 148 ms |
| BRISK | 0.19 px | 378 | **121 ms** |

SIFT is seven times more accurate than ORB and, on these images, *also faster* —
ORB is asked for 4000 features and finds them, and matching that many 256-bit
descriptors costs more than matching SIFT's smaller, better-chosen set. The
usual "ORB is the fast one" holds when the feature budgets are equal; it does
not automatically hold at the budget each one needs to do the job.

SIFT is the default here for a reason the next table makes clear:

| Angle between views | ORB | SIFT |
|---|---:|---:|
| 4° | 0.24 px | 0.03 px |
| 8° | 0.32 px | 0.07 px |
| 12° | 0.83 px | 0.11 px |
| 18° | 0.99 px | 0.15 px |
| 25° | 1.98 px | 0.25 px |
| 35° | **7.24 px** | **0.57 px** |

Both degrade as the views separate, but ORB degrades far faster. At 35° apart
ORB's panorama is visibly wrong while SIFT's is still sub-pixel. For a hand-held
sweep with generous overlap ORB is fine; for widely-spaced shots it is not.

Noise tells the same story — at σ=40 ORB reaches 2.62 px against SIFT's 1.67 px,
with both losing most of their matches.

### Brute force or FLANN

| Search | Corner error | Cost |
|---|---:|---:|
| ORB + brute force | 0.91 px | 265 ms |
| ORB + FLANN | 0.65 px | 651 ms |
| SIFT + brute force | 0.08 px | **258 ms** |
| SIFT + FLANN | 0.07 px | 369 ms |

**FLANN is slower in every case here.** Building the index costs real time, and
a few thousand descriptors is a small enough problem that an exact search wins.
FLANN earns its keep when matching against a large database, not when matching
two photographs. It is offered because the comparison is worth making, and the
default is brute force because the measurement says so.

One detail matters if you try it: binary descriptors need the LSH index, not the
k-d tree. A k-d tree assumes a continuous space, and on bit strings it returns
nonsense rather than an error.

### What the ratio test is worth

| Ratio | Corner error | Inliers |
|---|---:|---:|
| 0.5 | 1.28 px | 520 |
| 0.7 | 0.54 px | 1053 |
| 0.75 | 0.83 px | 1159 |
| 0.95 | 0.94 px | 1567 |
| 1.0 (disabled) | 0.38 px | 1613 |

Almost nothing, on this scene — the spread across the whole range is within the
run-to-run noise. That is worth stating plainly, because the ratio test is
usually presented as essential.

It is essential when nothing downstream checks the matches. Here **RANSAC is
already rejecting outliers**, and doing it with a geometric model rather than a
descriptor heuristic, so the ratio test has little left to contribute. It would
matter much more on real photographs with repetitive structure — rows of
windows, brickwork, foliage — where a descriptor's second-best match is
genuinely as close as its best.

These figures are medians over five rendered scenes. Single-run numbers moved by
a factor of three and suggested a trend that was not there; RANSAC samples at
random and ORB's keypoints shift with the texture, so one run of a parameter
sweep measures the noise as much as the parameter.

### Composing a sweep: which image to keep still

Every homography is measured between a *pair*, so building one canvas means
composing a chain of them onto a common frame. Which frame is not a detail.

Seven views, 60° of sweep in total:

| Reference | Result |
|---|---|
| first image | **fails** — canvas would be 5,863,246 × 2,972,723 px |
| **middle image** | 0.08 px corner error, canvas 1921 × 832 |
| last image | **fails** — canvas would be 1,408,663 × 825,227 px |

The failures are the result, not an accident. A flat panorama is a perspective
image, and a perspective image cannot show a wide angle: as a view approaches
90° from the reference, its image plane turns edge-on and its corners head for
infinity. Composing a 60° sweep onto an end image puts the far view close
enough to that limit for the canvas to explode. Composing onto the middle halves
the worst angle, and it fits comfortably.

This is why real panorama tools reproject onto a **cylinder or a sphere** before
compositing a wide sweep, and why this one does not attempt 360°.

Within that limit, length costs surprisingly little:

| Images | Corner error | Overlap disagreement | Seam |
|---|---:|---:|---:|
| 2 | 1.60 px | 1.23 | 1.38 |
| 3 | 0.46 px | 0.73 | 1.17 |
| 5 | 0.38 px | 0.75 | 1.16 |
| 7 | 0.38 px | 0.86 | 1.24 |
| 9 | 0.47 px | **2.13** | **3.00** |

Per-pair geometry stays flat, because each pair is measured independently. What
grows is the *photometric* disagreement, as composed homographies carry
accumulated error outward from the reference — and at nine views the seam metric
triples, which is the point where the panorama starts to look wrong even though
no individual homography is bad.

### Exposure, and why it dominates everything

An auto-exposing camera re-meters as it pans, so adjacent frames of the same
scene differ in brightness. Measured against the true scene:

| Exposure variation | Compensation on | Compensation off |
|---|---:|---:|
| none | 2.91 (32.9 dB) | 2.79 (32.9 dB) |
| ±20% | 2.91 (33.0 dB) | 11.83 (24.9 dB) |
| ±35% | 3.17 (32.6 dB) | 19.75 (20.6 dB) |
| ±50% | 3.65 (31.8 dB) | **27.49 (17.8 dB)** |

A single scalar gain per image, solved from the overlaps, is the single largest
quality win in the whole pipeline — larger than the choice of blender, larger
than the choice of detector. Without it, a 50% exposure spread costs 14 dB.

### Blending, and the limits of measuring it

With exposure already compensated, blending deals with what remains: the images
never agree exactly, because the geometry is never perfect to the pixel.
Injecting a controlled misalignment and comparing against the true scene:

| Misalignment | overwrite | feather | multi-band |
|---|---:|---:|---:|
| 0 px | 1.55 | 1.56 | 3.19 |
| 1 px | 3.49 | **2.85** | 4.36 |
| 2 px | 5.71 | **4.41** | 5.88 |
| 4 px | 9.25 | **6.84** | 8.27 |
| 8 px | 14.24 | **10.19** | 11.50 |

Feather wins at every misaligned level and ties overwrite when the images align
perfectly, and multi-band — the textbook answer — comes second, beating
overwrite only from 4 px onwards.

**This is a result about the metric as much as about the blenders.** Mean
absolute error rewards averaging, which is exactly what feathering does, and it
charges multi-band for the small reconstruction error of its pyramid while
giving it no credit for the thing it is actually good at: keeping high-frequency
detail sharp instead of doubling it. The seam column tells a different story,
with overwrite's visibility climbing from 1.10 to 1.54 as misalignment grows
while feather and multi-band stay flat.

Multi-band remains the default because what it optimises — a join that is smooth
in brightness and sharp in detail — is a perceptual property that a pixel
difference does not capture. But the honest summary is that on these images the
simpler blender scores better, and `results/blend-comparison.jpg` lets you judge
for yourself.

The mechanism is worth knowing regardless. Hiding an exposure step needs a
*wide* transition; hiding a misalignment needs a *narrow* one. A Laplacian
pyramid gets both by blending each frequency band over a width suited to it —
low frequencies very wide, fine detail over a few pixels — because the weight
maps are blurred in step with the image bands.

### A normalisation bug worth describing

A homography is defined up to scale, so the conventional tidy-up is to divide
by the bottom-right entry to make it one. That is fine until the entry is near
zero — which is not pathological at all. It happens whenever the mapping sends
the origin near the horizon, and a rotated view composed with a large scene
offset does exactly that.

The symptom was specific and misleading: in a seven-view sweep, one pair
reported **579 px** of corner error while its five neighbours reported 0.05 px,
and the offending fit had 1507 inliers and a 0.06 px residual — a textbook-perfect
fit scored as a catastrophe. The matrix had been inflated by three orders of
magnitude by the division, and the following inverse lost every significant
digit, producing a "true" homography that mapped all four corners to the origin.

Scaling by the Frobenius norm when the bottom-right entry is small is always
safe, and loses nothing since the scale is arbitrary. The lesson generalises:
*normalising by an element* assumes that element is not small, and homographies
provide no such guarantee.

## Test

From `python/`:

```powershell
python -m unittest discover -s tests -v
```

95 tests, no fixture files — every image is rendered by the project.

Covered: rendered views overlapping and being feature-rich; **the ground truth
composing correctly**, so `H(0→2)` equals `H(1→2)·H(0→1)`; every detector
building, including where OpenCV 5 moved AKAZE and BRISK; cross-check keeping
most matches rather than collapsing them; FLANN matching with the right index
per descriptor type; homography normalisation not changing the mapping,
plausibility rejecting reflections, collapses and non-finite matrices; a known
transform recovered to 0.01 px, outliers rejected by RANSAC and **least squares
wrecked by the same outliers**; distance weights rising from the border inward;
every blend mode avoiding a hard step, multi-band falling back on a canvas too
small for a pyramid, uncovered pixels staying black; gain compensation
equalising a known difference and leaving matched images alone; canvas bounds
shifting negative coordinates into view and refusing an absurd canvas; warping
producing a mask from coverage rather than from darkness, so a genuinely black
corner is not treated as missing data; the reference image staying unwarped;
accurate geometry against truth on both exact scene types; **parallax ghosting
even though the geometry fits**; exposure compensation measurably improving
fidelity; and end-to-end runs over rendered views, files on disk, corrupt files
and unrelated images.

## Project layout

```text
12-image-stitching/
├── README.md
├── assets/input/ , assets/output/
├── results/              # benchmark, report, match and blend figures
├── scripts/
│   └── benchmark.py      # every number in this README
└── python/
    ├── stitch.py         # entry point
    ├── requirements.txt
    ├── src/
    │   ├── app.py        # CLI and reporting
    │   ├── features.py   # detectors, BF/FLANN, ratio test, cross-check
    │   ├── homography.py # RANSAC fitting, plausibility, corner error
    │   ├── stitch.py     # composition, canvas, warping, fidelity
    │   ├── blend.py      # gain compensation and the three blenders
    │   ├── synth.py      # rendered views with exact homographies
    │   └── errors.py
    └── tests/
        └── test_stitching.py
```

## Common problems

**"could not relate the images to one another" —** they probably do not overlap
enough. Aim for at least a third of each frame in common, and give the images in
sweep order; only neighbouring pairs are matched.

**Some images are skipped —** one pair in the chain failed, and everything beyond
the break is dropped rather than attached at a guessed position. Re-shoot that
gap with more overlap.

**"the panorama would be N×M pixels" —** the sweep is too wide for a flat
panorama, or a homography is wrong. Use fewer images, or let the reference
default to the middle instead of setting `--reference`.

**The result ghosts or doubles —** parallax. The camera translated between shots
while the scene has depth. Pivot the camera instead of stepping sideways.

**Visible brightness bands —** check that `--no-compensate` is not set. It is the
largest single quality factor.

**Blurred detail in the overlaps —** try `--blend multiband` if you changed it, or
reduce `--feather`.

**It is slow —** use `--max-dimension 1600`, which stitches at reduced size.

## Limitations and possible improvements

- **Flat panoramas only.** No cylindrical or spherical reprojection, so sweeps
  much beyond 60° cannot be composed at all — measured above. This is the single
  biggest missing feature.
- **No bundle adjustment.** Homographies are chained outward from the reference
  and never jointly refined, so error accumulates along the sweep; the seam
  metric triples by nine images. Real stitchers optimise all the camera
  parameters together.
- **Neighbouring pairs only.** Images must be given in sweep order, and a
  general unordered set is not handled. Matching all pairs and finding a
  spanning tree would fix it at quadratic cost.
- **No seam finding.** Blend weights come from distance to each image's border,
  not from a seam routed around moving objects. A person who walked between
  shots will be blended into a ghost rather than cut around.
- **Gain compensation is a single scalar per image**, so it cannot correct
  vignetting, which darkens frame edges and is a common source of residual
  banding.
- **The numbers come from rendered views.** The geometry is genuine — real
  homographies, exact ground truth — but there is no lens distortion, no motion
  blur and no rolling shutter, all of which make real stitching harder. The
  ratio-test result in particular would look different on repetitive real
  texture.
- **Blending is judged by pixel difference**, which systematically favours
  averaging. A perceptual metric would rank multi-band differently, and the
  honest position is that this benchmark cannot settle that comparison.
