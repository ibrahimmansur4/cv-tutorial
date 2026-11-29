# Stereo Vision + Depth Estimation

Recover distance from two photographs taken side by side, and measure how
accurately — in millimetres, against known truth.

```
rectified pair -> block or semi-global matching -> disparity
               -> Z = f*B/d -> depth map -> point cloud
```

OpenCV and NumPy only. The roadmap for this project suggests a published stereo
dataset; the pairs here are **rendered instead**, which is better than
convenient: the true disparity of every pixel is known by construction, and so
is which pixels are visible to only one camera. That turns "the depth map looks
about right" into a bad-pixel percentage, and separates "the algorithm was
wrong" from "the answer was not in the images".

## Features

- Block matching and semi-global matching, fully parameterised
- Depth in metres, with the search range translated into a reachable distance
- **Per-surface scoring**, so textured, flat, gradient and periodic patches are
  judged separately rather than averaged together
- Occlusion-aware metrics: errors reported with and without unmatchable pixels
- Left-right consistency checking and the WLS edge-preserving filter
- Point-cloud export to PLY
- Four rendered scenes, each built to expose one failure mode
- False-colour output that distinguishes "no answer" from "far away"
- A benchmark producing every number below

## Requirements and setup

- Python 3.10 or newer (verified with Python 3.12)
- No GPU, and no second camera — the pairs are rendered

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r python/requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate`.

## Run

Render a pair and match it, scored against truth:

```powershell
python python/depth.py --synthetic staircase
```

```text
Rig: f=554.3 px, baseline=0.120 m, f*B=66.51
Search range 0..96 px covers 0.69 m to 66.5 m
Depth resolution: 15.0 mm/px at 1 m, 376 mm/px at 5 m

SGBM in 236 ms, 84.8% of pixels matched
Disparity 5.9..67.3 px, depth 0.99..11.20 m

--- against ground truth ---
density 91.3%  bad>1px 0.8%  bad>2px 0.8%  bad>4px 0.7%
mean error 0.47 px, rms 1.90 px (260562 of 285247 matchable pixels answered)
depth error 0.151 m median, 3.3% relative

By surface:
  background                   density  87.9%  bad>2px   0.9%
  slab at 1.0 m                density  76.7%  bad>2px   0.9%
  slab at 2.2 m                density  99.9%  bad>2px   0.8%
  slab at 3.4 m                density  99.9%  bad>2px   0.5%
  slab at 4.6 m                density 100.0%  bad>2px   0.7%
```

Write a pair to disk, then match it as you would a real one:

```powershell
python scripts/make_stereo.py --scene staircase --out assets/input/staircase
python python/depth.py --left assets/input/staircase/left.png `
                       --right assets/input/staircase/right.png `
                       --rig assets/input/staircase/rig.json --ply results/cloud.ply
```

Your own rectified pair:

```powershell
python python/depth.py --left left.jpg --right right.jpg --baseline 0.12 --fov 60
```

See where each matcher gives up:

```powershell
python python/depth.py --synthetic textureless --algorithm bm --block-size 15
python python/depth.py --synthetic textureless --algorithm sgbm
```

Reproduce every measurement:

```powershell
python scripts/benchmark.py --out results
```

`--help` lists every option.

## How it works

### One equation

Two cameras side by side, looking the same way. A point at distance `Z` appears
in the right image `d` columns to the left of where it appears in the left one,
and

```
          f * B
    Z = ---------            d = x_left - x_right
            d
```

`f` is the focal length **in pixels** and `B` the baseline in metres, so `f*B`
is in pixel-metres and dividing by a disparity in pixels leaves metres. For the
default rig, `f*B = 66.5`: a disparity of 66 px means 1 m away, 6.6 px means
10 m.

Everything else in this project is either finding `d` or dealing with the
consequences of that reciprocal.

### Depth and disparity are reciprocals, and that governs everything

Differentiating the equation:

```
    dZ/dd = -f*B / d^2 = -Z^2 / (f*B)
```

A fixed disparity error produces a depth error that grows with the **square** of
the distance. Measured on the staircase scene, where every slab's true depth is
known:

| True depth | Median error | Relative | Predicted per px of disparity |
|---|---:|---:|---:|
| 1.1 m | **7.3 mm** | 0.7% | 20 mm |
| 2.0 m | 17.0 mm | 0.8% | 60 mm |
| 3.2 m | 74.5 mm | 2.2% | 159 mm |
| 5.0 m | 150.8 mm | 3.3% | 376 mm |
| 8.0 m | **313.8 mm** | 3.9% | 962 mm |

Seven times the distance, forty-three times the error — close to the
forty-nine the square law predicts. This is not an algorithm limitation and no
amount of tuning changes it; it is why stereo is a close-range sensor.

The measured errors are consistently *better* than one pixel's worth, because
SGBM interpolates disparity to sub-pixel precision. At 1.1 m one pixel is worth
20 mm and the median error is 7.3 mm, so the matcher is resolving disparity to
roughly a third of a pixel.

### What the search range can and cannot reach

The matcher searches disparities from `min` to `min + num_disparities`. Since
disparity and depth are reciprocals, that is a **distance window**, and the near
edge is hard: an object closer than `f*B / num_disparities` has a disparity
outside the search and is not found at all.

With the nearest object at 0.90 m:

| Search range | Reaches | Density | Bad > 2 px |
|---|---|---:|---:|
| 32 px | 2.08 m | 83.1% | **8.3%** |
| 48 px | 1.39 m | 78.9% | 6.8% |
| 64 px | 1.04 m | 75.7% | 6.4% |
| **96 px** | **0.69 m** | 84.8% | **0.2%** |
| 128 px | 0.52 m | 79.5% | 0.2% |
| 192 px | 0.35 m | 72.3% | 0.3% |

The error collapses by a factor of forty the moment the range reaches past the
nearest object, and widening it further buys nothing but time. The symptom of
getting this wrong is distinctive and easy to misread: a hole, or confident
nonsense, over the **nearest and most important object in the scene**, while
everything behind it looks perfect.

The far edge is softer — disparity below about a pixel is indistinguishable
from zero, which sets a horizon of `f*B` metres, or 66 m here.

### Block matching against semi-global matching

**StereoBM** slides a window along the row and keeps the shift with the smallest
sum of absolute differences. One decision per pixel, from one window of
evidence. **StereoSGBM** keeps the per-pixel costs and adds a smoothness
penalty, then minimises the total exactly along several 1D paths through each
pixel and sums the results — Hirschmüller's *semi*-global approximation to a 2D
optimisation that is intractable.

| Scene | BM density / bad | SGBM density / bad | BM time | SGBM time |
|---|---|---|---:|---:|
| staircase | 83.4% / 1.1% | 91.3% / 0.8% | 22 ms | 238 ms |
| occlusion | 75.3% / 0.4% | 84.8% / 0.2% | 25 ms | 195 ms |
| slanted | 80.2% / 1.0% | 88.4% / 1.0% | 19 ms | 179 ms |
| textureless | 48.6% / **2.1%** | 78.7% / **7.6%** | 16 ms | 154 ms |

SGBM answers more of every scene, at roughly ten times the cost. On the first
three it is also more accurate. On the fourth it is **less** accurate — and that
row is the interesting one.

### Which surfaces each matcher can handle

One scene, four patches at the same depth, scored separately:

| Surface | BM density / bad | SGBM density / bad |
|---|---|---|
| background (textured) | 73.1% / 0.1% | 86.4% / 0.3% |
| textured block | 42.4% / 0.1% | 47.3% / 0.7% |
| **flat block** | **6.1% / 88.5%** | **49.0% / 94.3%** |
| ramp block | 18.2% / 16.7% | **99.4% / 2.1%** |
| **periodic block** | **1.2% / 50.0%** | **77.8% / 5.9%** |

Three things worth taking from this.

**A flat patch defeats both, differently.** With no texture, every shift matches
equally well and there is no information to recover. BM's uniqueness check
notices and declines — 6% density, which is honest. SGBM's smoothness prior
propagates a disparity inward from the patch's edges and answers 49% of it, of
which 94% is wrong. SGBM is not better here; it is *more confident*, which is
worse. A hole is a signal that the depth is unknown, and a wrong number is not.

**A periodic patch is where SGBM earns its keep.** Stripes give a sharp best
match at the correct shift *and* at the correct shift plus one period, so a
local matcher can lock onto the wrong one with full confidence: BM answers
almost nothing and half of what it does answer is wrong. SGBM's smoothness term
breaks the tie by preferring the candidate consistent with the surroundings, and
gets 77.8% density at 5.9% bad. Brickwork, fencing, railings and tiled floors
all do this to real stereo rigs.

**A smooth gradient is not the problem it looks like.** It has no corners and no
detail, and the intuition is that it should be unmatchable. It is recovered at
99.4% density and 2.1% bad. Matching does not need *features*, it needs
**uniqueness along the row**, and a ramp gives every column a distinct
brightness. What defeats it is ambiguity, not smoothness.

### The baseline trade-off

A wider baseline means a larger disparity for the same depth, so a fixed
disparity error buys a smaller depth error. It also means the cameras see more
different things:

| Baseline | Depth resolution at 2 m | Relative depth error | Occluded pixels |
|---|---:|---:|---:|
| 4 cm | 180 mm/px | 6.8% | **2.4%** |
| 8 cm | 90 mm/px | 3.6% | 4.7% |
| 12 cm | 60 mm/px | 3.3% | 7.1% |
| 20 cm | 36 mm/px | 1.0% | 11.9% |
| 30 cm | **24 mm/px** | **0.6%** | **16.1%** |

Precision improves by more than ten times from 4 cm to 30 cm, and the fraction
of pixels no algorithm can match rises from 2.4% to 16.1%. There is no best
answer, only a choice: a long baseline for accurate depth on large smooth
objects, a short one for complete coverage of a cluttered close-range scene.

### Window size

| Matcher | Window | Density | Bad > 2 px |
|---|---|---:|---:|
| BM | 5 | 70.5% | **0.4%** |
| BM | 15 | 80.2% | 1.0% |
| BM | 31 | 77.4% | 1.3% |
| SGBM | 3 | 88.3% | 0.8% |
| SGBM | 7 | 88.4% | 1.0% |
| SGBM | 11 | 85.8% | **0.6%** |
| SGBM | 15 | 77.6% | **8.8%** |

A bigger window contains more evidence, so it answers more often; it also
assumes every pixel inside it shares one disparity, which a slanted or stepped
surface violates. The measurements are on a slanted scene for exactly that
reason, and SGBM's collapse at window 15 is that assumption failing.

SGBM is far less sensitive than BM over the usable range, which is why its
default window is small (7) and BM's is large (15): BM needs the evidence,
SGBM gets it from the smoothness term instead.

### Noise and mismatched cameras

| Noise | BM density / bad | SGBM density / bad |
|---|---|---|
| σ 0 | 83.4% / 1.1% | 91.3% / 0.8% |
| σ 5 | 79.0% / 1.2% | 91.1% / 0.9% |
| σ 10 | 75.3% / 1.2% | 90.6% / 1.2% |
| σ 20 | **69.9%** / 0.9% | **89.8%** / 1.4% |

| Right camera gain | BM density / bad | SGBM density / bad |
|---|---|---|
| ×1.0 | 83.4% / 1.1% | 91.3% / 0.8% |
| ×1.3 | 82.9% / 1.2% | 91.0% / 0.9% |
| ×2.0 | 79.3% / 1.1% | **81.7%** / 1.5% |

Both hold up remarkably well, and both lose *coverage* rather than accuracy —
noise makes matches ambiguous, the uniqueness check notices, and the matcher
declines. That is the right failure mode.

Brightness mismatch barely matters because both matchers pre-filter with an
X-Sobel operator and match on **gradients rather than on brightness**, and a
gain change leaves gradients proportional. Matching raw intensities would make a
×2 difference catastrophic. This is why real rigs can get away with two cameras
that are not identically exposed.

### Post-processing

| Method | Density | Bad > 2 px | Bad including occlusions | Time |
|---|---:|---:|---:|---:|
| raw | 84.8% | 0.2% | 0.5% | 335 ms |
| left-right consistency | **69.4%** | 0.2% | **0.2%** | 356 ms |
| WLS filter | **85.0%** | 0.2% | 1.5% | 538 ms |

These pull in opposite directions, and both are right.

**Consistency checking** matches in both directions and discards pixels where
the two disagree. A point visible to both cameras gets the same answer whichever
image leads; a point visible to one does not. It costs 15 points of density and
removes exactly the pixels that were unmatchable — the "including occlusions"
column halves. Use it when a wrong depth is worse than no depth.

**The WLS filter** smooths disparity while refusing to cross intensity edges, and
fills holes. It gains a little density and triples the occluded-pixel error,
because the holes it fills are mostly occlusions, where it is guessing. Use it
when a complete map matters more than every pixel being right.

The uniqueness ratio is the same trade-off at the matcher level: raising it from
0% to 25% on the ambiguous scene drops density from 81.3% to 74.4% and bad
pixels from 9.6% to 4.1%.

### Two bugs worth naming

**The fixed-point scale.** Both matchers return `CV_16S` with disparity
multiplied by 16, so sub-pixel precision survives in an integer type. Forgetting
to divide gives depths sixteen times too small — and the depth map still *looks*
correct, with the right shapes and the right relative ordering, which is what
makes it such a persistent bug.

**The sign in the Q matrix.** `reprojectImageTo3D` multiplies `(x, y, d, 1)` by
a 4×4 matrix and divides by the fourth result. Written with `-1/B` in the bottom
row instead of `+1/B`, every `Z` comes back negative: the point cloud is behind
the camera and mirrored, and in a viewer that auto-centres it looks entirely
plausible. This one was written wrongly here first and caught by a test that
compares a known disparity against `f*B/d` **including its sign**.

## Test

From `python/`:

```powershell
python -m unittest discover -s tests -v
```

83 tests, no fixture files — every pair is rendered by the project.

Covered: the disparity-depth relation in both directions and a known depth
giving a known disparity; zero disparity meaning "no match" rather than infinite
distance; depth resolution scaling as the square of distance and inversely with
baseline; **the Q matrix recovering the right depth with the right sign**; PLY
export; the rendered right view being shifted left by exactly `f*B/Z`; the
ground truth agreeing with each surface's depth; occlusions appearing behind
near objects and widening as the object comes closer; every scene rendering;
configuration validation for disparity ranges, block sizes and SGBM modes;
disparity recovered accurately by both matchers; **the fixed-point scale being
undone**; failures reported as zero rather than a negative sentinel; a search
range too small missing near objects; SGBM answering more of an ambiguous scene
than BM, and a flat surface defeating both; consistency checking preferentially
removing occluded pixels *among those that were answered*; the WLS filter
running; metrics where unanswered pixels lower density rather than accuracy and
occluded pixels can be excluded; false colour distinguishing "no answer" from
"far away"; and end-to-end runs writing images, reports and point clouds.

## Project layout

```text
13-stereo-depth/
├── README.md
├── assets/input/ , assets/output/
├── results/                 # benchmark, reports, point cloud
├── scripts/
│   ├── make_stereo.py       # render a pair + ground truth to disk
│   └── benchmark.py         # every number in this README
└── python/
    ├── depth.py             # entry point
    ├── requirements.txt
    ├── src/
    │   ├── app.py           # CLI and reporting
    │   ├── rig.py           # geometry, disparity-depth, Q matrix, PLY
    │   ├── matchers.py      # BM and SGBM, consistency check, WLS
    │   ├── metrics.py       # bad-pixel, depth error, per-surface scoring
    │   ├── colorize.py      # false colour, error maps, figures
    │   ├── synth.py         # rendered pairs with exact disparity
    │   └── errors.py
    └── tests/
        └── test_stereo.py
```

## Common problems

**The nearest object is missing or wrong —** the disparity search range does not
reach it. Raise `--num-disparities`; the run prints the nearest distance the
current range covers.

**Depths are about sixteen times too small —** the fixed-point scale was not
undone somewhere. This project divides by 16 in `matchers.compute`.

**Large holes in flat areas —** that is correct behaviour. There is no
information to recover there. `--algorithm sgbm` will fill them, but the
measurements above show those fills are mostly wrong.

**A repeating pattern comes out at the wrong depth —** periodic ambiguity. Use
SGBM, which resolves it from context, and raise `--uniqueness`.

**Everything is noisy speckle —** raise `--speckle-window`, or the block size.

**The depth map is fine but distances are wrong —** check `--baseline` and
`--fov`. Depth scales linearly with both, so a 20% error in either is a 20%
error in every distance.

**The point cloud is inside out —** the sign in the Q matrix. See above.

**It is slow —** use `--algorithm bm`, which is about ten times faster, or work
at a lower resolution.

## Limitations and possible improvements

- **Rectification is assumed, not performed.** Both images must already be
  row-aligned. A real pair needs `cv2.stereoCalibrate` and `cv2.stereoRectify`
  first, which needs a checkerboard and both cameras — the step this project
  cannot do with one webcam.
- **No sub-pixel refinement of its own.** SGBM interpolates internally; BM's
  output is coarser and a parabola fit to the cost curve would improve it.
- **The gain compensation problem is sidestepped**, because the pre-filter
  removes it. A rig with genuinely different lenses, with vignetting or
  different colour response, would need more.
- **Occlusion handling is detection, not inpainting.** Consistency checking
  marks occluded pixels; filling them plausibly needs a different kind of
  method entirely.
- **The measurements come from rendered pairs.** The geometry is exact — the
  disparity really is `f*B/Z` and the occlusions really are occlusions — but the
  surfaces are fronto-parallel, perfectly Lambertian, and free of specular
  highlights, motion blur and lens distortion. The slanted scene approximates a
  slope with thin steps rather than a true plane at an angle.
- **No real-time path.** Nothing here is optimised for a video stream; SGBM at
  640×480 takes about 200 ms per frame on a CPU.
- **Only two views.** Multi-view stereo resolves occlusions that two cameras
  cannot, by having a third see round the obstruction.
