# Which OpenCV Object Tracker Should You Actually Use?

Not another walkthrough of `cv2.TrackerKCF_create`. This project runs OpenCV's
trackers against ground truth, one difficulty at a time, and answers the
question with numbers.

```
sequence + true box per frame -> one-pass evaluation (never re-initialised)
    -> overlap and centre error per frame
    -> success plot, precision plot, frame rate, failure and recovery
```

OpenCV and NumPy only — the charts are drawn with OpenCV too, so there is no
plotting dependency.

**The short answer**, measured below: **CSRT** if you can afford roughly 10–30
fps — it wins overall and wins the fast-motion sequence outright. **MOSSE** if
you cannot, and the target neither grows nor moves far. **TLD** if the thing you
cannot tolerate is losing the target for good, because it is the only one here
that can find it again.

KCF, the usual middle recommendation, finished **last of seven overall**, worst
on four of the eight sequences and second-worst on three more.

## Features

- Seven trackers behind one interface: MOSSE, KCF, CSRT, MedianFlow, MIL,
  Boosting, TLD — across `cv2` and `cv2.legacy`
- Eight rendered sequences, each varying exactly one difficulty
- One-pass evaluation with success and precision plots, AUC, frame rate,
  failure frame and recovery
- Occluded frames excluded from scoring, because nothing can track what is not
  visible
- A self-report metric: does the tracker know when it has lost the target?
- Side-by-side comparison video, contact sheet, and five chart types
- Works on your own video with `--roi` or an interactive `--select`
- A benchmark producing every number below

## Requirements and setup

- Python 3.10 or newer (verified with Python 3.12)
- `opencv-contrib-python` — the legacy trackers are not in the base package
- No GPU

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r python/requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate`.

## Run

See what this build provides:

```powershell
python python/track.py --list
```

Compare the default set on a rendered sequence:

```powershell
python python/track.py --sequence scale --frames 120 --out results/scale
```

```text
Sequence: scale, 120 frames at 640x480

tracker         AUC  succ@.5  prec@20     fps   fail  recov
-----------------------------------------------------------
CSRT          0.849     1.00     1.00      16      -      -
MOSSE         0.557     0.49     1.00    4513      -      -
MedianFlow    0.541     0.65     0.63     275     90     no
KCF           0.524     0.49     1.00     157      -      -
MIL           0.456     0.44     0.57       6      -      -
```

Add a comparison video and pick your own trackers:

```powershell
python python/track.py --sequence occlusion --tracker CSRT --tracker TLD `
                       --tracker MOSSE --save-video results/occlusion-trio.avi `
                       --out results/occlusion-trio
```

Track an object in your own footage:

```powershell
python python/track.py --video clip.mp4 --select --tracker CSRT
python python/track.py --video clip.mp4 --roi 320,180,80,60 --tracker all
```

Reproduce every measurement:

```powershell
python scripts/benchmark.py --out results
```

`--help` lists every option.

## How it works

### The protocol, and why it is unforgiving

**One-pass evaluation**: initialise on the first frame, run to the end, never
re-initialise. It is the protocol that matches the question people actually
have — "can I point this at something and walk away" — and it is harsh by
design. A tracker that fails at frame 30 of 120 scores badly for the remaining
90, which is exactly what it would cost in an application.

Two details change the numbers more than they look like they should.

**The first frame is not scored.** It is the frame the tracker was *told* the
answer for, and counting it adds one perfect frame to every result.

**Occluded frames are not scored.** When the target is behind the bar, no
algorithm can find it, and counting those frames measures the sequence rather
than the tracker. What happens *after* it reappears is counted in full, and
that is where the interesting differences are.

### Two curves, because one number hides the story

- **Success plot** — the fraction of frames whose overlap (IoU) with the truth
  exceeds a threshold, swept from 0 to 1. Its area, the **success AUC**, is what
  the rankings here use.
- **Precision plot** — the fraction of frames whose *centre* is within some
  distance, conventionally quoted at 20 pixels. It ignores the box size
  entirely.

Reporting both is not thoroughness, it is necessary. On the scale sequence:

| Tracker | Success AUC | Success @0.5 | Precision @20px | Adapts scale |
|---|---:|---:|---:|---|
| **CSRT** | **0.849** | 1.00 | 1.00 | yes |
| MOSSE | 0.557 | **0.49** | **1.00** | no |
| MedianFlow | 0.541 | 0.65 | 0.63 | yes |
| KCF | 0.524 | **0.49** | **1.00** | no |
| MIL | 0.456 | 0.44 | 0.57 | no |

Look at MOSSE and KCF: **precision 1.00, success 0.49**. Their centres are
perfect on every single frame — they never lose the object — and they still get
half the frames "wrong", because they hold the box they were given while the
target doubles in size. A benchmark reporting only precision would rank them
alongside CSRT. A benchmark reporting only success would suggest they had lost
the target, which they had not.

**The gap between the two columns is the scale-adaptation story**, and it is
only visible if you print both.

### The overall ranking

Seven trackers, eight sequences, three scene seeds each — 168 runs. Success AUC
averaged over the sequences, frame rate as the median:

| Tracker | Success AUC | Precision @20px | FPS | Runs lost |
|---|---:|---:|---:|---:|
| **CSRT** | **0.779** | 0.89 | 15 | 3 of 24 |
| Boosting | 0.652 | 0.77 | 31 | 6 of 24 |
| MedianFlow | 0.625 | 0.65 | 289 | 12 of 24 |
| MOSSE | 0.612 | 0.73 | **1927** | 8 of 24 |
| MIL | 0.610 | 0.77 | 11 | 6 of 24 |
| TLD | 0.602 | **0.93** | 18 | **1 of 24** |
| KCF | 0.463 | 0.60 | 119 | 12 of 24 |

CSRT wins by a clear margin and KCF comes last by a clear margin. The three
columns disagree about everything in between, which is the honest summary: there
is no second place, only trade-offs.

TLD is the most interesting row. Its AUC is nearly the lowest, yet it has the
**highest precision and loses the target permanently in only 1 run of 24**. Its
boxes are loose — poor overlap — but it almost never loses the thing entirely,
because it is the only tracker here that can find it again. If your failure mode
is "lost it and never came back", TLD is the one that does not do that.

Boosting placing second is a result I did not expect from the oldest algorithm
in the set, and it comes with a caveat: it scores well on the seven sequences
where appearance is stable and collapses on fast motion like almost everything
else.

### What breaks each tracker

Each sequence varies one thing. Success AUC, 120 frames, all seven trackers,
median over three scene seeds:

| Sequence | Best | Worst | What it tests |
|---|---|---|---|
| smooth | Boosting 0.99 | TLD 0.72 | nothing — the baseline |
| clutter | Boosting / MedianFlow 0.99 | TLD 0.58 | look-alike distractors |
| illumination | Boosting 0.98 | **KCF 0.36** | brightness changing ×3 |
| **fast** | **CSRT 0.94** | **KCF 0.00** | 38 px of motion per frame |
| scale | MedianFlow 0.92 | KCF 0.52 | target doubling in size |
| deformation | Boosting / CSRT / MOSSE 0.58 | MedianFlow 0.10 | aspect ratio changing |
| rotation | KCF / MIL 0.57 | MedianFlow 0.27 | spinning in the image plane |
| occlusion | TLD 0.57 | KCF 0.47 | passing behind a bar |

Three results are worth drawing out.

**Fast motion is the great separator.** At 38 pixels per frame, CSRT scores
0.94 and TLD 0.71, while everything else collapses — MedianFlow 0.25, MOSSE
0.03, Boosting 0.03, MIL 0.01, KCF 0.00.
Correlation filters search a window around the last position; move further than
that window in one frame and the target is simply not in the search. CSRT uses a
larger search region and survives. This is the single biggest practical
difference between them, and it is invisible on gentle footage.

**Rotation beats everyone**, and partly for a reason that is not the trackers'
fault. The ground-truth box stays axis-aligned, as it does in every tracking
benchmark, so a rotating square genuinely does not fit it — even a perfect
tracker cannot score 1.0. The spread between 0.57 and 0.27 is still real, but
the absolute numbers here say as much about the annotation convention as about
the algorithms.

**MedianFlow is bimodal.** It is the best of the seven on the scale sequence
and the worst on two. It tracks points and keeps the ones whose
forward-backward journey returns to where it started, which is superb when the
target keeps its appearance and useless when the appearance changes — under
deformation (0.10) and rotation (0.27) the points it was following stop
existing.

### Occlusion: the only one that comes back

A 120-frame sequence where the target passes behind a textured bar and emerges:

| Tracker | Success AUC | Success @0.5 | Failure frame | Recovered |
|---|---:|---:|---:|---|
| **TLD** | **0.598** | **0.76** | — | **never lost it for good** |
| MedianFlow | 0.529 | 0.53 | 79 | no |
| MOSSE | 0.513 | 0.53 | 79 | no |
| CSRT | 0.509 | 0.53 | 79 | no |
| KCF | 0.470 | 0.53 | 79 | no |

Four of the five fail at the same frame and never recover. The 0.53 success
rate is almost exactly the fraction of the sequence before the occlusion: they
track perfectly, lose the target behind the bar, and spend the rest of the
sequence on the occluder.

TLD is the exception, and the reason is structural rather than a matter of
tuning. It is the only one of the group that carries a **detector**: it keeps a
model of the target's appearance and scans the frame for it independently of
where the tracker thinks it is. When the target reappears, the detector finds
it. Nothing else here has anything to find it with.

That is the whole argument for TLD, and it comes at a price — 17 fps, drifty
boxes, and a success AUC that is only 0.07 ahead of trackers that spent half the
sequence pointing at a wall.

`results/occlusion/overlap.png` shows this better than any table: four lines
drop to zero at the shaded band and stay flat, while TLD's climbs back.

### Speed, which spans more than two orders of magnitude

Frame rate on identical 640×480 work:

| Tracker | FPS | Family |
|---|---:|---|
| MOSSE | ~2153 | correlation filter |
| MedianFlow | ~293 | optical flow |
| KCF | ~76 | correlation filter |
| Boosting | ~32 | online classifier |
| CSRT | ~19 | correlation filter |
| TLD | ~11 | detector + tracker |
| MIL | ~8 | online classifier |

MOSSE is **about 110× faster than CSRT**. Absolute figures move by tens of
percent between runs on a loaded laptop and should not be quoted; the ordering
was identical in every run, and a gap this wide is not noise.

What this means in practice is less about frame rate than about budget. At
640×480 everything except CSRT, TLD and MIL runs faster than a 30 fps camera,
so the real question is how much of the CPU is left for everything else — and
the answer ranges from "essentially all of it" to "none". Tracking twenty
objects at once turns MOSSE's 2153 fps into 108 and CSRT's 19 into less than
one.

### Does the tracker know when it has lost the target?

An under-discussed property, and arguably the most useful one. A tracker that
reports failure when it has genuinely lost the object lets the application do
something — re-detect, alert, stop. A tracker that silently returns a confident
wrong box does not.

The measurement has to be set up carefully, and the first attempt here was
wrong. Comparing a tracker's success flag against reality across all frames
measures agreement, and agreement is dominated by the easy case: the tracker is
on target and says so. On that metric a tracker that *never* reports failure
scored 0.85, ahead of ones with a real self-check, purely by being right most of
the time.

Conditioning on the frames where the track was **actually** lost asks the
question only where the answer matters. Over the occlusion, fast and
deformation sequences:

| Tracker | Lost frames admitted |
|---|---:|
| **CSRT** | **1.00** |
| KCF | 0.68 |
| MOSSE | 0.50 |
| MedianFlow | 0.33 |
| MIL | 0.00 |
| Boosting | 0.00 |
| TLD | never lost the target |

Two things here contradicted what the documentation led me to write.

**CSRT is the honest one**, admitting every lost frame. The expectation was
MedianFlow: its forward-backward check — track points forward, track them back,
keep the ones that return to where they started — is a genuine consistency test
and the only one in this group that is structurally capable of noticing failure.
It admits a third of its lost frames. Having the right mechanism is not the same
as having a well-set threshold.

**MIL and Boosting never report failure at all**, across 360 frames of the
hardest sequences. Their success flag carries no information, which is worth
knowing before building anything on it.

The `detects_failure` flags in `trackers.py` were corrected from these
measurements rather than from the documentation: MOSSE does report failure,
and TLD — the one with a detector, which might be expected to know best — never
did.

### Which one, then

| If you need | Use | Why |
|---|---|---|
| the best accuracy, and 15–30 fps is enough | **CSRT** | wins overall and fast motion outright; second to MedianFlow on scale |
| to track many objects, or on a tiny CPU | **MOSSE** | 110× faster, fine if scale and motion are modest |
| to know whether the track is still good | **CSRT** | admits every lost frame; MIL and Boosting admit none |
| recovery after full occlusion | **TLD** | the only one with a detector |
| a safe default | **CSRT** | it is the least bad on the most axes |

KCF is the recommendation this benchmark does not support. It is slower than
MOSSE, less accurate than CSRT, scored worst on four of eight sequences, and
collapsed outright on fast motion and illumination change. It is a reasonable
*algorithm* — the circulant trick that trains on thousands of shifted patches
for the price of an FFT is genuinely clever — but as a default it is dominated
on both sides.

**These are rendered sequences**, and the caveats in the limitations section
are real. Nothing here replaces trying two trackers on your own footage, which
is what `--video` is for.

## Test

From `python/`:

```powershell
python -m unittest discover -s tests -v
```

90 tests, no fixture files — every sequence is rendered by the project.

Covered: overlap and centre error, including that precision is blind to box
size; every sequence rendering with boxes inside the frame; **difficulty not
depending on sequence length**, because motion is pixels per frame rather than a
fraction of the run; occlusion hiding the target in one contiguous run;
illumination, deformation and scale sequences actually varying what they claim
to; the tracker registry, case-insensitive resolution, and a fresh tracker being
built every time; a tracker that throws being treated as a lost track rather
than ending the run; the first frame and occluded frames excluded from scoring;
a reported failure still scoring zero; recovery reported as `None` when the
track never dropped, and a failure frame requiring a permanent loss; **the
findings this README rests on pinned as tests** — scale-adaptive beating fixed
scale on growth, fixed scale keeping its centre while losing overlap, only a
re-detecting tracker recovering from occlusion, MOSSE being far faster than
CSRT, and fast motion defeating a correlation filter; chart palette stability
and a ninth series being refused rather than generated; rendering and video
output; and end-to-end CLI runs including a video, which correctly reports that
it has no ground truth.

## Project layout

```text
14-tracker-comparison/
├── README.md
├── assets/input/ , assets/output/
├── results/                 # charts, comparison video, benchmark
├── scripts/
│   └── benchmark.py         # every number in this README
└── python/
    ├── track.py             # entry point
    ├── requirements.txt
    ├── src/
    │   ├── app.py           # CLI and reporting
    │   ├── trackers.py      # one interface over cv2 and cv2.legacy
    │   ├── evaluate.py      # one-pass evaluation, success and precision
    │   ├── synth.py         # sequences with a true box per frame
    │   ├── chart.py         # charts drawn with OpenCV
    │   ├── render.py        # annotated frames, comparison video
    │   └── errors.py
    └── tests/
        └── test_tracking.py
```

## Common problems

**"this OpenCV build does not provide MOSSE" —** install `opencv-contrib-python`.
MOSSE, MedianFlow, Boosting and TLD live in `cv2.legacy` and are not in the base
package.

**Everything fails immediately on my video —** the initial box is probably wrong.
Use `--select` to draw it, and make sure it contains the object and little else.

**The tracker follows something else after an occlusion —** expected for every
tracker here except TLD. None of them re-detect. If this matters, run a detector
periodically and re-initialise.

**The box stays the same size while the object grows —** MOSSE, KCF and MIL hold
a fixed box by design. Use CSRT or MedianFlow.

**It loses the target when it moves quickly —** correlation filters search a
window around the last position. Use CSRT, or process more frames per second so
the per-frame motion is smaller.

**The accuracy columns are missing on my video —** there is no ground truth for
arbitrary footage, so only speed is reported. Accuracy numbers against a guessed
box would be meaningless.

## Limitations and possible improvements

- **The sequences are rendered.** The geometry and the occlusions are exact,
  which is what makes the scores meaningful, but the target is a rigid synthetic
  patch on a synthetic background. There is no motion blur, no compression
  artefact, no shadow and no out-of-plane rotation. Expect every tracker to do
  worse on real footage; the *ordering* is what this benchmark is for.
- **One target, always present or fully hidden.** Partial occlusion, which is far
  more common than total, is not tested at all.
- **No multi-object tracking**, and no identity management. Tracking twenty
  objects is not twenty independent trackers in any system that works well.
- **The neural trackers are missing.** OpenCV 5 also ships `TrackerNano`,
  `TrackerVit` and `TrackerDaSiamRPN`, which need downloaded ONNX weights. They
  would almost certainly change the ranking — modern learned trackers beat all of
  these — and leaving them out is a limit of what runs offline, not a judgement.
- **Rotation is scored against an axis-aligned box**, which no rotating object
  can fill. The sequence is still informative comparatively, but the absolute
  numbers are pessimistic for every tracker.
- **Timings are wall-clock on a loaded laptop**, single-threaded, at one
  resolution. They move by tens of percent between runs.
- **Parameters are left at their defaults.** Every tracker here has knobs, and a
  tuned KCF would do better than the KCF measured above. The comparison is of
  out-of-the-box behaviour, which is how most people use them.
