#!/usr/bin/env python3
"""Run every tracker over every sequence and write the comparison tables.

```powershell
python scripts/benchmark.py --out results
python scripts/benchmark.py --out results --only overall --only speed
```

Every number in the README comes from here. The sequences are rendered, so each
has an exact box in every frame and each varies exactly one thing — which is
what lets a result be read as a cause rather than a correlation.

Timings are the least reliable column: they are wall-clock on a loaded laptop
and move by tens of percent between runs. The *ordering* of the trackers by
speed was stable across every run, and spans more than two orders of magnitude,
so the comparison survives the noise even though the absolute figures should
not be quoted.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python"))

from src import synth  # noqa: E402
from src.errors import TrackerError  # noqa: E402
from src.evaluate import run_tracker, summarise  # noqa: E402
from src.trackers import ALL_NAMES, DEFAULT_SET, SPECS, available, describe  # noqa: E402

SEQUENCES = ("smooth", "fast", "scale", "occlusion", "clutter", "illumination",
             "rotation", "deformation")
FRAMES = 120
SEEDS = (0, 1, 2)


@dataclass(frozen=True, slots=True)
class Row:
    setting: str
    auc: float | None = None
    precision: float | None = None
    fps: float | None = None
    note: str = ""


def tracker_names(*, everything: bool = True) -> list[str]:
    """Every tracker this build provides, in a fixed order.

    The order is fixed so rows and chart colours stay stable between runs.

    **This sweep takes a while** -- roughly half an hour for all seven trackers
    on a laptop CPU, and that is after two rounds of making it faster. The
    first version re-ran every (tracker, sequence, seed) combination once per
    experiment, which `_one_run` now memoises. The second was spending most of
    its time *rendering*: the background texture was regenerated from scratch
    for every frame rather than generated once and copied.

    What remains is irreducible: MIL runs at about 6 fps and TLD re-detects
    over the whole frame whenever it has lost the target, which on the fast
    sequence is most frames. 168 runs of 120 frames at those rates is simply
    twenty-odd minutes of tracking. `--only` exists for when you want one
    table rather than all of them.
    """
    usable = available()
    wanted = ALL_NAMES if everything else DEFAULT_SET
    return [name for name in SPECS if name in usable and name in wanted]


_CACHE: dict[tuple, tuple[float, float, float, int]] = {}


def _one_run(name: str, kind: str, seed: int, extra: tuple) -> tuple[float, float, float, int]:
    """Score one tracker on one scene, memoised.

    Several experiments below ask about the same runs from different angles --
    the overall ranking, the per-sequence grid and the per-difficulty tables all
    want the tracker-by-sequence scores. Without a cache each one re-runs
    everything, and the slow trackers (MIL at around 8 fps, Boosting, TLD) turn
    a few minutes of work into half an hour.
    """
    key = (name, kind, seed, extra)
    if key in _CACHE:
        return _CACHE[key]
    sequence = synth.build_sequence(kind, frames=FRAMES, seed=seed, **dict(extra))
    result = run_tracker(name, sequence)
    value = (
        result.success_auc,
        result.precision_rate(),
        result.fps,
        1 if result.failure_frame is not None else 0,
    )
    _CACHE[key] = value
    return value


def median_run(name: str, kind: str, *, seeds=SEEDS, **kwargs):
    """Median scores over several scene seeds.

    One scene is one sample: the background texture changes with the seed, and
    a tracker that happens to start on a distinctive patch does better. Three
    seeds is enough to stop the ordering flipping between runs.
    """
    extra = tuple(sorted(kwargs.items()))
    runs = [_one_run(name, kind, seed, extra) for seed in seeds]
    return (
        float(np.median([run[0] for run in runs])),
        float(np.median([run[1] for run in runs])),
        float(np.median([run[2] for run in runs])),
        sum(run[3] for run in runs),
    )


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------


def experiment_overall() -> tuple[str, list[Row]]:
    """Every tracker averaged over every sequence: the headline ranking."""
    rows: list[Row] = []
    for name in tracker_names():
        aucs, precisions, rates, failures = [], [], [], 0
        for kind in SEQUENCES:
            auc, precision, fps, fails = median_run(name, kind)
            aucs.append(auc)
            precisions.append(precision)
            rates.append(fps)
            failures += fails
        rows.append(
            Row(
                name,
                float(np.mean(aucs)),
                float(np.mean(precisions)),
                float(np.median(rates)),
                f"lost on {failures} of {len(SEQUENCES) * len(SEEDS)} runs",
            )
        )
    rows.sort(key=lambda row: -(row.auc or 0.0))
    return "Overall: mean over eight sequences, median over three seeds", rows


def experiment_by_sequence() -> tuple[str, list[Row]]:
    """Which tracker handles which difficulty."""
    rows: list[Row] = []
    names = tracker_names()
    for kind in SEQUENCES:
        scores = {}
        for name in names:
            auc, _, _, _ = median_run(name, kind)
            scores[name] = auc
        best = max(scores, key=lambda key: scores[key])
        worst = min(scores, key=lambda key: scores[key])
        rows.append(
            Row(
                kind,
                scores[best],
                note=(
                    f"best {best} {scores[best]:.2f}, "
                    f"worst {worst} {scores[worst]:.2f}"
                ),
            )
        )
    return "Hardest sequence for each tracker (success AUC)", rows


def experiment_matrix() -> tuple[str, list[Row]]:
    """The full tracker-by-sequence grid, one row per tracker."""
    rows: list[Row] = []
    for name in tracker_names():
        scores = []
        for kind in SEQUENCES:
            auc, _, _, _ = median_run(name, kind)
            scores.append(f"{kind[:4]} {auc:.2f}")
        rows.append(Row(name, note="  ".join(scores)))
    return "Success AUC by tracker and sequence", rows


def experiment_scale() -> tuple[str, list[Row]]:
    """Scale adaptation: where the success and precision columns diverge.

    A tracker that holds a fixed box while the target grows keeps its centre
    accurate and loses overlap, so the gap between the two columns measures
    scale handling directly.
    """
    rows: list[Row] = []
    for name in tracker_names():
        auc, precision, _, _ = median_run(name, "scale")
        spec = describe(name)
        rows.append(
            Row(
                name,
                auc,
                precision,
                note=(
                    f"{'adapts scale' if spec.adapts_scale else 'fixed scale'}; "
                    f"gap {precision - auc:+.2f}"
                ),
            )
        )
    rows.sort(key=lambda row: -(row.auc or 0.0))
    return "Scale sequence: overlap against centre accuracy", rows


def experiment_occlusion() -> tuple[str, list[Row]]:
    """Recovery after the target reappears, which is a different question."""
    rows: list[Row] = []
    for name in tracker_names(everything=True):
        sequence = synth.build_sequence("occlusion", frames=FRAMES, seed=0)
        result = run_tracker(name, sequence)
        recovery = {None: "never lost it", True: "recovered", False: "lost for good"}[
            result.recovered
        ]
        rows.append(
            Row(
                name,
                result.success_auc,
                result.precision_rate(),
                result.fps,
                recovery,
            )
        )
    rows.sort(key=lambda row: -(row.auc or 0.0))
    return "Occlusion: what happens after the target reappears", rows


def experiment_speed() -> tuple[str, list[Row]]:
    """Frame rate on identical work."""
    rows: list[Row] = []
    for name in tracker_names(everything=True):
        _, _, fps, _ = median_run(name, "smooth")
        spec = describe(name)
        rows.append(Row(name, fps=fps, note=spec.family))
    rows.sort(key=lambda row: -(row.fps or 0.0))
    return "Frame rate on the smooth sequence (640x480)", rows


def experiment_motion() -> tuple[str, list[Row]]:
    """How far the target can move between frames before each tracker loses it."""
    rows: list[Row] = []
    for name in tracker_names():
        limit = None
        for jump in (4, 8, 12, 16, 24, 32, 48):
            auc, _, _, _ = median_run(name, "fast", seeds=(0, 1), jump=float(jump))
            if auc < 0.3:
                break
            limit = jump
        rows.append(
            Row(
                name,
                note=(
                    f"up to {limit} px/frame" if limit else "lost even at 4 px/frame"
                ),
            )
        )
    return "Largest per-frame motion still tracked (AUC above 0.3)", rows


def experiment_noise() -> tuple[str, list[Row]]:
    rows: list[Row] = []
    for sigma in (0.0, 5.0, 15.0, 30.0):
        for name in tracker_names():
            auc, _, _, _ = median_run(name, "smooth", seeds=(0, 1), noise=sigma)
            rows.append(Row(f"sigma {sigma:g}, {name}", auc))
    return "Sensor noise on the smooth sequence", rows


def experiment_honesty() -> tuple[str, list[Row]]:
    """Does a tracker know when it has lost the target?

    A tracker that reports failure when it has genuinely lost the object is
    worth more to an application than one that silently returns a confident
    wrong box, because the first can be acted on.

    Measured over the frames where the track was **actually** lost: of those,
    how many did the tracker admit to? Plain agreement between the flag and
    reality does not work -- it is dominated by the frames where the tracker is
    on target and says so, which let a tracker that never reports failure score
    0.85 by simply being right most of the time.
    """
    rows: list[Row] = []
    for name in tracker_names(everything=True):
        admitted = []
        for kind in ("occlusion", "fast", "deformation"):
            sequence = synth.build_sequence(kind, frames=FRAMES, seed=0)
            value = run_tracker(name, sequence).honesty
            if value is not None:
                admitted.append(value)
        spec = describe(name)
        note = "claims to detect failure" if spec.detects_failure else "never reports failure"
        if not admitted:
            rows.append(Row(name, note=f"{note}; never lost the target"))
            continue
        rows.append(Row(name, float(np.mean(admitted)), note=note))
    rows.sort(key=lambda row: -(row.auc if row.auc is not None else -1.0))
    return "Of the frames where the track was lost, how many were admitted", rows


EXPERIMENTS: tuple[tuple[str, Callable[[], tuple[str, list[Row]]]], ...] = (
    ("overall", experiment_overall),
    ("matrix", experiment_matrix),
    ("sequences", experiment_by_sequence),
    ("scale", experiment_scale),
    ("occlusion", experiment_occlusion),
    ("motion", experiment_motion),
    ("speed", experiment_speed),
    ("noise", experiment_noise),
    ("honesty", experiment_honesty),
)


def render_table(title: str, rows: list[Row]) -> str:
    has_auc = any(row.auc is not None for row in rows)
    has_precision = any(row.precision is not None for row in rows)
    has_fps = any(row.fps is not None for row in rows)
    has_note = any(row.note for row in rows)
    columns = ["Setting"]
    if has_auc:
        columns.append("Success AUC")
    if has_precision:
        columns.append("Precision @20px")
    if has_fps:
        columns.append("FPS")
    if has_note:
        columns.append("Note")
    lines = [f"**{title}**", "", "| " + " | ".join(columns) + " |"]
    lines.append("|" + "|".join(["---"] + ["---:"] * (len(columns) - 1)) + "|")
    for row in rows:
        cells = [row.setting]
        if has_auc:
            cells.append("-" if row.auc is None else f"{row.auc:.3f}")
        if has_precision:
            cells.append("-" if row.precision is None else f"{row.precision:.2f}")
        if has_fps:
            cells.append("-" if row.fps is None else f"{row.fps:.0f}")
        if has_note:
            cells.append(row.note or "")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmark.py", description="Compare OpenCV's object trackers."
    )
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument(
        "--only", action="append", default=None,
        choices=[name for name, _ in EXPERIMENTS],
        help="run only these experiments; repeat for several",
    )
    args = parser.parse_args(argv)

    chosen = set(args.only) if args.only else {name for name, _ in EXPERIMENTS}
    blocks: list[str] = []
    data: dict[str, list[dict[str, object]]] = {}
    for name, run in EXPERIMENTS:
        if name not in chosen:
            continue
        print(f"running {name} ...", flush=True)
        try:
            title, rows = run()
        except TrackerError as exc:
            print(f"  skipped: {exc}", file=sys.stderr)
            continue
        blocks.append(render_table(title, rows))
        data[name] = [
            {
                "setting": row.setting,
                "success_auc": row.auc,
                "precision": row.precision,
                "fps": row.fps,
                "note": row.note,
            }
            for row in rows
        ]

    args.out.mkdir(parents=True, exist_ok=True)
    report = args.out / "benchmark.md"
    report.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    (args.out / "benchmark.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("\n" + "\n\n".join(blocks))
    print(f"\nWrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
