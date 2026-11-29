#!/usr/bin/env python3
"""Measure the stereo matchers against known disparity, and write the tables.

```powershell
python scripts/benchmark.py --out results
python scripts/benchmark.py --out results --only algorithms --only resolution
```

Every number in the README comes from here. Because the pairs are rendered, the
true disparity of every pixel is known and so is which pixels are occluded, so
the scores separate "the algorithm got it wrong" from "the answer was not in
the images".

**Two columns, always.** A stereo matcher can fail by giving a wrong answer or
by giving none, and these trade against each other directly. Density without
error rewards guessing; error without density rewards silence.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python"))

from src import synth  # noqa: E402
from src.errors import StereoError  # noqa: E402
from src.matchers import MatcherConfig, compute, compute_filtered, left_right_check  # noqa: E402
from src.metrics import (  # noqa: E402
    depth_error_by_distance,
    region_scores,
    score_depth,
    score_disparity,
)
from src.rig import StereoRig  # noqa: E402

RIG = StereoRig.from_fov(640, 480, 60.0, 0.12)
BM_BLOCK = 15
SGBM_BLOCK = 7


@dataclass(frozen=True, slots=True)
class Row:
    setting: str
    density: float | None = None
    bad: float | None = None
    error: float | None = None
    note: str = ""


def scene_for(kind: str = "staircase", **kwargs):
    return synth.build_scene(kind, rig=RIG, **kwargs)


def run_matcher(scene, config: MatcherConfig, *, filtered: bool = False, check: bool = False):
    start = time.perf_counter()
    if filtered:
        disparity, _ = compute_filtered(scene.left, scene.right, config)
    elif check:
        disparity = left_right_check(scene.left, scene.right, config)
    else:
        disparity = compute(scene.left, scene.right, config)
    elapsed = time.perf_counter() - start
    score = score_disparity(disparity, scene.disparity, occluded=scene.occluded)
    depth = score_depth(disparity, scene.disparity, scene.rig, occluded=scene.occluded)
    return disparity, score, depth, elapsed


def config_for(algorithm: str, **kwargs) -> MatcherConfig:
    block = BM_BLOCK if algorithm == "bm" else SGBM_BLOCK
    return MatcherConfig(algorithm=algorithm, block_size=kwargs.pop("block_size", block), **kwargs)


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------


def experiment_algorithms() -> tuple[str, list[Row]]:
    """Block matching against semi-global matching, over every scene."""
    rows: list[Row] = []
    for kind in ("staircase", "occlusion", "slanted", "textureless"):
        scene = scene_for(kind)
        for algorithm in ("bm", "sgbm"):
            _, score, depth, elapsed = run_matcher(scene, config_for(algorithm))
            rows.append(
                Row(
                    f"{kind}, {algorithm.upper()}",
                    score.density * 100,
                    score.bad_2,
                    depth.relative,
                    f"{elapsed * 1000:.0f} ms",
                )
            )
    return "Algorithm, by scene (bad = disparity off by more than 2 px)", rows


def experiment_surfaces() -> tuple[str, list[Row]]:
    """Which kinds of surface each matcher can and cannot handle.

    The table that explains the averages. Whole-frame scores hide the fact that
    the two algorithms agree almost everywhere and differ enormously on the
    patches where there is nothing to match.
    """
    rows: list[Row] = []
    scene = scene_for("textureless")
    for algorithm in ("bm", "sgbm"):
        disparity, _, _, _ = run_matcher(scene, config_for(algorithm))
        for name, (density, bad) in region_scores(disparity, scene).items():
            rows.append(Row(f"{name}, {algorithm.upper()}", density * 100, bad))
    return "Surface type (one scene, four surfaces at the same depth)", rows


def experiment_block_size() -> tuple[str, list[Row]]:
    """The window size, which is the central trade-off of block matching."""
    rows: list[Row] = []
    scene = scene_for("slanted")
    for algorithm, sizes in (("bm", (5, 9, 15, 21, 31)), ("sgbm", (3, 5, 7, 11, 15))):
        for size in sizes:
            _, score, _, elapsed = run_matcher(scene, config_for(algorithm, block_size=size))
            rows.append(
                Row(
                    f"{algorithm.upper()}, block {size}",
                    score.density * 100,
                    score.bad_2,
                    note=f"{elapsed * 1000:.0f} ms",
                )
            )
    return "Matching window size (on a slanted scene)", rows


def experiment_disparity_range() -> tuple[str, list[Row]]:
    """What the search range costs, and what it cannot reach.

    The range sets a hard near limit: anything whose disparity exceeds it is
    simply not searched for, and disappears from the depth map.
    """
    rows: list[Row] = []
    scene = scene_for("occlusion")
    for count in (32, 48, 64, 96, 128, 192):
        _, score, _, elapsed = run_matcher(scene, config_for("sgbm", num_disparities=count))
        rows.append(
            Row(
                f"{count} px",
                score.density * 100,
                score.bad_2,
                note=f"reaches {RIG.min_depth(count):.2f} m, {elapsed * 1000:.0f} ms",
            )
        )
    return "Disparity search range (nearest object is at 0.90 m)", rows


def experiment_depth_accuracy() -> tuple[str, list[Row]]:
    """Depth error against distance: the reciprocal relation, measured."""
    rows: list[Row] = []
    scene = scene_for("staircase")
    disparity, _, _, _ = run_matcher(scene, config_for("sgbm"))
    for centre, error, relative, count in depth_error_by_distance(
        disparity, scene.disparity, scene.rig, occluded=scene.occluded
    ):
        predicted = scene.rig.depth_resolution(centre)
        rows.append(
            Row(
                f"{centre:.1f} m",
                error=error * 1000,
                note=(
                    f"{relative:.1f}% relative, "
                    f"{predicted * 1000:.0f} mm predicted per px, {count} px"
                ),
            )
        )
    return "Depth error against distance (median, millimetres)", rows


def experiment_baseline() -> tuple[str, list[Row]]:
    """A longer baseline buys depth precision, and costs occlusion."""
    rows: list[Row] = []
    for baseline in (0.04, 0.08, 0.12, 0.20, 0.30):
        rig = StereoRig.from_fov(640, 480, 60.0, baseline)
        scene = synth.build_scene("staircase", rig=rig)
        config = config_for("sgbm", num_disparities=_range_for(scene))
        disparity = compute(scene.left, scene.right, config)
        score = score_disparity(disparity, scene.disparity, occluded=scene.occluded)
        depth = score_depth(disparity, scene.disparity, rig, occluded=scene.occluded)
        rows.append(
            Row(
                f"{baseline * 100:.0f} cm",
                score.density * 100,
                score.bad_2,
                depth.relative,
                f"{rig.depth_resolution(2.0) * 1000:.0f} mm/px at 2 m, "
                f"{scene.occluded.mean() * 100:.1f}% occluded",
            )
        )
    return "Baseline between the cameras", rows


def _range_for(scene) -> int:
    """A search range wide enough for the scene, rounded up to a multiple of 16."""
    _, high = scene.disparity_range()
    needed = int(np.ceil((high + 8) / 16.0) * 16)
    return max(16, min(512, needed))


def experiment_noise() -> tuple[str, list[Row]]:
    rows: list[Row] = []
    for sigma in (0.0, 2.0, 5.0, 10.0, 20.0):
        scene = scene_for("staircase", noise=sigma)
        for algorithm in ("bm", "sgbm"):
            _, score, _, _ = run_matcher(scene, config_for(algorithm))
            rows.append(
                Row(f"sigma {sigma:g}, {algorithm.upper()}", score.density * 100, score.bad_2)
            )
    return "Sensor noise", rows


def experiment_exposure() -> tuple[str, list[Row]]:
    """Cameras that disagree about brightness, and the pre-filter that fixes it."""
    rows: list[Row] = []
    for gain in (1.0, 1.15, 1.3, 1.6, 2.0):
        scene = scene_for("staircase", exposure=gain)
        for algorithm in ("bm", "sgbm"):
            _, score, _, _ = run_matcher(scene, config_for(algorithm))
            rows.append(
                Row(
                    f"right camera x{gain:g}, {algorithm.upper()}",
                    score.density * 100,
                    score.bad_2,
                )
            )
    return "Brightness mismatch between the cameras", rows


def experiment_postprocessing() -> tuple[str, list[Row]]:
    """Consistency checking and WLS filtering: what each one trades away."""
    rows: list[Row] = []
    scene = scene_for("occlusion")
    config = config_for("sgbm")
    for label_text, kwargs in (
        ("raw", {}),
        ("left-right consistency", {"check": True}),
        ("WLS filter", {"filtered": True}),
    ):
        try:
            disparity, score, depth, elapsed = run_matcher(scene, config, **kwargs)  # type: ignore[arg-type]
        except StereoError as exc:
            rows.append(Row(label_text, note=f"unavailable: {exc}"))
            continue
        rows.append(
            Row(
                label_text,
                score.density * 100,
                score.bad_2,
                depth.relative,
                f"{elapsed * 1000:.0f} ms, bad incl. occlusions {score.bad_2_all:.1f}%",
            )
        )
    return "Post-processing", rows


def experiment_uniqueness() -> tuple[str, list[Row]]:
    """The uniqueness ratio: how much better the best match must be."""
    rows: list[Row] = []
    scene = scene_for("textureless")
    for ratio in (0, 5, 10, 15, 25):
        _, score, _, _ = run_matcher(scene, config_for("sgbm", uniqueness=ratio))
        rows.append(Row(f"{ratio}%", score.density * 100, score.bad_2))
    return "Uniqueness ratio (on a scene with ambiguous patches)", rows


def experiment_sgbm_modes() -> tuple[str, list[Row]]:
    rows: list[Row] = []
    scene = scene_for("slanted")
    for mode in ("sgbm", "sgbm3way", "hh", "hh4"):
        _, score, _, elapsed = run_matcher(scene, config_for("sgbm", mode=mode))
        rows.append(
            Row(mode, score.density * 100, score.bad_2, note=f"{elapsed * 1000:.0f} ms")
        )
    return "SGBM path-aggregation mode", rows


def experiment_resolution() -> tuple[str, list[Row]]:
    """Image size: more pixels means finer disparity and more time."""
    rows: list[Row] = []
    for width, height in ((320, 240), (480, 360), (640, 480), (960, 720)):
        rig = StereoRig.from_fov(width, height, 60.0, 0.12)
        scene = synth.build_scene("staircase", rig=rig)
        config = config_for("sgbm", num_disparities=_range_for(scene))
        start = time.perf_counter()
        disparity = compute(scene.left, scene.right, config)
        elapsed = time.perf_counter() - start
        score = score_disparity(disparity, scene.disparity, occluded=scene.occluded)
        depth = score_depth(disparity, scene.disparity, rig, occluded=scene.occluded)
        rows.append(
            Row(
                f"{width}x{height}",
                score.density * 100,
                score.bad_2,
                depth.relative,
                f"{elapsed * 1000:.0f} ms, {rig.depth_resolution(2.0) * 1000:.0f} mm/px at 2 m",
            )
        )
    return "Image resolution", rows


EXPERIMENTS: tuple[tuple[str, Callable[[], tuple[str, list[Row]]]], ...] = (
    ("algorithms", experiment_algorithms),
    ("surfaces", experiment_surfaces),
    ("block", experiment_block_size),
    ("range", experiment_disparity_range),
    ("depth", experiment_depth_accuracy),
    ("baseline", experiment_baseline),
    ("resolution", experiment_resolution),
    ("noise", experiment_noise),
    ("exposure", experiment_exposure),
    ("postprocessing", experiment_postprocessing),
    ("uniqueness", experiment_uniqueness),
    ("modes", experiment_sgbm_modes),
)


def render_table(title: str, rows: list[Row]) -> str:
    has_density = any(row.density is not None for row in rows)
    has_bad = any(row.bad is not None for row in rows)
    has_error = any(row.error is not None for row in rows)
    has_note = any(row.note for row in rows)
    columns = ["Setting"]
    if has_density:
        columns.append("Density")
    if has_bad:
        columns.append("Bad > 2 px")
    if has_error:
        columns.append("Depth error")
    if has_note:
        columns.append("Note")
    lines = [f"**{title}**", "", "| " + " | ".join(columns) + " |"]
    lines.append("|" + "|".join(["---"] + ["---:"] * (len(columns) - 1)) + "|")
    for row in rows:
        cells = [row.setting]
        if has_density:
            cells.append("-" if row.density is None else f"{row.density:.1f}%")
        if has_bad:
            cells.append("-" if row.bad is None else f"{row.bad:.1f}%")
        if has_error:
            cells.append(
                "-" if row.error is None or not np.isfinite(row.error) else f"{row.error:.1f}"
            )
        if has_note:
            cells.append(row.note or "")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmark.py", description="Measure stereo matching accuracy."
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
        title, rows = run()
        blocks.append(render_table(title, rows))
        data[name] = [
            {
                "setting": row.setting,
                "density_percent": row.density,
                "bad_2_percent": row.bad,
                "depth_error": row.error,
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
