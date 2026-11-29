#!/usr/bin/env python3
"""Measure the pipeline against ground truth, and write the README tables.

```powershell
python scripts/benchmark.py --out results
python scripts/benchmark.py --out results --only detectors --only baseline
```

Every number the README quotes comes from here. Because the sequences are
rendered, each run has an exact pose for every frame, so accuracy is a measured
quantity rather than an impression of the plot.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python"))

from src.camera import Camera  # noqa: E402
from src.features import Matcher, build_detector, detect, is_binary  # noqa: E402
from src.odometry import OdometryConfig, run_sequence  # noqa: E402
from src.pose import homography_support  # noqa: E402
from src.synth import build_sequence  # noqa: E402
from src.trajectory import evaluate  # noqa: E402

RESOLUTION = (640, 480)
FOV = 60.0
FRAMES = 50


@dataclass(frozen=True, slots=True)
class Row:
    setting: str
    drift: float | None = None
    rotation: float | None = None
    tracked: str = ""
    note: str = ""


def camera_for(fov: float = FOV) -> Camera:
    return Camera.from_fov(RESOLUTION[0], RESOLUTION[1], fov)


def run_once(
    *,
    path: str = "curved",
    frames: int = FRAMES,
    noise: float = 0.0,
    planar: bool = False,
    seed: int = 0,
    config: OdometryConfig | None = None,
    camera: Camera | None = None,
    estimate_camera: Camera | None = None,
    **path_kwargs: float,
):
    """Render a sequence and run odometry on it.

    `estimate_camera` lets the pipeline be given *different* intrinsics from the
    ones the scene was rendered with, which is how the calibration-error
    experiment works.
    """
    camera = camera or camera_for()
    _, rendered = build_sequence(
        path=path,
        frames=frames,
        camera=camera,
        seed=seed,
        noise=noise,
        planar=planar,
        **path_kwargs,
    )
    odometry = run_sequence(
        [frame.image for frame in rendered], estimate_camera or camera, config
    )
    truth = [frame.pose for frame in rendered]
    evaluation = evaluate(odometry.trajectory.poses, truth)
    return odometry, evaluation, rendered


def summarise(odometry, evaluation) -> tuple[float, float, str]:
    summary = odometry.summary()
    tracked = f"{int(summary['tracked'])}/{int(summary['frames'])}"
    return evaluation.drift_percent, evaluation.rpe_rotation, tracked


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------


def experiment_paths() -> tuple[str, list[Row]]:
    """Accuracy on each camera path, including the two degenerate ones."""
    rows: list[Row] = []
    for path, note in (
        ("straight", "forward only"),
        ("curved", "forward, swaying, turning"),
        ("orbit", "arc around a point"),
        ("rotation", "spin on the spot: no baseline"),
    ):
        odometry, evaluation, _ = run_once(path=path)
        drift, rotation, tracked = summarise(odometry, evaluation)
        if path == "rotation":
            # The camera does not move, so "drift as a fraction of distance
            # travelled" divides by zero and means nothing.
            rows.append(Row(path, None, rotation, tracked, f"{note}; no distance to drift over"))
        else:
            rows.append(Row(path, drift, rotation, tracked, note))
    return "Accuracy by camera path", rows


def experiment_planar() -> tuple[str, list[Row]]:
    """The planar degeneracy, measured rather than asserted."""
    rows: list[Row] = []
    for planar, label in ((False, "corridor (five planes)"), (True, "one flat wall")):
        odometry, evaluation, _ = run_once(planar=planar, frames=30)
        drift, rotation, tracked = summarise(odometry, evaluation)
        rows.append(Row(label, drift, rotation, tracked))
    return "Planar scene degeneracy, same camera path", rows


def experiment_homography_support() -> tuple[str, list[Row]]:
    """Can the homography test tell a plane from a corridor? Not reliably."""
    rows: list[Row] = []
    camera = camera_for()
    for label, planar, path in (
        ("corridor, curved path", False, "curved"),
        ("corridor, straight path", False, "straight"),
        ("one flat wall, curved path", True, "curved"),
    ):
        _, frames = build_sequence(path=path, frames=14, camera=camera, planar=planar)
        detector = build_detector("orb", features=2000)
        matcher = Matcher(binary=is_binary(detector))
        values = []
        previous = detect(detector, frames[0].image)
        for frame in frames[1:]:
            current = detect(detector, frame.image)
            matches = matcher.match(previous, current)
            if len(matches) >= 8:
                values.append(homography_support(matches))
            previous = current
        array = np.array(values)
        rows.append(
            Row(
                label,
                note=f"median {np.median(array):.2f}, range {array.min():.2f}-{array.max():.2f}",
            )
        )
    return "Homography support: how planar does the scene look?", rows


def experiment_baseline() -> tuple[str, list[Row]]:
    """How far the camera should move between frames.

    Both ends hurt. Too small a step leaves no parallax to triangulate from;
    too large a one loses the feature matches that make the step measurable.
    """
    rows: list[Row] = []
    for step in (0.03, 0.06, 0.12, 0.25, 0.5, 1.0):
        odometry, evaluation, _ = run_once(path="straight", step=step)
        drift, rotation, tracked = summarise(odometry, evaluation)
        rows.append(
            Row(
                f"{step:g} m/frame",
                drift,
                rotation,
                tracked,
                f"median {odometry.summary()['median_matches']:.0f} matches",
            )
        )
    return "Baseline between frames", rows


def experiment_detectors() -> tuple[str, list[Row]]:
    """ORB against SIFT and AKAZE: accuracy, and what it costs."""
    rows: list[Row] = []
    for name in ("orb", "sift", "akaze", "brisk"):
        config = OdometryConfig(detector=name, features=2000)
        start = time.perf_counter()
        odometry, evaluation, rendered = run_once(config=config)
        elapsed = (time.perf_counter() - start) / len(rendered)
        drift, rotation, tracked = summarise(odometry, evaluation)
        rows.append(
            Row(
                name.upper(),
                drift,
                rotation,
                tracked,
                f"{elapsed * 1000:.0f} ms/frame, "
                f"{odometry.summary()['median_matches']:.0f} matches",
            )
        )
    return "Feature detector", rows


def experiment_ratio() -> tuple[str, list[Row]]:
    """The ratio test: how strict is worth being?"""
    rows: list[Row] = []
    for ratio in (0.6, 0.7, 0.75, 0.8, 0.9, 1.0):
        config = OdometryConfig(ratio=ratio)
        odometry, evaluation, _ = run_once(config=config)
        drift, rotation, tracked = summarise(odometry, evaluation)
        rows.append(
            Row(
                f"{ratio:g}",
                drift,
                rotation,
                tracked,
                f"median {odometry.summary()['median_matches']:.0f} matches",
            )
        )
    return "Lowe ratio-test threshold (1.0 disables it)", rows


def experiment_cross_check() -> tuple[str, list[Row]]:
    rows: list[Row] = []
    for cross_check in (True, False):
        config = OdometryConfig(cross_check=cross_check)
        odometry, evaluation, _ = run_once(config=config)
        drift, rotation, tracked = summarise(odometry, evaluation)
        rows.append(
            Row(
                "on" if cross_check else "off",
                drift,
                rotation,
                tracked,
                f"median {odometry.summary()['median_matches']:.0f} matches",
            )
        )
    return "Cross-check (match both ways)", rows


def experiment_relative_scale() -> tuple[str, list[Row]]:
    """Does recovering relative scale actually help?

    On a constant-speed path it should barely matter, because every step really
    is the same length. On a path where the speed changes it should matter a
    great deal, which is what the second pair of rows tests.
    """
    rows: list[Row] = []
    for label, kwargs in (
        ("constant speed (straight)", {"path": "straight"}),
        ("speed x10 (accelerating)", {"path": "accelerating"}),
    ):
        for enabled in (True, False):
            config = OdometryConfig(use_relative_scale=enabled)
            odometry, evaluation, _ = run_once(config=config, **kwargs)  # type: ignore[arg-type]
            drift, rotation, tracked = summarise(odometry, evaluation)
            rows.append(
                Row(
                    f"{label}, scale {'on' if enabled else 'off'}",
                    drift,
                    rotation,
                    tracked,
                )
            )
    return "Relative-scale recovery", rows


def experiment_noise() -> tuple[str, list[Row]]:
    rows: list[Row] = []
    for sigma in (0.0, 2.0, 5.0, 10.0, 20.0, 40.0):
        odometry, evaluation, _ = run_once(noise=sigma)
        drift, rotation, tracked = summarise(odometry, evaluation)
        rows.append(
            Row(
                f"sigma {sigma:g}",
                drift,
                rotation,
                tracked,
                f"median {odometry.summary()['median_matches']:.0f} matches",
            )
        )
    return "Sensor noise", rows


def experiment_calibration() -> tuple[str, list[Row]]:
    """What a wrong focal length costs.

    This is the experiment that matters for a webcam, where the intrinsics are
    a guess from an assumed field of view. The scene is rendered with a 60
    degree camera and the pipeline is told something else.
    """
    rows: list[Row] = []
    truth_camera = camera_for(60.0)
    for assumed in (40.0, 50.0, 55.0, 60.0, 65.0, 75.0, 90.0):
        odometry, evaluation, _ = run_once(
            camera=truth_camera, estimate_camera=camera_for(assumed)
        )
        drift, rotation, tracked = summarise(odometry, evaluation)
        error = 100.0 * (camera_for(assumed).fx - truth_camera.fx) / truth_camera.fx
        rows.append(
            Row(f"{assumed:g} deg assumed", drift, rotation, tracked, f"fx off by {error:+.0f}%")
        )
    return "Wrong field of view (scene really is 60 degrees)", rows


def experiment_drift_growth() -> tuple[str, list[Row]]:
    """Does error grow with distance, as odometry theory says it must?

    Measured on the curved path, not the straight one. Driving straight at a
    constant speed is the one case where integrating unit-length steps is
    exactly right, so there is almost nothing to accumulate and the numbers
    say more about the test than about odometry. Turning makes each step's
    rotation error feed into the direction of every step after it, which is
    the accumulation the question is about.
    """
    rows: list[Row] = []
    # `turns` scales with the frame count so every sequence sways with the same
    # spatial wavelength. Leaving it fixed would stretch the same shape over
    # more frames, changing the geometry being compared instead of the distance.
    for frames in (10, 20, 40, 80, 160):
        odometry, evaluation, _ = run_once(
            path="curved", frames=frames, turns=frames / 40.0
        )
        drift, rotation, tracked = summarise(odometry, evaluation)
        rows.append(
            Row(
                f"{frames} frames",
                drift,
                rotation,
                tracked,
                f"{evaluation.truth_length:.1f} m travelled, "
                f"ATE {evaluation.ate_rmse:.3f} m",
            )
        )
    return "Drift against sequence length", rows


def experiment_features() -> tuple[str, list[Row]]:
    rows: list[Row] = []
    for budget in (300, 600, 1000, 2000, 4000):
        config = OdometryConfig(features=budget)
        start = time.perf_counter()
        odometry, evaluation, rendered = run_once(config=config)
        elapsed = (time.perf_counter() - start) / len(rendered)
        drift, rotation, tracked = summarise(odometry, evaluation)
        rows.append(
            Row(f"{budget}", drift, rotation, tracked, f"{elapsed * 1000:.0f} ms/frame")
        )
    return "Feature budget per frame", rows


EXPERIMENTS: tuple[tuple[str, Callable[[], tuple[str, list[Row]]]], ...] = (
    ("paths", experiment_paths),
    ("planar", experiment_planar),
    ("homography", experiment_homography_support),
    ("baseline", experiment_baseline),
    ("detectors", experiment_detectors),
    ("ratio", experiment_ratio),
    ("cross_check", experiment_cross_check),
    ("relative_scale", experiment_relative_scale),
    ("noise", experiment_noise),
    ("calibration", experiment_calibration),
    ("drift", experiment_drift_growth),
    ("features", experiment_features),
)


def render_table(title: str, rows: list[Row]) -> str:
    has_drift = any(row.drift is not None for row in rows)
    has_rotation = any(row.rotation is not None for row in rows)
    has_tracked = any(row.tracked for row in rows)
    has_note = any(row.note for row in rows)
    columns = ["Setting"]
    if has_drift:
        columns.append("Drift")
    if has_rotation:
        columns.append("Rot err/frame")
    if has_tracked:
        columns.append("Tracked")
    if has_note:
        columns.append("Note")
    lines = [f"**{title}**", "", "| " + " | ".join(columns) + " |"]
    lines.append("|" + "|".join(["---"] + ["---:"] * (len(columns) - 1)) + "|")
    for row in rows:
        cells = [row.setting]
        if has_drift:
            cells.append("-" if row.drift is None else f"{row.drift:.2f}%")
        if has_rotation:
            cells.append("-" if row.rotation is None else f"{row.rotation:.3f} deg")
        if has_tracked:
            cells.append(row.tracked or "")
        if has_note:
            cells.append(row.note or "")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmark.py", description="Measure visual-odometry accuracy."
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
                "drift_percent": row.drift,
                "rotation_error_deg": row.rotation,
                "tracked": row.tracked,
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
