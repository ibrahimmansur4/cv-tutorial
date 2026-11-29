#!/usr/bin/env python3
"""Measure the stitcher against known geometry, and write the README tables.

```powershell
python scripts/benchmark.py --out results
python scripts/benchmark.py --out results --only detectors --only blending
```

Because the views are rendered from a known camera, the exact homography
between every pair is available, and an estimate can be scored by how far it
moves the image corners -- in pixels, which is the unit misalignment is visible
in.

Two different errors are reported, and they answer different questions:

- **corner error** compares the estimated homography with the true one. It
  measures the geometry.
- **overlap disagreement** compares the warped images with *each other*. It
  measures what you actually see, and it is the only one of the two that
  notices parallax, where the geometry can be fitted beautifully to one surface
  while everything at another depth ghosts.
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

from src import synth  # noqa: E402
from src.errors import StitchError  # noqa: E402
from src.features import build_detector, detect, is_binary  # noqa: E402
from src.features import Matcher as FeatureMatcher  # noqa: E402
from src.homography import corner_error, estimate  # noqa: E402
from src.blend import apply_gains, blend, compensate_gain  # noqa: E402
from src.homography import normalise  # noqa: E402
from src.stitch import (  # noqa: E402
    StitchConfig,
    fidelity,
    overlap_error,
    reference_panorama,
    stitch,
    warp_all,
)

COUNT = 4
SEEDS = (0, 1, 2, 3, 4)


def median_pair_error(
    config: StitchConfig, *, kind: str = "rotating", seeds=SEEDS, **kwargs
) -> tuple[float, int]:
    """Median corner error over several scenes.

    RANSAC samples at random and ORB's keypoints move with the texture, so one
    run of a parameter sweep reports the noise as readily as the parameter. Over
    five scenes the ordering stops jumping around between runs; single-run
    numbers in an earlier draft of this benchmark varied by a factor of three
    and implied a trend that was not there.
    """
    errors: list[float] = []
    inliers: list[int] = []
    for seed in seeds:
        views = synth.build_views(kind, count=COUNT, seed=seed, **kwargs)
        error, count, _ = pair_error(views, config)
        if np.isfinite(error):
            errors.append(error)
            inliers.append(count)
    if not errors:
        return float("nan"), 0
    return float(np.median(errors)), int(np.median(inliers))


@dataclass(frozen=True, slots=True)
class Row:
    setting: str
    corner: float | None = None
    overlap: float | None = None
    seam: float | None = None
    note: str = ""


def views_for(kind: str = "rotating", **kwargs):
    return synth.build_views(kind, count=COUNT, **kwargs)


def pair_error(views, config: StitchConfig, *, index: int = 0) -> tuple[float, int, float]:
    """Corner error, inlier count and match time for one pair of views."""
    detector = build_detector(config.detector, features=config.features)
    matcher = FeatureMatcher(
        binary=is_binary(detector),
        kind=config.matcher,
        ratio=config.ratio,
        cross_check=config.cross_check,
    )
    first = views.views[index].image
    second = views.views[index + 1].image
    start = time.perf_counter()
    pairs = matcher.match(detect(detector, first), detect(detector, second))
    fit = estimate(pairs, threshold=config.ransac_threshold, method=config.method)
    elapsed = time.perf_counter() - start
    if not fit.ok:
        return float("nan"), 0, elapsed
    error = corner_error(
        fit.matrix,
        views.true_homography(index, index + 1),
        first.shape[1],
        first.shape[0],
    )
    return error, fit.inlier_count, elapsed


def stitched(views, config: StitchConfig):
    """Stitch and return (corner error, overlap disagreement, seam strength)."""
    images = views.images()
    panorama = stitch(images, config)
    width, height = panorama.size
    errors = [
        corner_error(
            item.fit.matrix,
            views.true_homography(item.source, item.target),
            images[item.source].shape[1],
            images[item.source].shape[0],
        )
        for item in panorama.pairs
        if item.ok
    ]
    disagreement = overlap_error(
        [images[index] for index in panorama.used], panorama.homographies, width, height
    )
    return (
        float(np.mean(errors)) if errors else float("nan"),
        disagreement,
        panorama.seam,
        panorama,
    )


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------


def experiment_detectors() -> tuple[str, list[Row]]:
    """ORB against SIFT and the rest: accuracy, matches, and what it costs."""
    rows: list[Row] = []
    views = views_for()
    for name in ("orb", "sift", "akaze", "brisk"):
        config = StitchConfig(detector=name)
        try:
            error, inliers, elapsed = pair_error(views, config)
            corner, overlap, seam, _ = stitched(views, config)
        except StitchError as exc:
            rows.append(Row(name.upper(), note=f"failed: {exc}"))
            continue
        rows.append(
            Row(
                name.upper(),
                corner,
                overlap,
                seam,
                f"{inliers} inliers, {elapsed * 1000:.0f} ms/pair",
            )
        )
    return "Feature detector (rotating views)", rows


def experiment_matchers() -> tuple[str, list[Row]]:
    """Brute force against FLANN, for both descriptor kinds."""
    rows: list[Row] = []
    views = views_for()
    for detector in ("orb", "sift"):
        for matcher in ("bf", "flann"):
            config = StitchConfig(detector=detector, matcher=matcher)
            try:
                error, inliers, elapsed = pair_error(views, config)
            except StitchError as exc:
                rows.append(Row(f"{detector.upper()} + {matcher.upper()}", note=str(exc)))
                continue
            rows.append(
                Row(
                    f"{detector.upper()} + {matcher.upper()}",
                    error,
                    note=f"{inliers} inliers, {elapsed * 1000:.0f} ms/pair",
                )
            )
    return "Nearest-neighbour search", rows


def experiment_ratio() -> tuple[str, list[Row]]:
    rows: list[Row] = []
    for ratio in (0.5, 0.6, 0.7, 0.75, 0.85, 0.95, 1.0):
        error, inliers = median_pair_error(StitchConfig(detector="orb", ratio=ratio))
        rows.append(Row(f"{ratio:g}", error, note=f"{inliers} inliers"))
    return "Lowe ratio-test threshold, ORB (1.0 disables it)", rows


def experiment_ransac() -> tuple[str, list[Row]]:
    rows: list[Row] = []
    for threshold in (0.5, 1.0, 2.0, 3.0, 5.0, 10.0):
        error, inliers = median_pair_error(
            StitchConfig(detector="orb", ransac_threshold=threshold)
        )
        rows.append(Row(f"{threshold:g} px", error, note=f"{inliers} inliers"))
    return "RANSAC inlier band, ORB", rows


def experiment_estimators() -> tuple[str, list[Row]]:
    """Robust fitting against plain least squares."""
    rows: list[Row] = []
    views = views_for()
    for method, label in (
        ("none", "least squares (no RANSAC)"),
        ("ransac", "RANSAC"),
        ("lmeds", "LMedS"),
        ("magsac", "MAGSAC++"),
    ):
        config = StitchConfig(detector="orb", method=method)
        error, inliers = median_pair_error(config)
        _, _, elapsed = pair_error(views, config)
        rows.append(Row(label, error, note=f"{inliers} inliers, {elapsed * 1000:.0f} ms"))
    return "Robust estimator", rows


def experiment_outliers() -> tuple[str, list[Row]]:
    """What least squares does once some matches are wrong.

    Clean renders give almost no outliers, so the comparison above is unfair to
    RANSAC -- there is nothing for it to reject. Wrong matches are injected
    deliberately here, which is the situation robust fitting exists for.
    """
    rows: list[Row] = []
    views = views_for()
    detector = build_detector("orb", features=4000)
    matcher = FeatureMatcher(binary=True)
    first = views.views[0].image
    second = views.views[1].image
    pairs = matcher.match(detect(detector, first), detect(detector, second))
    truth = views.true_homography(0, 1)
    generator = np.random.default_rng(0)

    from src.features import Correspondences

    for fraction in (0.0, 0.1, 0.2, 0.4):
        count = len(pairs)
        spoiled = int(count * fraction)
        source = pairs.source.copy()
        target = pairs.target.copy()
        if spoiled:
            chosen = generator.choice(count, spoiled, replace=False)
            target[chosen] = generator.uniform(
                0, [second.shape[1], second.shape[0]], (spoiled, 2)
            ).astype(np.float32)
        polluted = Correspondences(source, target, pairs.distances)
        plain = estimate(polluted, method="none")
        robust = estimate(polluted, method="ransac")
        plain_error = (
            corner_error(plain.matrix, truth, first.shape[1], first.shape[0])
            if plain.ok
            else float("nan")
        )
        robust_error = (
            corner_error(robust.matrix, truth, first.shape[1], first.shape[0])
            if robust.ok
            else float("nan")
        )
        rows.append(
            Row(
                f"{fraction * 100:.0f}% wrong matches",
                robust_error,
                note=f"least squares {plain_error:,.1f} px",
            )
        )
    return "Injected outliers: RANSAC against least squares", rows


def _blend_with_shift(views, shift_px: float, mode: str, *, compensate: bool = True):
    """Blend a known-good stitch after nudging alternate images sideways.

    Injecting the misalignment, rather than hoping for one, is what makes the
    comparison controlled: the geometry is identical across blend modes and the
    only variable is how each one copes with images that do not quite agree.
    """
    images = views.images()
    base = stitch(images, StitchConfig(detector="sift"))
    truth = reference_panorama(views, base)
    width, height = base.size
    shifted = []
    for index, matrix in enumerate(base.homographies):
        nudge = np.eye(3)
        if index % 2 == 1:
            nudge[0, 2] = shift_px
            nudge[1, 2] = shift_px * 0.5
        shifted.append(normalise(nudge @ matrix))
    warped, masks = warp_all([images[i] for i in base.used], shifted, width, height)
    if compensate:
        warped = apply_gains(warped, compensate_gain(warped, masks))
    canvas = blend(warped, masks, mode=mode)
    mean_error, psnr = fidelity(canvas, truth)
    return mean_error, psnr, canvas, masks


def experiment_blending() -> tuple[str, list[Row]]:
    """How each blender copes as the images stop agreeing."""
    from src.blend import seam_strength

    rows: list[Row] = []
    views = views_for(exposure=0.3)
    for shift in (0.0, 1.0, 2.0, 4.0, 8.0):
        for mode in ("overwrite", "feather", "multiband"):
            mean_error, psnr, canvas, masks = _blend_with_shift(views, shift, mode)
            rows.append(
                Row(
                    f"{shift:g} px misalignment, {mode}",
                    overlap=mean_error,
                    seam=seam_strength(canvas, masks),
                    note=f"{psnr:.1f} dB",
                )
            )
    return "Blending against the true scene (lower error is better)", rows


def experiment_compensation() -> tuple[str, list[Row]]:
    """What exposure compensation is worth, measured against the true scene."""
    rows: list[Row] = []
    for exposure in (0.0, 0.2, 0.35, 0.5):
        views = views_for(exposure=exposure)
        for compensate in (True, False):
            mean_error, psnr, _, _ = _blend_with_shift(
                views, 0.0, "multiband", compensate=compensate
            )
            rows.append(
                Row(
                    f"exposure spread {exposure:g}, "
                    f"compensation {'on' if compensate else 'off'}",
                    overlap=mean_error,
                    note=f"{psnr:.1f} dB",
                )
            )
    return "Exposure compensation, measured against the true scene", rows


def experiment_reference() -> tuple[str, list[Row]]:
    """Which image to keep unwarped, over a long sweep.

    The failures here are the result, not an accident. A flat panorama is a
    perspective image, and a perspective image cannot show a wide angle: as the
    view approaches 90 degrees from the reference, its plane turns edge-on and
    its corners head for infinity. Composing a 60-degree sweep onto an end
    image puts the far view almost there, and the canvas blows up. Composing
    onto the middle halves the worst angle and it fits comfortably.

    This is why real panorama tools reproject onto a cylinder or a sphere
    before compositing a wide sweep, and why this one does not attempt 360.
    """
    rows: list[Row] = []
    views = synth.build_views("rotating", count=7, step_degrees=10.0)
    for reference, label in ((0, "first image"), (3, "middle image"), (6, "last image")):
        config = StitchConfig(detector="sift", reference=reference)
        try:
            corner, overlap, seam, panorama = stitched(views, config)
        except StitchError as exc:
            rows.append(Row(label, note=f"failed: {exc}"))
            continue
        rows.append(
            Row(label, corner, overlap, seam, f"canvas {panorama.size[0]}x{panorama.size[1]}")
        )
    return "Reference image for a seven-view sweep (60 degrees total)", rows


def experiment_scene_kind() -> tuple[str, list[Row]]:
    """Where a homography is exactly right, and where it cannot work."""
    rows: list[Row] = []
    for kind, label in (
        ("rotating", "camera rotating about its centre"),
        ("planar", "flat scene, camera moving"),
        ("parallax", "camera moving, two depths"),
    ):
        views = views_for(kind)
        config = StitchConfig(detector="sift")
        corner, overlap, seam, _ = stitched(views, config)
        rows.append(Row(label, corner, overlap, seam))
    return "When a homography describes the pair", rows


def experiment_viewpoint() -> tuple[str, list[Row]]:
    """How far apart the views can be before matching gives up."""
    rows: list[Row] = []
    for step in (4.0, 8.0, 12.0, 18.0, 25.0, 35.0):
        for detector in ("orb", "sift"):
            error, inliers = median_pair_error(
                StitchConfig(detector=detector), step_degrees=step
            )
            rows.append(
                Row(f"{step:g} deg, {detector.upper()}", error, note=f"{inliers} inliers")
            )
    return "Angle between neighbouring views", rows


def experiment_noise() -> tuple[str, list[Row]]:
    rows: list[Row] = []
    for sigma in (0.0, 5.0, 10.0, 20.0, 40.0):
        for detector in ("orb", "sift"):
            error, inliers = median_pair_error(
                StitchConfig(detector=detector), noise=sigma
            )
            rows.append(
                Row(f"sigma {sigma:g}, {detector.upper()}", error, note=f"{inliers} inliers")
            )
    return "Sensor noise", rows


def experiment_count() -> tuple[str, list[Row]]:
    """Does error accumulate along a longer sweep?"""
    rows: list[Row] = []
    for count in (2, 3, 5, 7, 9):
        views = synth.build_views("rotating", count=count, step_degrees=10.0)
        config = StitchConfig(detector="orb")
        try:
            corner, overlap, seam, panorama = stitched(views, config)
        except StitchError as exc:
            rows.append(Row(f"{count} images", note=f"failed: {exc}"))
            continue
        rows.append(
            Row(
                f"{count} images",
                corner,
                overlap,
                seam,
                f"canvas {panorama.size[0]}x{panorama.size[1]}",
            )
        )
    return "Sweep length", rows


EXPERIMENTS: tuple[tuple[str, Callable[[], tuple[str, list[Row]]]], ...] = (
    ("scenes", experiment_scene_kind),
    ("detectors", experiment_detectors),
    ("matchers", experiment_matchers),
    ("ratio", experiment_ratio),
    ("ransac", experiment_ransac),
    ("estimators", experiment_estimators),
    ("outliers", experiment_outliers),
    ("blending", experiment_blending),
    ("compensation", experiment_compensation),
    ("reference", experiment_reference),
    ("viewpoint", experiment_viewpoint),
    ("noise", experiment_noise),
    ("count", experiment_count),
)


def render_table(title: str, rows: list[Row]) -> str:
    has_corner = any(row.corner is not None for row in rows)
    has_overlap = any(row.overlap is not None for row in rows)
    has_seam = any(row.seam is not None for row in rows)
    has_note = any(row.note for row in rows)
    columns = ["Setting"]
    if has_corner:
        columns.append("Corner error")
    if has_overlap:
        columns.append("Overlap disagreement")
    if has_seam:
        columns.append("Seam")
    if has_note:
        columns.append("Note")
    lines = [f"**{title}**", "", "| " + " | ".join(columns) + " |"]
    lines.append("|" + "|".join(["---"] + ["---:"] * (len(columns) - 1)) + "|")

    def number(value: float | None, suffix: str = "") -> str:
        if value is None:
            return "-"
        if not np.isfinite(value):
            return "failed"
        return f"{value:.2f}{suffix}"

    for row in rows:
        cells = [row.setting]
        if has_corner:
            cells.append(number(row.corner, " px"))
        if has_overlap:
            cells.append(number(row.overlap))
        if has_seam:
            cells.append(number(row.seam))
        if has_note:
            cells.append(row.note or "")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmark.py", description="Measure stitching accuracy."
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
                "corner_error_px": None if row.corner is None or not np.isfinite(row.corner) else row.corner,
                "overlap_error": row.overlap,
                "seam": row.seam,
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
