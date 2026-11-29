"""CLI for stereo depth estimation."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .colorize import (
    COLORMAPS,
    colorize_depth,
    colorize_disparity,
    error_map,
    grid,
    label,
    scale_bar,
)
from .errors import ConfigurationError, MediaError, StereoError
from .matchers import ALGORITHMS, MatcherConfig, compute, compute_filtered, left_right_check
from .metrics import depth_error_by_distance, region_scores, score_depth, score_disparity
from .rig import StereoRig, point_cloud, write_ply
from .synth import SCENES, build_scene

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "assets" / "output"
WINDOW_NAME = "Stereo Depth"


@dataclass(frozen=True, slots=True)
class AppConfig:
    left: Path | None
    right: Path | None
    synthetic: str | None
    seed: int
    noise: float
    exposure: float
    rig_path: Path | None
    baseline: float
    fov: float
    matcher: MatcherConfig
    filtered: bool
    consistency: bool
    colormap: str
    output_dir: Path | None
    results: Path | None
    ply: Path | None
    display: bool
    quiet: bool


def positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive integer") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return result


def nonnegative_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a non-negative integer") from exc
    if result < 0:
        raise argparse.ArgumentTypeError("value must be a non-negative integer")
    return result


def positive_float(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive number") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise argparse.ArgumentTypeError("value must be a positive number")
    return result


def nonnegative_float(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be non-negative") from exc
    if not math.isfinite(result) or result < 0.0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="depth.py",
        description="Estimate disparity and depth from a rectified stereo pair.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_argument_group("input")
    source.add_argument("--left", type=Path, default=None, help="left image of the pair")
    source.add_argument("--right", type=Path, default=None, help="right image of the pair")
    source.add_argument(
        "--synthetic", choices=sorted(SCENES), default=None,
        help="render a pair with known disparity and use that",
    )
    source.add_argument("--seed", type=int, default=0, help="synthetic scene seed")
    source.add_argument(
        "--noise", type=nonnegative_float, default=0.0, help="sensor noise for --synthetic"
    )
    source.add_argument(
        "--exposure", type=positive_float, default=1.0,
        help="brightness ratio between the cameras for --synthetic",
    )

    geometry = parser.add_argument_group("geometry")
    geometry.add_argument("--rig", type=Path, default=None, help="JSON file of rig parameters")
    geometry.add_argument(
        "--baseline", type=positive_float, default=0.12,
        help="distance between the cameras, in metres",
    )
    geometry.add_argument(
        "--fov", type=positive_float, default=60.0,
        help="horizontal field of view in degrees, when there is no rig file",
    )

    tuning = parser.add_argument_group("matching")
    tuning.add_argument(
        "--algorithm", choices=ALGORITHMS, default="sgbm", help="stereo matcher"
    )
    tuning.add_argument(
        "--num-disparities", type=positive_int, default=96,
        help="disparity search range; must be a multiple of 16",
    )
    tuning.add_argument(
        "--min-disparity", type=nonnegative_int, default=0, help="smallest disparity searched"
    )
    tuning.add_argument("--block-size", type=positive_int, default=7, help="matching window, odd")
    tuning.add_argument(
        "--uniqueness", type=nonnegative_int, default=10,
        help="percent by which the best match must beat the second best",
    )
    tuning.add_argument(
        "--speckle-window", type=nonnegative_int, default=100,
        help="largest blob of inconsistent disparity to remove, 0 to disable",
    )
    tuning.add_argument(
        "--speckle-range", type=nonnegative_int, default=2, help="disparity variation within a blob"
    )
    tuning.add_argument(
        "--mode", choices=("sgbm", "hh", "sgbm3way", "hh4"), default="sgbm",
        help="SGBM path-aggregation variant",
    )
    tuning.add_argument(
        "--filter", dest="filtered", action="store_true",
        help="apply the WLS edge-preserving filter and fill holes",
    )
    tuning.add_argument(
        "--consistency", action="store_true",
        help="match both ways and discard pixels that disagree",
    )

    output = parser.add_argument_group("output")
    output.add_argument(
        "--out", dest="output_dir", type=Path, default=DEFAULT_OUTPUT,
        help="directory for the image output",
    )
    output.add_argument(
        "--no-images", dest="write_images", action="store_false", help="write no images"
    )
    output.add_argument("--results", type=Path, default=None, help="write a JSON report here")
    output.add_argument("--ply", type=Path, default=None, help="write a point cloud here")
    output.add_argument(
        "--colormap", choices=sorted(COLORMAPS), default="turbo", help="false-colour map"
    )
    output.add_argument("--show", dest="display", action="store_true", help="open a window")
    output.add_argument("--quiet", action="store_true", help="print less")
    return parser


def resolve_config(args: argparse.Namespace) -> AppConfig:
    has_pair = args.left is not None or args.right is not None
    if has_pair and args.synthetic:
        raise ConfigurationError("give either --left/--right or --synthetic, not both")
    if not has_pair and not args.synthetic:
        raise ConfigurationError(
            "nothing to match: give --left and --right, or --synthetic"
        )
    left = right = None
    if has_pair:
        if args.left is None or args.right is None:
            raise ConfigurationError("a stereo pair needs both --left and --right")
        left = Path(args.left).expanduser()
        right = Path(args.right).expanduser()
        for path in (left, right):
            if not path.exists():
                raise ConfigurationError(f"image not found: {path}")

    rig_path = Path(args.rig).expanduser() if args.rig else None
    if rig_path is not None and not rig_path.exists():
        raise ConfigurationError(f"rig file not found: {rig_path}")

    return AppConfig(
        left=left,
        right=right,
        synthetic=args.synthetic,
        seed=args.seed,
        noise=args.noise,
        exposure=args.exposure,
        rig_path=rig_path,
        baseline=args.baseline,
        fov=args.fov,
        matcher=MatcherConfig(
            algorithm=args.algorithm,
            min_disparity=args.min_disparity,
            num_disparities=args.num_disparities,
            block_size=args.block_size,
            uniqueness=args.uniqueness,
            speckle_window=args.speckle_window,
            speckle_range=args.speckle_range,
            mode=args.mode,
        ),
        filtered=args.filtered,
        consistency=args.consistency,
        colormap=args.colormap,
        output_dir=Path(args.output_dir).expanduser() if args.write_images else None,
        results=Path(args.results).expanduser() if args.results else None,
        ply=Path(args.ply).expanduser() if args.ply else None,
        display=args.display,
        quiet=args.quiet,
    )


def load_pair(config: AppConfig):
    """Return (left, right, rig, scene-or-None)."""
    if config.synthetic:
        rig = (
            StereoRig.load(config.rig_path)
            if config.rig_path
            else StereoRig.from_fov(640, 480, config.fov, config.baseline)
        )
        scene = build_scene(
            config.synthetic,
            rig=rig,
            seed=config.seed,
            noise=config.noise,
            exposure=config.exposure,
        )
        return scene.left, scene.right, rig, scene

    left = cv2.imread(str(config.left), cv2.IMREAD_COLOR)
    right = cv2.imread(str(config.right), cv2.IMREAD_COLOR)
    for image, path in ((left, config.left), (right, config.right)):
        if image is None:
            raise MediaError(f"could not read {path}; it may be corrupt or unsupported")
    if left.shape[:2] != right.shape[:2]:
        raise MediaError(
            f"the images differ in size ({left.shape[:2]} and {right.shape[:2]}). "
            "A stereo pair must be rectified to a common size first."
        )
    height, width = left.shape[:2]
    if config.rig_path:
        rig = StereoRig.load(config.rig_path)
        if (rig.width, rig.height) != (width, height):
            raise ConfigurationError(
                f"the rig describes {rig.width}x{rig.height} images but these are "
                f"{width}x{height}"
            )
    else:
        rig = StereoRig.from_fov(width, height, config.fov, config.baseline)
    return left, right, rig, None


def _write(path: Path, image: np.ndarray) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image):
            raise MediaError(f"OpenCV refused to write {path}")
    except OSError as exc:
        raise MediaError(f"cannot write {path}: {exc}") from exc


def run(config: AppConfig) -> int:
    left, right, rig, scene = load_pair(config)

    start = time.perf_counter()
    if config.filtered:
        disparity, raw = compute_filtered(left, right, config.matcher)
    elif config.consistency:
        disparity = left_right_check(left, right, config.matcher)
        raw = disparity
    else:
        disparity = compute(left, right, config.matcher)
        raw = disparity
    elapsed = time.perf_counter() - start

    depth = rig.depth_from_disparity(disparity)
    answered = disparity > 0.0
    coverage = float(answered.mean())

    report: dict[str, object] = {
        "algorithm": config.matcher.algorithm,
        "num_disparities": config.matcher.num_disparities,
        "block_size": config.matcher.block_size,
        "filtered": config.filtered,
        "consistency": config.consistency,
        "seconds": round(elapsed, 4),
        "coverage": round(coverage, 4),
        "rig": rig.as_dict(),
        "min_measurable_depth_m": round(rig.min_depth(config.matcher.num_disparities), 3),
        "depth_resolution_at_1m_mm": round(rig.depth_resolution(1.0) * 1000, 2),
        "depth_resolution_at_5m_mm": round(rig.depth_resolution(5.0) * 1000, 1),
    }

    if not config.quiet:
        print(f"\nRig: f={rig.focal:.1f} px, baseline={rig.baseline:.3f} m, "
              f"f*B={rig.focal_times_baseline:.2f}")
        print(
            f"Search range {config.matcher.min_disparity}..{config.matcher.num_disparities} px "
            f"covers {rig.min_depth(config.matcher.num_disparities):.2f} m to "
            f"{rig.max_depth():.1f} m"
        )
        print(
            f"Depth resolution: {rig.depth_resolution(1.0) * 1000:.1f} mm/px at 1 m, "
            f"{rig.depth_resolution(5.0) * 1000:.0f} mm/px at 5 m"
        )
        print(f"\n{config.matcher.algorithm.upper()} in {elapsed * 1000:.0f} ms, "
              f"{coverage * 100:.1f}% of pixels matched")
        if answered.any():
            print(
                f"Disparity {disparity[answered].min():.1f}..{disparity[answered].max():.1f} px, "
                f"depth {depth[answered].min():.2f}..{depth[answered].max():.2f} m"
            )

    if scene is not None:
        score = score_disparity(disparity, scene.disparity, occluded=scene.occluded)
        depth_score = score_depth(disparity, scene.disparity, rig, occluded=scene.occluded)
        report["disparity"] = score.as_dict()
        report["depth"] = depth_score.as_dict()
        report["regions"] = {
            name: {"density": round(density, 4), "bad_2_percent": round(bad, 2)}
            for name, (density, bad) in region_scores(disparity, scene).items()
        }
        report["by_distance"] = [
            {
                "depth_m": round(centre, 2),
                "median_error_m": round(error, 4),
                "relative_percent": round(relative, 2),
                "pixels": count,
            }
            for centre, error, relative, count in depth_error_by_distance(
                disparity, scene.disparity, rig, occluded=scene.occluded
            )
        ]
        if not config.quiet:
            print("\n--- against ground truth ---")
            print(score.describe())
            print(
                f"depth error {depth_score.median:.3f} m median, "
                f"{depth_score.relative:.1f}% relative"
            )
            if score.bad_2_all > score.bad_2:
                print(
                    f"(counting occluded pixels too, bad>2px would be "
                    f"{score.bad_2_all:.1f}% instead of {score.bad_2:.1f}%)"
                )
            regions = report["regions"]
            if regions:
                print("\nBy surface:")
                for name, values in regions.items():  # type: ignore[union-attr]
                    print(
                        f"  {name:<28} density {values['density'] * 100:5.1f}%  "
                        f"bad>2px {values['bad_2_percent']:5.1f}%"
                    )

    if config.output_dir is not None:
        directory = config.output_dir
        low = float(disparity[answered].min()) if answered.any() else 0.0
        high = float(disparity[answered].max()) if answered.any() else 1.0
        disparity_view = scale_bar(
            label(colorize_disparity(disparity, colormap=config.colormap), "disparity"),
            low, high, " px", colormap=config.colormap,
        )
        depth_view = label(colorize_depth(depth, colormap=config.colormap), "depth")
        _write(directory / "left.png", left)
        _write(directory / "right.png", right)
        _write(directory / "disparity.png", disparity_view)
        _write(directory / "depth.png", depth_view)
        panels = [label(left, "left"), label(right, "right"), disparity_view, depth_view]
        if scene is not None:
            panels.append(
                label(colorize_disparity(scene.disparity, low=low, high=high), "true disparity")
            )
            panels.append(label(error_map(disparity, scene.disparity), "error (dark = correct)"))
        _write(directory / "summary.png", grid(panels, columns=2))
        if not config.quiet:
            print(f"\nWrote images to {directory}")

    if config.ply is not None:
        points, valid = point_cloud(disparity, rig)
        written = write_ply(config.ply, points, left, valid)
        if not config.quiet:
            print(f"Wrote {written} points to {config.ply}")

    if config.results is not None:
        config.results.parent.mkdir(parents=True, exist_ok=True)
        config.results.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not config.quiet:
            print(f"Wrote {config.results}")

    if config.display:
        panels = [label(left, "left"), colorize_disparity(disparity, colormap=config.colormap)]
        cv2.imshow(WINDOW_NAME, np.hstack(panels))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(resolve_config(args))
    except StereoError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
