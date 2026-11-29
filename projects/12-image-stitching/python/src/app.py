"""CLI for the panorama stitcher."""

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

from .blend import MODES
from .errors import ConfigurationError, MediaError, StitchError
from .features import DETECTORS, MATCHERS, build_detector, detect, draw_correspondences, is_binary
from .features import Matcher as FeatureMatcher
from .homography import corner_error, estimate
from .stitch import Panorama, StitchConfig, overlap_error, stitch
from .synth import SCENES, build_views

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "assets" / "output" / "panorama.jpg"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
WINDOW_NAME = "Panorama"


@dataclass(frozen=True, slots=True)
class AppConfig:
    paths: list[Path]
    directory: Path | None
    synthetic: str | None
    synthetic_count: int
    synthetic_noise: float
    synthetic_exposure: float
    seed: int
    stitch: StitchConfig
    output: Path | None
    matches_output: Path | None
    results: Path | None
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


def unit_interval(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be between 0 and 1") from exc
    if not math.isfinite(result) or not 0.0 < result <= 1.0:
        raise argparse.ArgumentTypeError("value must be above 0 and at most 1")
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
        prog="stitch.py",
        description="Stitch overlapping photographs into a panorama.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_argument_group("input")
    source.add_argument("images", nargs="*", type=Path, help="images in sweep order")
    source.add_argument(
        "--dir", dest="directory", type=Path, default=None,
        help="stitch every image in this directory, in name order",
    )
    source.add_argument(
        "--synthetic", choices=sorted(SCENES), default=None,
        help="render overlapping views with known geometry and stitch those",
    )
    source.add_argument(
        "--count", type=positive_int, default=4, help="views to render for --synthetic"
    )
    source.add_argument(
        "--noise", type=nonnegative_float, default=0.0, help="sensor noise for --synthetic"
    )
    source.add_argument(
        "--exposure", type=nonnegative_float, default=0.0,
        help="brightness variation between rendered views",
    )
    source.add_argument("--seed", type=int, default=0, help="synthetic scene seed")

    tuning = parser.add_argument_group("matching")
    tuning.add_argument(
        "--detector", choices=DETECTORS, default="sift", help="feature detector"
    )
    tuning.add_argument(
        "--matcher", choices=MATCHERS, default="bf", help="nearest-neighbour search"
    )
    tuning.add_argument(
        "--features", type=positive_int, default=4000, help="feature budget per image"
    )
    tuning.add_argument(
        "--ratio", type=unit_interval, default=0.75, help="Lowe ratio-test threshold"
    )
    tuning.add_argument(
        "--no-cross-check", dest="cross_check", action="store_false",
        help="skip the reverse matching pass",
    )
    tuning.add_argument(
        "--ransac-threshold", type=positive_float, default=3.0,
        help="RANSAC inlier band in pixels",
    )
    tuning.add_argument(
        "--method", choices=("ransac", "lmeds", "magsac", "none"), default="ransac",
        help="robust estimator for the homography",
    )

    output = parser.add_argument_group("composition")
    output.add_argument(
        "--blend", dest="blend_mode", choices=MODES, default="multiband",
        help="how to join the warped images",
    )
    output.add_argument(
        "--feather", type=nonnegative_int, default=60, help="feather width in pixels"
    )
    output.add_argument(
        "--levels", type=positive_int, default=5, help="multi-band pyramid levels"
    )
    output.add_argument(
        "--no-compensate", dest="compensate", action="store_false",
        help="skip exposure compensation",
    )
    output.add_argument(
        "--reference", type=nonnegative_int, default=None,
        help="index of the image to keep unwarped (default: the middle one)",
    )
    output.add_argument(
        "--max-dimension", type=nonnegative_int, default=0,
        help="shrink inputs so their longest side is at most this, 0 to keep size",
    )
    output.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="where to write")
    output.add_argument(
        "--save-matches", type=Path, default=None,
        help="also write a side-by-side match figure for the first pair",
    )
    output.add_argument(
        "--results", type=Path, default=None, help="write a JSON report here"
    )
    output.add_argument(
        "--show", dest="display", action="store_true", help="open a window"
    )
    output.add_argument("--quiet", action="store_true", help="print less")
    return parser


def collect_paths(args: argparse.Namespace) -> list[Path]:
    if args.directory is not None:
        folder = Path(args.directory).expanduser()
        if not folder.is_dir():
            raise ConfigurationError(f"not a directory: {folder}")
        found = sorted(
            item for item in folder.iterdir() if item.suffix.lower() in IMAGE_SUFFIXES
        )
        if len(found) < 2:
            raise ConfigurationError(f"found {len(found)} image(s) in {folder}; need at least two")
        return found
    paths = [Path(item).expanduser() for item in args.images]
    for path in paths:
        if not path.exists():
            raise ConfigurationError(f"image not found: {path}")
    return paths


def resolve_config(args: argparse.Namespace) -> AppConfig:
    sources = sum(
        1 for value in (args.images, args.directory, args.synthetic) if value
    )
    if sources == 0:
        raise ConfigurationError(
            "nothing to stitch: give image paths, --dir, or --synthetic"
        )
    if sources > 1:
        raise ConfigurationError("give only one of image paths, --dir or --synthetic")

    paths = [] if args.synthetic else collect_paths(args)
    if not args.synthetic and len(paths) < 2:
        raise ConfigurationError(f"stitching needs at least two images, got {len(paths)}")

    return AppConfig(
        paths=paths,
        directory=Path(args.directory).expanduser() if args.directory else None,
        synthetic=args.synthetic,
        synthetic_count=args.count,
        synthetic_noise=args.noise,
        synthetic_exposure=args.exposure,
        seed=args.seed,
        stitch=StitchConfig(
            detector=args.detector,
            matcher=args.matcher,
            features=args.features,
            ratio=args.ratio,
            cross_check=args.cross_check,
            ransac_threshold=args.ransac_threshold,
            method=args.method,
            blend_mode=args.blend_mode,
            feather=args.feather,
            levels=args.levels,
            compensate=args.compensate,
            reference=args.reference,
            max_dimension=args.max_dimension,
        ),
        output=Path(args.out).expanduser() if args.out else None,
        matches_output=Path(args.save_matches).expanduser() if args.save_matches else None,
        results=Path(args.results).expanduser() if args.results else None,
        display=args.display,
        quiet=args.quiet,
    )


def load_images(config: AppConfig):
    """Return the images to stitch, and the rendered view set if there is one."""
    if config.synthetic:
        views = build_views(
            config.synthetic,
            count=config.synthetic_count,
            seed=config.seed,
            noise=config.synthetic_noise,
            exposure=config.synthetic_exposure,
        )
        return views.images(), views
    images = []
    for path in config.paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise MediaError(
                f"could not read {path}; the file may be corrupt or in an "
                "unsupported format"
            )
        images.append(image)
    return images, None


def _write(path: Path, image: np.ndarray) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image):
            raise MediaError(f"OpenCV refused to write {path}")
    except OSError as exc:
        raise MediaError(f"cannot write {path}: {exc}") from exc


def _save_matches(config: AppConfig, images: list[np.ndarray], path: Path) -> None:
    """Draw the first pair's matches, inliers separated from the rest."""
    detector = build_detector(config.stitch.detector, features=config.stitch.features)
    matcher = FeatureMatcher(
        binary=is_binary(detector),
        kind=config.stitch.matcher,
        ratio=config.stitch.ratio,
        cross_check=config.stitch.cross_check,
    )
    pairs = matcher.match(detect(detector, images[0]), detect(detector, images[1]))
    fit = estimate(pairs, threshold=config.stitch.ransac_threshold, method=config.stitch.method)
    figure = draw_correspondences(
        images[0], images[1], pairs, inliers=fit.inliers if fit.ok else None
    )
    _write(path, figure)


def _report(config: AppConfig, panorama: Panorama, views, images, elapsed: float) -> dict:
    report: dict[str, object] = {
        "images": len(images),
        "used": panorama.used,
        "skipped": panorama.skipped,
        "reference": panorama.reference,
        "panorama": list(panorama.size),
        "seam_strength": round(panorama.seam, 4),
        "gains": [round(gain, 4) for gain in panorama.gains],
        "seconds": round(elapsed, 3),
        "detector": config.stitch.detector,
        "blend": config.stitch.blend_mode,
    }
    inliers = [item.fit.inlier_count for item in panorama.pairs if item.ok]
    if inliers:
        report["median_inliers"] = float(np.median(inliers))
    residuals = [item.fit.residual for item in panorama.pairs if item.ok]
    if residuals:
        report["median_residual_px"] = round(float(np.median(residuals)), 4)

    width, height = panorama.size
    report["overlap_error"] = round(
        overlap_error(
            [images[index] for index in panorama.used], panorama.homographies, width, height
        ),
        4,
    )

    if views is not None and len(panorama.used) >= 2:
        # Rendered views come with the exact homography, so the estimate can be
        # scored in pixels rather than judged by eye.
        errors = []
        for item in panorama.pairs:
            if not item.ok:
                continue
            image = images[item.source]
            errors.append(
                corner_error(
                    item.fit.matrix,
                    views.true_homography(item.source, item.target),
                    image.shape[1],
                    image.shape[0],
                )
            )
        if errors:
            report["corner_error_px"] = round(float(np.mean(errors)), 4)
            report["corner_error_max_px"] = round(float(np.max(errors)), 4)
    return report


def run(config: AppConfig) -> int:
    images, views = load_images(config)
    start = time.perf_counter()
    panorama = stitch(images, config.stitch)
    elapsed = time.perf_counter() - start
    report = _report(config, panorama, views, images, elapsed)

    if not config.quiet:
        print(f"\nStitched {len(panorama.used)} of {len(images)} image(s) "
              f"in {elapsed:.2f} s")
        if panorama.skipped:
            print(
                f"Skipped image(s) {panorama.skipped}: they could not be related "
                "to the rest of the sweep."
            )
        print(f"Panorama: {panorama.size[0]}x{panorama.size[1]} px")
        if "median_inliers" in report:
            print(
                f"Median {report['median_inliers']:.0f} inliers per pair, "
                f"residual {report.get('median_residual_px', 0):.2f} px"
            )
        print(f"Seam strength {panorama.seam:.2f} (1.00 is invisible)")
        print(f"Overlap disagreement {report['overlap_error']:.2f} grey levels")
        if "corner_error_px" in report:
            print(
                f"Corner error against truth: {report['corner_error_px']:.2f} px "
                f"mean, {report['corner_error_max_px']:.2f} px worst"
            )

    if config.output is not None:
        _write(config.output, panorama.image)
        if not config.quiet:
            print(f"\nWrote {config.output}")
    if config.matches_output is not None and len(images) >= 2:
        _save_matches(config, images, config.matches_output)
        if not config.quiet:
            print(f"Wrote {config.matches_output}")
    if config.results is not None:
        config.results.parent.mkdir(parents=True, exist_ok=True)
        config.results.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not config.quiet:
            print(f"Wrote {config.results}")

    if config.display:
        preview = panorama.image
        if preview.shape[1] > 1600:
            scale = 1600 / preview.shape[1]
            preview = cv2.resize(preview, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imshow(WINDOW_NAME, preview)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(resolve_config(args))
    except StitchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
