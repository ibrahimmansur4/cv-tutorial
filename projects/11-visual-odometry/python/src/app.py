"""CLI and frame loops for monocular visual odometry."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np

from .camera import Camera
from .errors import ConfigurationError, MediaError, OdometryError
from .odometry import OdometryConfig, StepResult, VisualOdometry
from .render import Viewport, draw_frame_overlay, draw_map, side_by_side
from .synth import PATHS, build_sequence
from .trajectory import align_positions, evaluate, save_evaluation

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = PROJECT_ROOT / "results"
WINDOW_NAME = "Visual Odometry"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

KEY_QUIT = {ord("q"), ord("Q"), 27}
KEY_PAUSE = {ord(" ")}
KEY_SAVE = {ord("s"), ord("S")}


@dataclass(frozen=True, slots=True)
class AppConfig:
    source: str  # "camera", "video", "images", "synthetic"
    camera_index: int
    path: Path | None
    synthetic_path: str
    synthetic_frames: int
    synthetic_noise: float
    synthetic_planar: bool
    seed: int
    resolution: tuple[int, int]
    fov: float
    calibration: Path | None
    odometry: OdometryConfig
    max_frames: int
    display: bool
    show_tracks: bool
    results_dir: Path | None
    save_video: Path | None
    quiet: bool


def parse_size(value: str) -> tuple[int, int]:
    pieces = value.lower().split("x")
    if len(pieces) != 2:
        raise argparse.ArgumentTypeError("value must use WIDTHxHEIGHT, for example 640x480")
    try:
        width, height = (int(piece.strip()) for piece in pieces)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("WIDTH and HEIGHT must be integers") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("WIDTH and HEIGHT must be positive")
    return width, height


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


class FpsMeter:
    """Frame rate over a sliding window."""

    def __init__(self, window: int = 30, clock=time.perf_counter) -> None:
        self._window = max(2, window)
        self._clock = clock
        self._times: list[float] = []

    def tick(self) -> float:
        self._times.append(self._clock())
        if len(self._times) > self._window:
            del self._times[0]
        return self.value

    @property
    def value(self) -> float:
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0.0 else 0.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="odometry.py",
        description="Monocular visual odometry from a webcam, a video, or a rendered sequence.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_argument_group("input")
    source.add_argument("--camera", type=nonnegative_int, default=0, help="camera index")
    source.add_argument("--video", type=Path, default=None, help="run on a video file")
    source.add_argument(
        "--images", type=Path, default=None, help="run on a directory of numbered frames"
    )
    source.add_argument(
        "--synthetic",
        choices=sorted(PATHS),
        default=None,
        help="render a sequence with known ground truth and run on that",
    )
    source.add_argument(
        "--frames", type=positive_int, default=60, help="frames to render for --synthetic"
    )
    source.add_argument(
        "--noise", type=nonnegative_float, default=0.0, help="sensor noise for --synthetic"
    )
    source.add_argument(
        "--planar",
        action="store_true",
        help="render only one wall, the degenerate planar scene",
    )
    source.add_argument("--seed", type=int, default=0, help="synthetic scene seed")
    source.add_argument(
        "--resolution", type=parse_size, default=(640, 480), metavar="WxH",
        help="camera resolution, and the size of rendered frames",
    )

    calibration = parser.add_argument_group("calibration")
    calibration.add_argument(
        "--calibration", type=Path, default=None, help="JSON file of camera intrinsics"
    )
    calibration.add_argument(
        "--fov", type=positive_float, default=60.0,
        help="horizontal field of view in degrees, used when there is no calibration",
    )

    tuning = parser.add_argument_group("odometry")
    tuning.add_argument(
        "--detector", choices=("orb", "sift", "akaze", "brisk"), default="orb", help="feature detector"
    )
    tuning.add_argument(
        "--features", type=positive_int, default=2000, help="feature budget per frame"
    )
    tuning.add_argument(
        "--ratio", type=unit_interval, default=0.75, help="Lowe ratio-test threshold"
    )
    tuning.add_argument(
        "--no-cross-check", dest="cross_check", action="store_false",
        help="skip the reverse matching pass",
    )
    tuning.add_argument(
        "--ransac-threshold", type=positive_float, default=1.0,
        help="RANSAC inlier band in pixels",
    )
    tuning.add_argument(
        "--min-parallax", type=nonnegative_float, default=0.5,
        help="pixels of parallax below which a step is treated as rotation only",
    )
    tuning.add_argument(
        "--min-inliers", type=positive_int, default=12,
        help="geometric inliers needed to accept a step",
    )
    tuning.add_argument(
        "--relative-scale", dest="relative_scale", action="store_true",
        help=(
            "recover each step's length relative to the last from triangulated "
            "points; off by default because it compounds scale drift"
        ),
    )
    tuning.add_argument(
        "--no-map", dest="map_points", action="store_false", help="skip triangulation"
    )

    output = parser.add_argument_group("output")
    output.add_argument(
        "--max-frames", type=nonnegative_int, default=0, help="stop after this many frames"
    )
    output.add_argument(
        "--results", type=Path, default=DEFAULT_RESULTS, help="directory for output files"
    )
    output.add_argument(
        "--no-results", dest="write_results", action="store_false", help="write no files"
    )
    output.add_argument(
        "--save-video", type=Path, default=None, help="write the annotated view to a video"
    )
    output.add_argument(
        "--no-display", dest="display", action="store_false", help="run without a window"
    )
    output.add_argument(
        "--no-tracks", dest="show_tracks", action="store_false",
        help="do not draw per-frame feature tracks",
    )
    output.add_argument("--quiet", action="store_true", help="print less")
    return parser


def resolve_config(args: argparse.Namespace) -> AppConfig:
    chosen = [
        name
        for name, value in (
            ("video", args.video),
            ("images", args.images),
            ("synthetic", args.synthetic),
        )
        if value is not None
    ]
    if len(chosen) > 1:
        raise ConfigurationError(
            f"pass only one of --video, --images, --synthetic (got {', '.join(chosen)})"
        )
    source = chosen[0] if chosen else "camera"

    path = None
    if source == "video":
        path = Path(args.video).expanduser()
        if not path.exists():
            raise ConfigurationError(f"video not found: {path}")
    elif source == "images":
        path = Path(args.images).expanduser()
        if not path.is_dir():
            raise ConfigurationError(f"not a directory: {path}")

    calibration = Path(args.calibration).expanduser() if args.calibration else None
    if calibration is not None and not calibration.exists():
        raise ConfigurationError(f"calibration not found: {calibration}")

    return AppConfig(
        source=source,
        camera_index=args.camera,
        path=path,
        synthetic_path=args.synthetic or "curved",
        synthetic_frames=args.frames,
        synthetic_noise=args.noise,
        synthetic_planar=args.planar,
        seed=args.seed,
        resolution=args.resolution,
        fov=args.fov,
        calibration=calibration,
        odometry=OdometryConfig(
            detector=args.detector,
            features=args.features,
            ratio=args.ratio,
            cross_check=args.cross_check,
            ransac_threshold=args.ransac_threshold,
            min_parallax=args.min_parallax,
            min_inliers=args.min_inliers,
            use_relative_scale=args.relative_scale,
            map_points=args.map_points,
        ),
        max_frames=args.max_frames,
        display=args.display,
        show_tracks=args.show_tracks,
        results_dir=Path(args.results).expanduser() if args.write_results else None,
        save_video=Path(args.save_video).expanduser() if args.save_video else None,
        quiet=args.quiet,
    )


def resolve_camera(config: AppConfig, width: int, height: int) -> Camera:
    """Intrinsics from a file if there is one, otherwise from the field of view."""
    if config.calibration is not None:
        camera = Camera.load(config.calibration)
        if (camera.width, camera.height) != (width, height):
            # Intrinsics are tied to the resolution they were measured at, so a
            # different frame size has to be scaled rather than used as-is.
            return camera.scaled(width / camera.width)
        return camera
    return Camera.from_fov(width, height, config.fov)


def frames_from_directory(folder: Path) -> list[Path]:
    files = sorted(
        item for item in folder.iterdir() if item.suffix.lower() in IMAGE_SUFFIXES
    )
    if not files:
        raise MediaError(f"no images found in {folder}")
    return files


def iter_frames(config: AppConfig) -> Iterator[tuple[np.ndarray, np.ndarray | None]]:
    """Yield (image, ground-truth pose or None) for each source in turn."""
    if config.source == "synthetic":
        width, height = config.resolution
        camera = resolve_camera(config, width, height)
        _, rendered = build_sequence(
            path=config.synthetic_path,
            frames=config.synthetic_frames,
            camera=camera,
            seed=config.seed,
            noise=config.synthetic_noise,
            planar=config.synthetic_planar,
        )
        for frame in rendered:
            yield frame.image, frame.pose
        return

    if config.source == "images":
        assert config.path is not None
        for file in frames_from_directory(config.path):
            image = cv2.imread(str(file), cv2.IMREAD_COLOR)
            if image is None:
                raise MediaError(f"could not read {file}")
            yield image, None
        return

    if config.source == "video":
        capture = cv2.VideoCapture(str(config.path))
        if not capture.isOpened():
            raise MediaError(f"could not open the video {config.path}")
    else:
        capture = cv2.VideoCapture(config.camera_index)
        if not capture.isOpened():
            raise MediaError(
                f"could not open camera {config.camera_index}. Another application "
                "may be using it, or try a different --camera index."
            )
        width, height = config.resolution
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    try:
        while True:
            ok, image = capture.read()
            if not ok or image is None:
                return
            yield image, None
    finally:
        capture.release()


def _for_plot(
    odometry: VisualOdometry, truth: list[np.ndarray], config: AppConfig
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Trajectory, map and truth in one frame, ready to draw.

    With ground truth available the estimate is put into its frame first, since
    a monocular estimate's own scale is arbitrary and plotting the two raw
    would show a mismatch that the error metrics explicitly do not count.
    """
    estimate = odometry.trajectory.positions
    points = odometry.map.as_array() if config.odometry.map_points else None
    if not truth:
        return estimate, points, None
    truth_points = np.array([pose[:3, 3] for pose in truth])
    aligned, moved, _ = align_positions(estimate, truth_points, points)
    return aligned, moved, truth_points


def _report(result: StepResult, quiet: bool) -> None:
    if quiet:
        return
    if not result.tracked:
        print(f"frame {result.index:4d}  LOST: {result.note}", flush=True)
    elif result.index % 10 == 0:
        print(
            f"frame {result.index:4d}  matches {result.matches:4d}  "
            f"inliers {result.inliers:4d}  scale {result.scale:6.3f}",
            flush=True,
        )


def run(config: AppConfig) -> int:
    """Run odometry over the configured source."""
    odometry: VisualOdometry | None = None
    truth: list[np.ndarray] = []
    writer: cv2.VideoWriter | None = None
    meter = FpsMeter()
    paused = False
    camera: Camera | None = None
    last_view: np.ndarray | None = None

    try:
        for image, pose in iter_frames(config):
            if config.max_frames and odometry is not None and odometry.frames >= config.max_frames:
                break
            if camera is None:
                height, width = image.shape[:2]
                camera = resolve_camera(config, width, height)
                odometry = VisualOdometry(camera, config.odometry)
                if not config.quiet:
                    print(
                        f"Camera: {width}x{height}, fx={camera.fx:.1f}, "
                        f"fov={camera.horizontal_fov:.1f} deg"
                    )
            assert odometry is not None

            meter.tick()
            result = odometry.process(image)
            if pose is not None:
                truth.append(pose)
            _report(result, config.quiet)

            if not config.display and config.save_video is None:
                continue

            overlay = draw_frame_overlay(
                image,
                result,
                fps=meter.value,
                total=config.synthetic_frames if config.source == "synthetic" else 0,
                show_tracks=config.show_tracks,
            )
            estimate, points, truth_points = _for_plot(odometry, truth, config)
            plot = draw_map(
                estimate,
                truth=truth_points,
                points=points,
                width=image.shape[0],
                height=image.shape[0],
                title=f"{odometry.trajectory.length:.2f} m travelled",
                lost=[item.index for item in odometry.results if not item.tracked],
            )
            view = side_by_side(overlay, plot)
            last_view = view

            if config.save_video is not None:
                if writer is None:
                    config.save_video.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(
                        str(config.save_video),
                        cv2.VideoWriter_fourcc(*"MJPG"),
                        20.0,
                        (view.shape[1], view.shape[0]),
                    )
                    if not writer.isOpened():
                        raise MediaError(f"could not open {config.save_video} for writing")
                writer.write(view)

            if config.display:
                cv2.imshow(WINDOW_NAME, view)
                key = cv2.waitKey(1) & 0xFF
                if key in KEY_QUIT:
                    break
                if key in KEY_PAUSE:
                    paused = not paused
                    while paused and config.display:
                        key = cv2.waitKey(50) & 0xFF
                        if key in KEY_PAUSE:
                            paused = False
                        elif key in KEY_QUIT:
                            paused = False
                            break
                elif key in KEY_SAVE and config.results_dir is not None:
                    config.results_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(config.results_dir / f"frame-{result.index:05d}.png"), view)
    finally:
        if writer is not None:
            writer.release()
        if config.display:
            cv2.destroyAllWindows()

    if odometry is None or odometry.frames == 0:
        raise MediaError("no frames were read")

    return _finish(config, odometry, truth, last_view)


def _finish(
    config: AppConfig,
    odometry: VisualOdometry,
    truth: list[np.ndarray],
    last_view: np.ndarray | None,
) -> int:
    summary = odometry.summary()
    print("\n--- odometry ---")
    print(
        f"frames {summary['frames']}, tracked {summary['tracked']}, "
        f"lost {summary['lost']}"
    )
    print(
        f"median matches {summary['median_matches']:.0f}, "
        f"median inliers {summary['median_inliers']:.0f}"
    )
    print(f"map points {summary['map_points']}, path length {summary['path_length']:.2f}")

    evaluation = None
    if len(truth) >= 2:
        evaluation = evaluate(odometry.trajectory.poses, truth)
        print("\n--- accuracy against ground truth ---")
        print(evaluation.describe())
    elif config.source in {"camera", "video", "images"}:
        print(
            "\nNo ground truth for this source, so the trajectory is up to an "
            "unknown scale. Use --synthetic to get a measurable error."
        )

    if config.results_dir is not None:
        config.results_dir.mkdir(parents=True, exist_ok=True)
        odometry.trajectory.save(config.results_dir / "trajectory.txt")
        estimate, points, truth_points = _for_plot(odometry, truth, config)
        plot = draw_map(
            estimate,
            truth=truth_points,
            points=points,
            width=900,
            height=900,
            title=(
                "trajectory, aligned to ground truth"
                if truth_points is not None
                else "estimated trajectory (arbitrary scale)"
            ),
            lost=[item.index for item in odometry.results if not item.tracked],
        )
        cv2.imwrite(str(config.results_dir / "trajectory.png"), plot)
        if odometry.map.as_array().size:
            np.savetxt(
                config.results_dir / "map.xyz", odometry.map.as_array(), fmt="%.5f"
            )
        (config.results_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        if evaluation is not None:
            save_evaluation(config.results_dir / "evaluation.json", evaluation)
        if last_view is not None:
            cv2.imwrite(str(config.results_dir / "last-view.png"), last_view)
        print(f"\nWrote results to {config.results_dir}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(resolve_config(args))
    except OdometryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
