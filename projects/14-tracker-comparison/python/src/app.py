"""CLI for the object-tracker benchmark."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence as SequenceType

import cv2
import numpy as np

from .chart import bar_chart, grid, line_chart, overlap_over_time
from .errors import ConfigurationError, MediaError, TrackerError
from .evaluate import (
    TrackResult,
    precision_curve,
    run_all,
    success_curve,
    summarise,
)
from .render import contact_sheet, write_comparison_video
from .synth import SEQUENCES, Sequence, build_sequence
from .trackers import ALL_NAMES, available, describe, resolve

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "results"
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
WINDOW_NAME = "Tracker comparison"


@dataclass(frozen=True, slots=True)
class AppConfig:
    video: Path | None
    synthetic: str
    frames: int
    noise: float
    seed: int
    trackers: list[str]
    roi: tuple[float, float, float, float] | None
    select_roi: bool
    output_dir: Path | None
    video_out: Path | None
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


def nonnegative_float(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be non-negative") from exc
    if not math.isfinite(result) or result < 0.0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return result


def parse_roi(value: str) -> tuple[float, float, float, float]:
    parts = value.replace(" ", "").split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--roi needs x,y,width,height")
    try:
        numbers = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--roi values must be numbers") from exc
    if numbers[2] <= 0 or numbers[3] <= 0:
        raise argparse.ArgumentTypeError("--roi width and height must be positive")
    return numbers  # type: ignore[return-value]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="track.py",
        description="Benchmark OpenCV's object trackers against known ground truth.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_argument_group("input")
    source.add_argument("--video", type=Path, default=None, help="track an object in a video file")
    source.add_argument(
        "--sequence", dest="synthetic", choices=sorted(SEQUENCES), default="smooth",
        help="rendered sequence to use when no video is given",
    )
    source.add_argument("--frames", type=positive_int, default=120, help="frames to render")
    source.add_argument("--noise", type=nonnegative_float, default=0.0, help="sensor noise")
    source.add_argument("--seed", type=int, default=0, help="scene seed")
    source.add_argument(
        "--roi", type=parse_roi, default=None, metavar="X,Y,W,H",
        help="initial box; required for --video unless --select is used",
    )
    source.add_argument(
        "--select", dest="select_roi", action="store_true",
        help="pick the initial box interactively on the first frame",
    )

    choice = parser.add_argument_group("trackers")
    choice.add_argument(
        "--tracker", action="append", default=None, metavar="NAME",
        help=f"repeat to choose several; one of {', '.join(ALL_NAMES)}, or 'all'",
    )
    choice.add_argument(
        "--list", action="store_true", help="list the trackers this build provides and exit"
    )

    output = parser.add_argument_group("output")
    output.add_argument(
        "--out", dest="output_dir", type=Path, default=DEFAULT_OUTPUT,
        help="directory for charts and figures",
    )
    output.add_argument(
        "--no-charts", dest="write_charts", action="store_false", help="write no figures"
    )
    output.add_argument(
        "--save-video", dest="video_out", type=Path, default=None,
        help="write a side-by-side comparison video (use .avi)",
    )
    output.add_argument("--results", type=Path, default=None, help="write a JSON report")
    output.add_argument("--show", dest="display", action="store_true", help="open a window")
    output.add_argument("--quiet", action="store_true", help="print less")
    return parser


def resolve_config(args: argparse.Namespace) -> AppConfig:
    video = Path(args.video).expanduser() if args.video else None
    if video is not None:
        if not video.exists():
            raise ConfigurationError(f"video not found: {video}")
        if args.roi is None and not args.select_roi:
            raise ConfigurationError(
                "tracking a video needs an initial box: pass --roi X,Y,W,H or --select"
            )
    names = resolve(args.tracker)
    usable = available()
    missing = [name for name in names if name not in usable]
    if missing:
        raise ConfigurationError(
            f"this OpenCV build does not provide {', '.join(missing)}. "
            f"Available: {', '.join(usable)}"
        )
    return AppConfig(
        video=video,
        synthetic=args.synthetic,
        frames=args.frames,
        noise=args.noise,
        seed=args.seed,
        trackers=names,
        roi=args.roi,
        select_roi=args.select_roi,
        output_dir=Path(args.output_dir).expanduser() if args.write_charts else None,
        video_out=Path(args.video_out).expanduser() if args.video_out else None,
        results=Path(args.results).expanduser() if args.results else None,
        display=args.display,
        quiet=args.quiet,
    )


def load_video(path: Path, limit: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise MediaError(f"could not open the video {path}")
    frames = []
    try:
        while len(frames) < limit:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            frames.append(frame)
    finally:
        capture.release()
    if len(frames) < 2:
        raise MediaError(f"{path} yielded {len(frames)} frame(s); at least two are needed")
    return frames


def load_sequence(config: AppConfig) -> tuple[Sequence, bool]:
    """Return the sequence and whether its boxes are real ground truth.

    A video supplies no truth, so its "boxes" are the initial box repeated and
    every accuracy number computed against them would be meaningless. The flag
    is what stops those numbers being printed.
    """
    if config.video is None:
        sequence = build_sequence(
            config.synthetic, frames=config.frames, seed=config.seed, noise=config.noise
        )
        return sequence, True

    frames = load_video(config.video, config.frames)
    box = config.roi
    if config.select_roi:
        box = tuple(
            float(value) for value in cv2.selectROI(WINDOW_NAME, frames[0], False, False)
        )
        cv2.destroyWindow(WINDOW_NAME)
        if box[2] <= 0 or box[3] <= 0:
            raise ConfigurationError("no box was selected")
    if box is None:
        raise ConfigurationError("an initial box is required")
    sequence = Sequence(
        frames=tuple(frames),
        boxes=tuple([box] * len(frames)),  # type: ignore[arg-type]
        visible=tuple([True] * len(frames)),
        name=config.video.stem,
    )
    return sequence, False


def _write(path: Path, image: np.ndarray) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image):
            raise MediaError(f"OpenCV refused to write {path}")
    except OSError as exc:
        raise MediaError(f"cannot write {path}: {exc}") from exc


def make_charts(
    sequence: Sequence, results: list[TrackResult], directory: Path
) -> list[Path]:
    """Success plot, precision plot, speed, and overlap over time."""
    written: list[Path] = []
    success = [(r.tracker, *success_curve(r)) for r in results]
    precision = [(r.tracker, *precision_curve(r)) for r in results]

    panels = {
        "success.png": line_chart(
            success,
            title=f"Success plot ({sequence.name})",
            x_label="overlap threshold (IoU)",
            y_label="success rate",
        ),
        "precision.png": line_chart(
            precision,
            title=f"Precision plot ({sequence.name})",
            x_label="centre error threshold (px)",
            y_label="precision",
            x_range=(0.0, 50.0),
            x_format="{:.0f}",
        ),
        "accuracy.png": bar_chart(
            [(r.tracker, r.success_auc) for r in results],
            title=f"Success AUC ({sequence.name})",
            x_label="area under the success plot",
            y_max=1.0,
        ),
        # Speed gets its own panel rather than a second axis on the accuracy
        # chart: they are different measures with different units, and a
        # dual-axis plot would let the scaling choose the story.
        "speed.png": bar_chart(
            [(r.tracker, r.fps) for r in results],
            title="Frame rate",
            x_label="frames per second (log scale)",
            value_format="{:.0f}",
            log_scale=True,
        ),
        "overlap.png": overlap_over_time(
            [(r.tracker, r.overlaps) for r in results],
            title=f"Overlap over time ({sequence.name})",
            hidden=~np.array(sequence.visible, dtype=bool),
        ),
    }
    for name, image in panels.items():
        path = directory / name
        _write(path, image)
        written.append(path)
    _write(
        directory / "summary.png",
        grid([panels["success.png"], panels["precision.png"],
              panels["accuracy.png"], panels["speed.png"]], columns=2),
    )
    written.append(directory / "summary.png")
    return written


def run(config: AppConfig) -> int:
    sequence, has_truth = load_sequence(config)
    initial = config.roi if config.video is not None else None
    results = run_all(config.trackers, sequence, initial=initial)

    if not config.quiet:
        print(f"\nSequence: {sequence.name}, {len(sequence)} frames at {sequence.size[0]}x{sequence.size[1]}")
        if has_truth:
            header = (
                f"{'tracker':<12}{'AUC':>7}{'succ@.5':>9}{'prec@20':>9}"
                f"{'fps':>8}{'fail':>7}{'recov':>7}"
            )
            print("\n" + header)
            print("-" * len(header))
            for result in sorted(results, key=lambda item: -item.success_auc):
                failure = "-" if result.failure_frame is None else str(result.failure_frame)
                recovery = {None: "-", True: "yes", False: "no"}[result.recovered]
                print(
                    f"{result.tracker:<12}{result.success_auc:>7.3f}"
                    f"{result.success_rate():>9.2f}{result.precision_rate():>9.2f}"
                    f"{result.fps:>8.0f}{failure:>7}{recovery:>7}"
                )
        else:
            print("\nNo ground truth for a video, so only speed is measured.\n")
            for result in results:
                print(f"  {result.tracker:<12}{result.fps:>8.0f} fps")

    report: dict[str, object] = {
        "sequence": sequence.name,
        "frames": len(sequence),
        "has_ground_truth": has_truth,
        "trackers": [
            {**result.as_dict(), "family": describe(result.tracker).family}
            for result in results
        ],
    }

    if config.output_dir is not None and has_truth:
        written = make_charts(sequence, results, config.output_dir)
        _write(config.output_dir / "frames.png", contact_sheet(sequence, results))
        if not config.quiet:
            print(f"\nWrote {len(written) + 1} figure(s) to {config.output_dir}")

    if config.video_out is not None:
        if config.video_out.suffix.lower() not in VIDEO_SUFFIXES:
            raise ConfigurationError(
                f"{config.video_out.name} is not a video filename; use .avi"
            )
        config.video_out.parent.mkdir(parents=True, exist_ok=True)
        count = write_comparison_video(config.video_out, sequence, results)
        if not config.quiet:
            print(f"Wrote {count} frames to {config.video_out}")

    if config.results is not None:
        config.results.parent.mkdir(parents=True, exist_ok=True)
        config.results.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not config.quiet:
            print(f"Wrote {config.results}")

    if config.display and has_truth:
        cv2.imshow(WINDOW_NAME, contact_sheet(sequence, results))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def main(argv: SequenceType[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list:
        print("Trackers available in this OpenCV build:\n")
        for name in available():
            spec = describe(name)
            scale = "scale-adaptive" if spec.adapts_scale else "fixed scale"
            print(f"  {name:<12}{spec.family:<20}{scale}")
            print(f"  {'':<12}{spec.note}")
        return 0
    try:
        return run(resolve_config(args))
    except TrackerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
