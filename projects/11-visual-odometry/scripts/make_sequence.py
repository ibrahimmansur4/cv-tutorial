#!/usr/bin/env python3
"""Render a camera sequence with known poses, and save it to disk.

```powershell
python scripts/make_sequence.py --path curved --frames 60 --out assets/input/curved
python scripts/make_sequence.py --path straight --noise 6 --out assets/input/noisy
python scripts/make_sequence.py --path rotation --frames 40 --out assets/input/spin
```

Writes numbered PNGs, the camera intrinsics, and the ground-truth poses, so the
sequence can be replayed through `--images` and scored afterwards.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python"))

from src.camera import Camera  # noqa: E402
from src.errors import OdometryError  # noqa: E402
from src.synth import PATHS, build_sequence  # noqa: E402
from src.trajectory import quaternion_from_matrix  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="make_sequence.py",
        description="Render a synthetic sequence with ground-truth camera poses.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--path", choices=sorted(PATHS), default="curved",
                        help="camera path through the scene")
    parser.add_argument("--frames", type=int, default=60, help="number of frames")
    parser.add_argument("--resolution", default="640x480", metavar="WxH",
                        help="frame size")
    parser.add_argument("--fov", type=float, default=60.0,
                        help="horizontal field of view in degrees")
    parser.add_argument("--noise", type=float, default=0.0, help="sensor noise sigma")
    parser.add_argument("--seed", type=int, default=0, help="scene seed")
    parser.add_argument("--planar", action="store_true",
                        help="render only the back wall, the degenerate planar scene")
    parser.add_argument("--out", type=Path, required=True, help="directory to write into")
    return parser


def parse_size(value: str) -> tuple[int, int]:
    pieces = value.lower().split("x")
    if len(pieces) != 2:
        raise OdometryError("--resolution must look like 640x480")
    try:
        width, height = (int(piece) for piece in pieces)
    except ValueError as exc:
        raise OdometryError("--resolution must look like 640x480") from exc
    if width < 64 or height < 64:
        raise OdometryError("--resolution must be at least 64x64")
    return width, height


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.frames < 2:
            raise OdometryError("a sequence needs at least two frames")
        width, height = parse_size(args.resolution)
        camera = Camera.from_fov(width, height, args.fov)
        _, frames = build_sequence(
            path=args.path,
            frames=args.frames,
            camera=camera,
            seed=args.seed,
            noise=args.noise,
            planar=args.planar,
        )
        args.out.mkdir(parents=True, exist_ok=True)
        for frame in frames:
            name = args.out / f"frame-{frame.index:05d}.png"
            if not cv2.imwrite(str(name), frame.image):
                raise OdometryError(f"OpenCV refused to write {name}")
        camera.save(args.out / "camera.json")

        lines = []
        for frame in frames:
            x, y, z = frame.pose[:3, 3]
            qx, qy, qz, qw = quaternion_from_matrix(frame.pose[:3, :3])
            lines.append(
                f"{frame.index} {x:.6f} {y:.6f} {z:.6f} "
                f"{qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}"
            )
        (args.out / "truth.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (args.out / "sequence.json").write_text(
            json.dumps(
                {
                    "path": args.path,
                    "frames": args.frames,
                    "noise": args.noise,
                    "planar": args.planar,
                    "seed": args.seed,
                    "camera": camera.as_dict(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OdometryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"Wrote {len(frames)} frames to {args.out}")
    print(f"  camera.json   {camera.width}x{camera.height}, fx={camera.fx:.1f}")
    print(f"  truth.txt     ground-truth poses, TUM format")
    print(f"\nReplay with:\n  python python/odometry.py --images {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
