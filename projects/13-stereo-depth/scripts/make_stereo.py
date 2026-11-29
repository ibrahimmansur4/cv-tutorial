#!/usr/bin/env python3
"""Render a rectified stereo pair with ground-truth disparity, and save it.

```powershell
python scripts/make_stereo.py --scene staircase --out assets/input/staircase
python scripts/make_stereo.py --scene occlusion --noise 6 --out assets/input/noisy
```

Writes `left.png`, `right.png`, the rig parameters, the true disparity as a
16-bit PNG (scaled by 16, the same fixed-point convention OpenCV uses) and an
occlusion mask, so the pair can be replayed and scored later.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python"))

from src.colorize import colorize_disparity, label  # noqa: E402
from src.errors import StereoError  # noqa: E402
from src.rig import StereoRig  # noqa: E402
from src.synth import SCENES, build_scene  # noqa: E402

DISPARITY_SCALE = 16.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="make_stereo.py",
        description="Render a stereo pair with known disparity.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--scene", choices=sorted(SCENES), default="staircase")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fov", type=float, default=60.0, help="horizontal field of view")
    parser.add_argument("--baseline", type=float, default=0.12, help="metres between cameras")
    parser.add_argument("--noise", type=float, default=0.0, help="sensor noise sigma")
    parser.add_argument(
        "--exposure", type=float, default=1.0, help="right-camera brightness ratio"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="directory to write into")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.width < 64 or args.height < 64:
            raise StereoError("the images must be at least 64x64")
        rig = StereoRig.from_fov(args.width, args.height, args.fov, args.baseline)
        scene = build_scene(
            args.scene,
            rig=rig,
            seed=args.seed,
            noise=args.noise,
            exposure=args.exposure,
        )
        args.out.mkdir(parents=True, exist_ok=True)

        for name, image in (("left.png", scene.left), ("right.png", scene.right)):
            if not cv2.imwrite(str(args.out / name), image):
                raise StereoError(f"OpenCV refused to write {args.out / name}")

        # 16-bit fixed point, matching what OpenCV's matchers return, so the
        # file round-trips without losing sub-pixel precision.
        fixed = np.clip(scene.disparity * DISPARITY_SCALE, 0, 65535).astype(np.uint16)
        cv2.imwrite(str(args.out / "disparity_true.png"), fixed)
        cv2.imwrite(str(args.out / "occluded.png"), (scene.occluded * 255).astype(np.uint8))
        cv2.imwrite(
            str(args.out / "disparity_preview.png"),
            label(colorize_disparity(scene.disparity), "true disparity"),
        )
        rig.save(args.out / "rig.json")

        low, high = scene.disparity_range()
        near, far = scene.depth_range()
        (args.out / "scene.json").write_text(
            json.dumps(
                {
                    "scene": args.scene,
                    "seed": args.seed,
                    "noise": args.noise,
                    "exposure": args.exposure,
                    "disparity_scale": DISPARITY_SCALE,
                    "disparity_range_px": [round(low, 3), round(high, 3)],
                    "depth_range_m": [round(near, 3), round(far, 3)],
                    "occluded_fraction": round(float(scene.occluded.mean()), 4),
                    "surfaces": [
                        {"name": surface.name, "depth_m": surface.depth}
                        for surface in scene.surfaces
                        if surface.name
                    ],
                    "rig": rig.as_dict(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except StereoError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"Wrote the pair to {args.out}")
    print(f"  disparity {low:.1f}..{high:.1f} px, depth {near:.2f}..{far:.2f} m")
    print(f"  {scene.occluded.mean() * 100:.1f}% of pixels are visible to one camera only")
    print(f"\nMatch it with:\n  python python/depth.py --left {args.out / 'left.png'} "
          f"--right {args.out / 'right.png'} --rig {args.out / 'rig.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
