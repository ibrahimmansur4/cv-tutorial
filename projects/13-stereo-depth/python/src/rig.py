"""The stereo rig: focal length, baseline, and the disparity-depth relation.

Everything in stereo vision rests on one equation. Two cameras side by side,
looking the same way, both focused at infinity on the same plane; a point at
distance `Z` appears in the left image at some column and in the right image
`d` columns to the left, where

```
          f * B
    Z = ---------            d = x_left - x_right
            d
```

`f` is the focal length in **pixels** and `B` the baseline in metres, so `f*B`
has units of pixel-metres and dividing by a disparity in pixels leaves metres.
Getting those units wrong is the most common way to produce a depth map that is
beautifully shaped and entirely the wrong size.

**Disparity and depth are reciprocals, and that is the whole story of stereo
accuracy.** Differentiating,

```
    dZ/dd = -f*B / d^2 = -Z^2 / (f*B)
```

so the depth error caused by a fixed disparity error grows with the **square**
of the distance. A rig that places something at 1 m to within a centimetre
places something at 10 m to within a metre, with no change in the hardware or
the algorithm. It is why stereo is a close-range sensor, why a wider baseline
helps, and why the error table in the README is the most important thing in
this project.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import ConfigurationError, RigError


@dataclass(frozen=True, slots=True)
class StereoRig:
    """A rectified stereo pair: identical cameras, offset horizontally."""

    focal: float  # pixels
    baseline: float  # metres
    cx: float
    cy: float
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.focal <= 0.0:
            raise RigError("focal length must be positive")
        if self.baseline <= 0.0:
            raise RigError("baseline must be positive")
        if self.width <= 0 or self.height <= 0:
            raise RigError("image size must be positive")

    @property
    def matrix(self) -> np.ndarray:
        return np.array(
            [[self.focal, 0.0, self.cx], [0.0, self.focal, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def focal_times_baseline(self) -> float:
        """The constant that converts disparity to depth."""
        return self.focal * self.baseline

    @property
    def horizontal_fov(self) -> float:
        return math.degrees(2.0 * math.atan(self.width / (2.0 * self.focal)))

    def depth_from_disparity(self, disparity: np.ndarray) -> np.ndarray:
        """Convert a disparity map to metres, marking invalid pixels as zero.

        Zero or negative disparity means "no match", not "infinitely far", and
        the two must not be confused: dividing by it produces an infinity that
        then poisons every statistic computed over the map.
        """
        disparity = np.asarray(disparity, dtype=np.float32)
        depth = np.zeros_like(disparity, dtype=np.float32)
        valid = disparity > 0.0
        depth[valid] = self.focal_times_baseline / disparity[valid]
        return depth

    def disparity_from_depth(self, depth: np.ndarray) -> np.ndarray:
        """Convert metres to disparity, the direction a renderer needs."""
        depth = np.asarray(depth, dtype=np.float32)
        disparity = np.zeros_like(depth, dtype=np.float32)
        valid = depth > 0.0
        disparity[valid] = self.focal_times_baseline / depth[valid]
        return disparity

    def depth_resolution(self, depth: float) -> float:
        """Metres of depth error per pixel of disparity error, at this depth.

        The quadratic growth made concrete: call it at 1 m and at 10 m and the
        second answer is a hundred times the first.
        """
        if depth <= 0.0:
            raise ConfigurationError("depth must be positive")
        return depth * depth / self.focal_times_baseline

    def max_depth(self, smallest_disparity: float = 1.0) -> float:
        """The furthest distance the rig can measure at all.

        Depth is only known through disparity, and disparity is quantised by
        the pixel grid, so a disparity below about one pixel is
        indistinguishable from zero. That sets a horizon which no amount of
        image quality moves -- only a longer baseline or a longer lens does.
        """
        if smallest_disparity <= 0.0:
            raise ConfigurationError("the smallest disparity must be positive")
        return self.focal_times_baseline / smallest_disparity

    def min_depth(self, max_disparity: int) -> float:
        """The nearest distance the search range can reach.

        Anything closer has a disparity beyond the search window and simply
        will not be found -- which looks like a hole in the middle of the
        nearest, most important object in the scene.
        """
        if max_disparity <= 0:
            raise ConfigurationError("the disparity range must be positive")
        return self.focal_times_baseline / float(max_disparity)

    @property
    def q_matrix(self) -> np.ndarray:
        """The 4x4 reprojection matrix OpenCV uses to make a point cloud.

        `reprojectImageTo3D` multiplies `(x, y, d, 1)` by this and divides the
        first three results by the fourth. Working that through:

        ```
            W = d / B          Z = f / W = f*B / d
            X = (x - cx) / W = (x - cx) * B / d = (x - cx) * Z / f
        ```

        which is the correct perspective back-projection.

        The sign of the `1/B` term is where hand-built Q matrices go wrong, and
        it went wrong here first: written as `-1/B` it makes `W` negative, every
        `Z` comes back negative, and the point cloud is inside out -- behind the
        camera, mirrored, and perfectly plausible-looking in a viewer that
        auto-centres. The test for this compares a known disparity against
        `f*B/d` including its sign.
        """
        return np.array(
            [
                [1.0, 0.0, 0.0, -self.cx],
                [0.0, 1.0, 0.0, -self.cy],
                [0.0, 0.0, 0.0, self.focal],
                [0.0, 0.0, 1.0 / self.baseline, 0.0],
            ],
            dtype=np.float64,
        )

    def as_dict(self) -> dict[str, float | int]:
        return {
            "focal": self.focal,
            "baseline": self.baseline,
            "cx": self.cx,
            "cy": self.cy,
            "width": self.width,
            "height": self.height,
        }

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "StereoRig":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except OSError as exc:
            raise RigError(f"cannot read the rig file {path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise RigError(f"{path} is not valid JSON: {exc}") from exc
        missing = {"focal", "baseline", "cx", "cy", "width", "height"} - set(data)
        if missing:
            raise RigError(f"{path} is missing {', '.join(sorted(missing))}")
        return cls(
            focal=float(data["focal"]),
            baseline=float(data["baseline"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            width=int(data["width"]),
            height=int(data["height"]),
        )

    @classmethod
    def from_fov(
        cls,
        width: int = 640,
        height: int = 480,
        fov_degrees: float = 60.0,
        baseline: float = 0.12,
    ) -> "StereoRig":
        """Build a rig from a field of view, as a webcam-class camera would."""
        if not 5.0 < fov_degrees < 175.0:
            raise RigError("field of view must be between 5 and 175 degrees")
        focal = (width / 2.0) / math.tan(math.radians(fov_degrees) / 2.0)
        return cls(focal, baseline, width / 2.0, height / 2.0, width, height)


def point_cloud(disparity: np.ndarray, rig: StereoRig) -> tuple[np.ndarray, np.ndarray]:
    """Turn a disparity map into 3D points, with a mask of which are real."""
    import cv2

    disparity = np.asarray(disparity, dtype=np.float32)
    valid = disparity > 0.0
    points = cv2.reprojectImageTo3D(disparity, rig.q_matrix)
    return points, valid


def write_ply(path: Path, points: np.ndarray, colours: np.ndarray, valid: np.ndarray) -> int:
    """Write a point cloud for a viewer such as MeshLab or CloudCompare."""
    selected = points[valid].reshape(-1, 3)
    tints = colours[valid].reshape(-1, 3)
    finite = np.all(np.isfinite(selected), axis=1)
    selected, tints = selected[finite], tints[finite]
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(selected)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    lines = [header]
    for (x, y, z), (b, g, r) in zip(selected, tints):
        lines.append(f"{x:.4f} {y:.4f} {z:.4f} {int(r)} {int(g)} {int(b)}\n")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(lines), encoding="utf-8")
    return len(selected)
