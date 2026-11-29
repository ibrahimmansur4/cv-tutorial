"""Camera intrinsics, and poses expressed as 4x4 rigid transforms.

**Why intrinsics are not optional here.** Structure from two views comes in two
flavours. The fundamental matrix needs no calibration but only relates pixels to
epipolar lines; it cannot give you a rotation or a translation. The *essential*
matrix can, and the price is that it works in calibrated, normalised
coordinates. So a monocular odometry pipeline must know the focal length and
principal point, or it is not doing odometry -- it is drawing lines between
matches.

A webcam rarely comes with a calibration file, so the focal length can be
guessed from the field of view. That guess is not free: an error in focal
length tilts every recovered translation, and the README measures how much.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import CalibrationError, ConfigurationError


@dataclass(frozen=True, slots=True)
class Camera:
    """A pinhole camera: focal lengths, principal point, image size."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise CalibrationError("focal lengths must be positive")
        if self.width <= 0 or self.height <= 0:
            raise CalibrationError("image size must be positive")

    @property
    def matrix(self) -> np.ndarray:
        """The 3x3 intrinsic matrix K."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def horizontal_fov(self) -> float:
        """Horizontal field of view in degrees."""
        return math.degrees(2.0 * math.atan(self.width / (2.0 * self.fx)))

    def scaled(self, factor: float) -> "Camera":
        """Intrinsics for a resized image.

        Every intrinsic scales with the image, including the principal point.
        Forgetting the principal point is a classic way to get a trajectory
        that curves gently for no reason.
        """
        if factor <= 0.0:
            raise ConfigurationError("scale factor must be positive")
        return Camera(
            fx=self.fx * factor,
            fy=self.fy * factor,
            cx=self.cx * factor,
            cy=self.cy * factor,
            width=max(1, int(round(self.width * factor))),
            height=max(1, int(round(self.height * factor))),
        )

    def as_dict(self) -> dict[str, float | int]:
        return {
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "width": self.width,
            "height": self.height,
        }

    @classmethod
    def from_fov(
        cls, width: int, height: int, horizontal_fov_degrees: float = 60.0
    ) -> "Camera":
        """Guess intrinsics from a field of view.

        Square pixels and a centred principal point are assumed, which is close
        enough for a webcam. A typical laptop camera is somewhere around 60
        degrees horizontally; `--fov` exists because that is a guess.
        """
        if not 5.0 < horizontal_fov_degrees < 175.0:
            raise CalibrationError("field of view must be between 5 and 175 degrees")
        focal = (width / 2.0) / math.tan(math.radians(horizontal_fov_degrees) / 2.0)
        return cls(fx=focal, fy=focal, cx=width / 2.0, cy=height / 2.0, width=width, height=height)

    @classmethod
    def load(cls, path: Path) -> "Camera":
        """Read intrinsics from a small JSON file."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except OSError as exc:
            raise CalibrationError(f"cannot read calibration {path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise CalibrationError(f"{path} is not valid JSON: {exc}") from exc
        missing = {"fx", "fy", "cx", "cy", "width", "height"} - set(data)
        if missing:
            raise CalibrationError(
                f"{path} is missing {', '.join(sorted(missing))}"
            )
        return cls(
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            width=int(data["width"]),
            height=int(data["height"]),
        )

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")


def pose_matrix(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Assemble a 4x4 transform from a 3x3 rotation and a 3-vector."""
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    pose[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return pose


def invert_pose(pose: np.ndarray) -> np.ndarray:
    """Invert a rigid transform without a general matrix inverse.

    For a rotation, the inverse is the transpose, so the inverse transform is
    [R' | -R'·t]. Using `np.linalg.inv` would work but slowly accumulates the
    numerical drift that makes a long trajectory stop being rigid.
    """
    rotation = pose[:3, :3]
    translation = pose[:3, 3]
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation.T
    result[:3, 3] = -rotation.T @ translation
    return result


def orthonormalise(rotation: np.ndarray) -> np.ndarray:
    """Snap a nearly-rotation matrix back onto SO(3).

    Hundreds of multiplied rotations drift off the manifold: determinants creep
    away from 1 and axes stop being perpendicular. The nearest true rotation is
    the one from the SVD with the singular values replaced by ones. Doing this
    each step keeps a long trajectory from slowly shearing.
    """
    u, _, vt = np.linalg.svd(np.asarray(rotation, dtype=np.float64).reshape(3, 3))
    result = u @ vt
    if np.linalg.det(result) < 0.0:
        # A reflection crept in; flip the least-significant axis back.
        u[:, -1] *= -1.0
        result = u @ vt
    return result


def rotation_angle(rotation: np.ndarray) -> float:
    """The magnitude of a rotation in degrees, via its trace."""
    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    cosine = (np.trace(matrix) - 1.0) / 2.0
    return float(math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0)))))


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray | None = None) -> np.ndarray:
    """A camera-to-world pose placing the camera at `eye` facing `target`.

    Uses the computer-vision convention: +x right, +y down, +z forward along
    the optical axis. Graphics code usually has +y up and looks down -z, and
    mixing the two is a reliable way to get a trajectory that is upside down.
    """
    eye = np.asarray(eye, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    world_up = np.array([0.0, -1.0, 0.0]) if up is None else np.asarray(up, dtype=np.float64)

    forward = target - eye
    norm = np.linalg.norm(forward)
    if norm < 1e-9:
        raise ConfigurationError("the camera cannot look at its own position")
    forward = forward / norm

    right = np.cross(world_up, forward)
    if np.linalg.norm(right) < 1e-9:
        # Looking straight along the up axis: pick any perpendicular direction.
        right = np.cross(np.array([1.0, 0.0, 0.0]), forward)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)

    rotation = np.column_stack([right, down, forward])
    return pose_matrix(orthonormalise(rotation), eye)
