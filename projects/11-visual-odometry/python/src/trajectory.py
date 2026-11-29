"""Accumulate poses into a path, and score it against ground truth.

**Chaining relative motions is the whole of odometry, and the whole of its
problem.** Each pair of frames gives a transform from one camera to the next;
multiplying them together gives a pose in the first camera's frame. Nothing
ever corrects an earlier estimate, so every error is carried forward
permanently. That is exactly what distinguishes odometry from SLAM, which
closes loops and re-optimises the past.

**Scoring a monocular trajectory needs care.** The estimate has no scale -- and
no fixed origin or orientation either, since the first camera defines the
frame. Comparing coordinates directly would report a huge error for a path that
is the right shape in the wrong units. The standard fix is to align the two
paths with the best similarity transform first -- rotation, translation and one
global scale -- and measure what is left. That is Umeyama's closed-form
solution, and it is what makes "3 cm of drift" a meaningful statement.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .camera import invert_pose, orthonormalise, pose_matrix, rotation_angle
from .errors import ExportError


@dataclass
class Trajectory:
    """A sequence of camera-to-world poses, newest last."""

    poses: list[np.ndarray] = field(default_factory=lambda: [np.eye(4)])

    def __len__(self) -> int:
        return len(self.poses)

    def __iter__(self):
        return iter(self.poses)

    @property
    def latest(self) -> np.ndarray:
        return self.poses[-1]

    @property
    def positions(self) -> np.ndarray:
        """(N, 3) camera centres in world coordinates."""
        return np.array([pose[:3, 3] for pose in self.poses], dtype=np.float64)

    @property
    def length(self) -> float:
        """Distance travelled along the path."""
        points = self.positions
        if len(points) < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())

    def extend(self, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
        """Append one relative motion.

        The solver returns the motion that takes a point *from* the previous
        camera's frame *into* the current one. A camera-to-world pose composes
        with its inverse, which is the step most easily got backwards -- and
        getting it backwards gives a trajectory that runs the right shape in
        the wrong direction.
        """
        step = pose_matrix(orthonormalise(rotation), np.asarray(translation).reshape(3))
        pose = self.latest @ invert_pose(step)
        pose[:3, :3] = orthonormalise(pose[:3, :3])
        self.poses.append(pose)
        return pose

    def hold(self) -> np.ndarray:
        """Repeat the last pose, for a frame whose motion could not be found.

        Dropping the frame instead would silently shorten the trajectory and
        make it impossible to line up with ground truth frame by frame.
        """
        self.poses.append(self.latest.copy())
        return self.latest

    def save(self, path: Path) -> None:
        """Write as TUM-style `index tx ty tz qx qy qz qw` lines."""
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            lines = []
            for index, pose in enumerate(self.poses):
                x, y, z = pose[:3, 3]
                qx, qy, qz, qw = quaternion_from_matrix(pose[:3, :3])
                lines.append(
                    f"{index} {x:.6f} {y:.6f} {z:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}"
                )
            Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError as exc:
            raise ExportError(f"cannot write trajectory {path}: {exc}") from exc


def quaternion_from_matrix(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix to (qx, qy, qz, qw).

    Branching on the largest diagonal element avoids the cancellation that the
    naive single-formula version suffers near a 180-degree rotation.
    """
    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (matrix[2, 1] - matrix[1, 2]) / scale
        qy = (matrix[0, 2] - matrix[2, 0]) / scale
        qz = (matrix[1, 0] - matrix[0, 1]) / scale
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        qw = (matrix[2, 1] - matrix[1, 2]) / scale
        qx = 0.25 * scale
        qy = (matrix[0, 1] + matrix[1, 0]) / scale
        qz = (matrix[0, 2] + matrix[2, 0]) / scale
    elif matrix[1, 1] > matrix[2, 2]:
        scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        qw = (matrix[0, 2] - matrix[2, 0]) / scale
        qx = (matrix[0, 1] + matrix[1, 0]) / scale
        qy = 0.25 * scale
        qz = (matrix[1, 2] + matrix[2, 1]) / scale
    else:
        scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        qw = (matrix[1, 0] - matrix[0, 1]) / scale
        qx = (matrix[0, 2] + matrix[2, 0]) / scale
        qy = (matrix[1, 2] + matrix[2, 1]) / scale
        qz = 0.25 * scale
    return float(qx), float(qy), float(qz), float(qw)


@dataclass(frozen=True, slots=True)
class Alignment:
    """The similarity transform that best maps an estimate onto the truth."""

    rotation: np.ndarray
    translation: np.ndarray
    scale: float

    def apply(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return (self.scale * (self.rotation @ points.T)).T + self.translation


def umeyama(estimate: np.ndarray, truth: np.ndarray, *, with_scale: bool = True) -> Alignment:
    """Closed-form similarity alignment of two point sets.

    From Umeyama (1991). The rotation comes from the SVD of the cross-covariance
    of the centred clouds, and the scale from the ratio of the explained
    variance to the estimate's own variance.

    The determinant check matters: without it the SVD can return a *reflection*
    when the clouds are nearly degenerate -- a straight-line path is exactly
    that case -- and a mirrored trajectory would score as a perfect fit.
    """
    source = np.asarray(estimate, dtype=np.float64).reshape(-1, 3)
    target = np.asarray(truth, dtype=np.float64).reshape(-1, 3)
    if source.shape != target.shape or len(source) == 0:
        raise ValueError("alignment needs two equal, non-empty point sets")

    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centred = source - source_mean
    target_centred = target - target_mean

    covariance = (target_centred.T @ source_centred) / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        correction[2, 2] = -1.0
    rotation = u @ correction @ vt

    variance = float((source_centred**2).sum() / len(source))
    if with_scale and variance > 1e-12:
        scale = float((singular @ np.diag(correction)).sum() / variance)
    else:
        scale = 1.0
    if not np.isfinite(scale) or abs(scale) < 1e-12:
        scale = 1.0
    translation = target_mean - scale * (rotation @ source_mean)
    return Alignment(rotation, translation, scale)


def align_positions(
    estimate: np.ndarray, truth: np.ndarray, extra: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None, Alignment]:
    """Put an estimate into the ground truth's frame for display.

    Plotting a raw monocular estimate beside ground truth is misleading: the
    estimate has no scale, so a perfectly-shaped path can be drawn five times
    too long and look like a catastrophic failure. The error metrics already
    align before measuring; the picture has to do the same or it contradicts
    the numbers printed beside it.

    `extra` carries the map points through the same transform, so the structure
    stays registered with the trajectory that produced it.
    """
    count = min(len(estimate), len(truth))
    if count < 2:
        return np.asarray(estimate), extra, Alignment(np.eye(3), np.zeros(3), 1.0)
    alignment = umeyama(np.asarray(estimate)[:count], np.asarray(truth)[:count])
    moved = alignment.apply(np.asarray(estimate))
    moved_extra = (
        alignment.apply(extra) if extra is not None and len(extra) else extra
    )
    return moved, moved_extra, alignment


@dataclass(frozen=True, slots=True)
class Evaluation:
    """How far the estimate strayed, after alignment."""

    ate_rmse: float
    ate_mean: float
    ate_max: float
    rpe_translation: float
    rpe_rotation: float
    scale: float
    truth_length: float
    estimate_length: float
    frames: int

    @property
    def drift_percent(self) -> float:
        """ATE as a percentage of the distance travelled.

        The useful way to read odometry error: 1 cm over a metre is poor, and
        over a kilometre is excellent.
        """
        if self.truth_length <= 1e-9:
            return 0.0
        return 100.0 * self.ate_rmse / self.truth_length

    def as_dict(self) -> dict[str, float | int]:
        return {
            "ate_rmse": self.ate_rmse,
            "ate_mean": self.ate_mean,
            "ate_max": self.ate_max,
            "rpe_translation": self.rpe_translation,
            "rpe_rotation_deg": self.rpe_rotation,
            "scale": self.scale,
            "truth_length": self.truth_length,
            "estimate_length": self.estimate_length,
            "drift_percent": self.drift_percent,
            "frames": self.frames,
        }

    def describe(self) -> str:
        return (
            f"ATE rmse {self.ate_rmse:.4f} m  (mean {self.ate_mean:.4f}, "
            f"max {self.ate_max:.4f})\n"
            f"RPE {self.rpe_translation:.4f} m/frame, "
            f"{self.rpe_rotation:.3f} deg/frame\n"
            f"Alignment scale {self.scale:.4f}; path {self.estimate_length:.2f} "
            f"estimated vs {self.truth_length:.2f} true\n"
            f"Drift {self.drift_percent:.2f}% of distance travelled "
            f"over {self.frames} frames"
        )


def evaluate(
    estimate: list[np.ndarray], truth: list[np.ndarray], *, with_scale: bool = True
) -> Evaluation:
    """Compare an estimated trajectory with ground truth.

    ATE is measured after a Sim(3) alignment, which is the only fair comparison
    for a monocular estimate: it has no way to know the scale, so penalising it
    for guessing wrong would say nothing about the quality of the shape.

    RPE is measured frame to frame and needs no alignment beyond scale, which
    is why it is the better measure of local accuracy -- it does not let an
    early mistake inflate every later number.
    """
    count = min(len(estimate), len(truth))
    if count < 2:
        raise ValueError("evaluation needs at least two poses")
    estimate = list(estimate[:count])
    truth = list(truth[:count])

    estimated_positions = np.array([pose[:3, 3] for pose in estimate])
    true_positions = np.array([pose[:3, 3] for pose in truth])
    alignment = umeyama(estimated_positions, true_positions, with_scale=with_scale)
    aligned = alignment.apply(estimated_positions)
    errors = np.linalg.norm(aligned - true_positions, axis=1)

    translation_errors = []
    rotation_errors = []
    for index in range(1, count):
        estimated_step = invert_pose(estimate[index - 1]) @ estimate[index]
        true_step = invert_pose(truth[index - 1]) @ truth[index]
        translation_errors.append(
            float(
                np.linalg.norm(
                    alignment.scale * estimated_step[:3, 3] - true_step[:3, 3]
                )
            )
        )
        rotation_errors.append(
            rotation_angle(estimated_step[:3, :3].T @ true_step[:3, :3])
        )

    def path_length(points: np.ndarray) -> float:
        return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())

    return Evaluation(
        ate_rmse=float(np.sqrt((errors**2).mean())),
        ate_mean=float(errors.mean()),
        ate_max=float(errors.max()),
        rpe_translation=float(np.median(translation_errors)) if translation_errors else 0.0,
        rpe_rotation=float(np.median(rotation_errors)) if rotation_errors else 0.0,
        scale=alignment.scale,
        truth_length=path_length(true_positions),
        estimate_length=path_length(aligned),
        frames=count,
    )


def save_evaluation(path: Path, evaluation: Evaluation) -> None:
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(evaluation.as_dict(), indent=2), encoding="utf-8")
    except OSError as exc:
        raise ExportError(f"cannot write evaluation {path}: {exc}") from exc
