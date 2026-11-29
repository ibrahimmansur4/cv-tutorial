"""Recover relative camera motion from matched points.

```
matches -> essential matrix (RANSAC) -> cheirality check -> R, unit t
                 |                                             |
                 +-> homography score -> planar?               +-> triangulate
                 +-> parallax         -> rotation only?        +-> relative scale
```

**What the essential matrix is.** For a calibrated camera, corresponding rays
x and x' from the two views satisfy `x'ᵀ E x = 0`. That one equation per match
constrains E to five degrees of freedom -- three for rotation, two for the
*direction* of translation -- and five matches determine it. OpenCV's
`findEssentialMat` runs the five-point solver inside RANSAC.

**The length of the translation is not in there.** Five degrees of freedom, not
six. The same images result from a small camera motion in a small room and a
large motion in a large one, so a single monocular pair fixes the direction of
travel and says nothing about how far. This is not a limitation of the
implementation; it is a property of the problem, and every honest monocular
system either carries an unknown scale or gets the scale from somewhere else.
What this module does about it is in `relative_scale` below.

**Two ways the whole thing degenerates.** Both are detected rather than
suffered, because in both cases the solver still returns an answer and the
answer is noise:

- *A planar scene.* If every point lies on one plane, the correspondences are
  explained exactly by a homography, E is no longer determined, and the
  recovered motion wanders. Detected by fitting a homography as well and
  comparing how much of the data each model explains.
- *Pure rotation.* With no translation there is no parallax and no baseline, so
  there is no direction of travel to find. Detected from the parallax left
  after the rotation is accounted for.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Camera, orthonormalise, pose_matrix
from .errors import ConfigurationError
from .features import Matches

MIN_MATCHES = 8


@dataclass(frozen=True, slots=True)
class RelativePose:
    """The motion between two frames, and how much to trust it."""

    rotation: np.ndarray  # 3x3, previous frame to current
    translation: np.ndarray  # 3-vector, unit length unless scaled
    inliers: np.ndarray  # bool mask over the matches given
    matches: Matches
    parallax: float = 0.0
    homography_ratio: float = 0.0
    scale: float = 1.0
    ok: bool = True
    reason: str = ""

    @property
    def inlier_count(self) -> int:
        return int(self.inliers.sum())

    @property
    def inlier_ratio(self) -> float:
        return self.inlier_count / max(1, len(self.matches))

    @property
    def planar(self) -> bool:
        """A warning flag for a possibly-planar scene. Not a classifier.

        The threshold is set from measurement, and the measurement is not
        flattering. Over rendered sequences, homography support ran 0.99-1.00
        on a genuine single plane, 0.44-0.94 on the corridor with the camera
        swaying, but **0.91-0.98 on the same corridor driven straight ahead**.
        Motion along the optical axis makes a well-separated scene look nearly
        planar to this test, because a dominant distant surface plus a short
        baseline is fitted well by one homography.

        So 0.98 catches the clear cases and the overlap is real. Treating this
        as a reliable detector would mean refusing to track a perfectly good
        corridor. Doing it properly means comparing *scores* -- symmetric
        transfer errors for H and for F -- the way ORB-SLAM selects between the
        two models, rather than counting inliers at one threshold.
        """
        return self.homography_ratio >= 0.98

    @property
    def transform(self) -> np.ndarray:
        """The 4x4 motion, with the translation at whatever scale is set."""
        return pose_matrix(self.rotation, self.translation * self.scale)

    def scaled(self, factor: float) -> "RelativePose":
        return RelativePose(
            rotation=self.rotation,
            translation=self.translation,
            inliers=self.inliers,
            matches=self.matches,
            parallax=self.parallax,
            homography_ratio=self.homography_ratio,
            scale=float(factor),
            ok=self.ok,
            reason=self.reason,
        )


def _failed(matches: Matches, reason: str) -> RelativePose:
    return RelativePose(
        rotation=np.eye(3),
        translation=np.zeros(3),
        inliers=np.zeros(len(matches), dtype=bool),
        matches=matches,
        ok=False,
        reason=reason,
    )


def homography_support(matches: Matches, *, threshold: float = 3.0) -> float:
    """The fraction of matches a single homography explains.

    A high value means the scene is planar, or the camera only rotated -- the
    two cases where the essential matrix has nothing to work with. This is a
    cheap version of the model-selection step ORB-SLAM does properly.
    """
    if len(matches) < 4:
        return 0.0
    _, mask = cv2.findHomography(
        matches.source, matches.target, cv2.RANSAC, threshold, maxIters=2000
    )
    if mask is None:
        return 0.0
    return float(mask.sum()) / len(matches)


def estimate_relative_pose(
    matches: Matches,
    camera: Camera,
    *,
    threshold: float = 1.0,
    confidence: float = 0.999,
    min_parallax: float = 0.5,
    min_inliers: int = 12,
) -> RelativePose:
    """Recover rotation and translation direction from matched points.

    `threshold` is in pixels: the RANSAC inlier band around the epipolar line.
    """
    if len(matches) < MIN_MATCHES:
        return _failed(matches, f"only {len(matches)} matches")

    essential, mask = cv2.findEssentialMat(
        matches.source,
        matches.target,
        camera.matrix,
        method=cv2.USAC_MAGSAC,
        prob=confidence,
        threshold=threshold,
    )
    if essential is None or essential.shape != (3, 3):
        # The solver sometimes returns several stacked candidates, or nothing.
        return _failed(matches, "no essential matrix could be fitted")
    inliers = (
        np.ones(len(matches), dtype=bool)
        if mask is None
        else mask.reshape(-1).astype(bool)
    )
    if int(inliers.sum()) < min_inliers:
        return _failed(matches, f"only {int(inliers.sum())} geometric inliers")

    # recoverPose resolves the four-way ambiguity in E by keeping the one
    # solution that puts triangulated points in front of both cameras -- the
    # cheirality check. The other three place points behind a camera, which no
    # real observation can do.
    kept, rotation, translation, pose_mask = cv2.recoverPose(
        essential,
        matches.source,
        matches.target,
        camera.matrix,
        mask=inliers.astype(np.uint8).reshape(-1, 1).copy(),
    )
    if kept < min_inliers:
        return _failed(matches, f"cheirality check kept only {int(kept)} points")

    final = (
        inliers if pose_mask is None else pose_mask.reshape(-1).astype(bool) & inliers
    )
    if not final.any():
        return _failed(matches, "no points survived the cheirality check")

    parallax = median_parallax(matches.subset(final), rotation, camera)
    support = homography_support(matches)

    direction = translation.reshape(3).astype(np.float64)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        return _failed(matches, "degenerate translation")
    direction /= norm

    pose = RelativePose(
        rotation=orthonormalise(rotation),
        translation=direction,
        inliers=final,
        matches=matches,
        parallax=parallax,
        homography_ratio=support,
    )
    if parallax < min_parallax:
        return RelativePose(
            rotation=pose.rotation,
            translation=np.zeros(3),
            inliers=final,
            matches=matches,
            parallax=parallax,
            homography_ratio=support,
            ok=True,
            reason=f"parallax {parallax:.2f} px below {min_parallax} px: rotation only",
        )
    return pose


def median_parallax(
    matches: Matches, rotation: np.ndarray, camera: Camera
) -> float:
    """Pixel motion that remains once the rotation is removed.

    Raw optical flow is the wrong test for "did the camera actually move":
    turning on the spot moves every pixel a long way while giving no baseline
    at all. Warping the first frame's points by the recovered rotation and
    measuring what is left isolates the translational part, which is the part
    that carries depth information.
    """
    if len(matches) == 0:
        return 0.0
    matrix = camera.matrix
    inverse = np.linalg.inv(matrix)
    homogeneous = np.hstack(
        [matches.source, np.ones((len(matches), 1), dtype=np.float64)]
    )
    rays = (inverse @ homogeneous.T).T
    rotated = (np.asarray(rotation, dtype=np.float64) @ rays.T).T
    depth = rotated[:, 2:3]
    valid = np.abs(depth).reshape(-1) > 1e-9
    if not valid.any():
        return 0.0
    projected = (matrix @ (rotated[valid] / depth[valid]).T).T
    predicted = projected[:, :2]
    residual = np.linalg.norm(matches.target[valid] - predicted, axis=1)
    return float(np.median(residual))


def triangulate(
    matches: Matches,
    camera: Camera,
    rotation: np.ndarray,
    translation: np.ndarray,
    *,
    max_depth: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate matched points, returning 3D points and a validity mask.

    The first camera is taken as the origin, so its projection matrix is
    `K [I | 0]` and the second is `K [R | t]`. Points are returned in the first
    camera's frame.

    Two filters matter. Points behind either camera are impossible and come
    from mismatches. Points at absurd depth come from rays that are nearly
    parallel -- the triangulation is numerically meaningless there, and letting
    them through poisons any scale estimate built on the result.
    """
    if len(matches) == 0:
        return np.zeros((0, 3)), np.zeros(0, dtype=bool)
    first = camera.matrix @ np.hstack([np.eye(3), np.zeros((3, 1))])
    second = camera.matrix @ np.hstack(
        [np.asarray(rotation, dtype=np.float64).reshape(3, 3),
         np.asarray(translation, dtype=np.float64).reshape(3, 1)]
    )
    homogeneous = cv2.triangulatePoints(
        first, second, matches.source.T.astype(np.float64), matches.target.T.astype(np.float64)
    )
    scale = homogeneous[3]
    valid = np.abs(scale) > 1e-9
    points = np.zeros((len(matches), 3))
    points[valid] = (homogeneous[:3, valid] / scale[valid]).T

    in_front_first = points[:, 2] > 1e-6
    local = (np.asarray(rotation).reshape(3, 3) @ points.T).T + np.asarray(
        translation
    ).reshape(3)
    in_front_second = local[:, 2] > 1e-6
    sane_depth = np.linalg.norm(points, axis=1) < max_depth
    return points, valid & in_front_first & in_front_second & sane_depth


def relative_scale(
    previous_points: np.ndarray,
    previous_valid: np.ndarray,
    current_points: np.ndarray,
    current_valid: np.ndarray,
    shared_previous: np.ndarray,
    shared_current: np.ndarray,
    *,
    minimum: int = 8,
) -> float | None:
    """Recover how long this step is compared with the last one.

    Each pair of frames gives a translation of unit length, so stringing them
    together produces a path whose shape is wrong wherever the camera changed
    speed -- a slow step and a fast one are drawn the same length.

    Features seen in three consecutive frames fix the ratio. Triangulate them
    from the first pair and from the second, and the two point clouds describe
    the same piece of world at two different scales. The ratio of corresponding
    *distances between pairs of points* gives the factor, and distances are
    used rather than depths because they are unaffected by where each
    reconstruction puts its origin.

    The median of many such ratios is taken, since a single pair of points can
    be badly triangulated. Returns None when too few points are shared, which
    is the caller's cue to keep the previous scale rather than invent one.
    """
    if len(shared_previous) < minimum:
        return None
    first = previous_points[shared_previous]
    second = current_points[shared_current]
    keep = previous_valid[shared_previous] & current_valid[shared_current]
    if int(keep.sum()) < minimum:
        return None
    first, second = first[keep], second[keep]

    count = len(first)
    # Pair each point with another a third of the way along, which gives `count`
    # well-separated pairs without the cost of all count^2 of them.
    offset = max(1, count // 3)
    index = np.arange(count)
    partner = (index + offset) % count
    first_gaps = np.linalg.norm(first[index] - first[partner], axis=1)
    second_gaps = np.linalg.norm(second[index] - second[partner], axis=1)
    usable = (first_gaps > 1e-6) & (second_gaps > 1e-6)
    if int(usable.sum()) < minimum:
        return None
    ratios = first_gaps[usable] / second_gaps[usable]
    ratios = ratios[np.isfinite(ratios) & (ratios > 1e-6)]
    if ratios.size < minimum:
        return None
    value = float(np.median(ratios))
    # A ratio far from 1 between consecutive frames is a failed estimate rather
    # than a real change of speed, and acting on it wrecks the trajectory.
    if not 0.1 < value < 10.0:
        return None
    return value


def shared_features(
    first: Matches, second: Matches
) -> tuple[np.ndarray, np.ndarray]:
    """Find features matched across three frames.

    `first` matched frame k-1 to k, `second` matched k to k+1. A feature index
    appearing as a *target* in the first and a *source* in the second is the
    same physical point seen three times, which is what fixes relative scale.
    """
    if len(first) == 0 or len(second) == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    lookup = {int(value): position for position, value in enumerate(second.source_indices)}
    in_first: list[int] = []
    in_second: list[int] = []
    for position, value in enumerate(first.target_indices):
        found = lookup.get(int(value))
        if found is not None:
            in_first.append(position)
            in_second.append(found)
    return np.array(in_first, dtype=int), np.array(in_second, dtype=int)
