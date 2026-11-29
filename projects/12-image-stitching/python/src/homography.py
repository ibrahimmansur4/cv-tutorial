"""Fit the homography relating two images, and judge whether to believe it.

A homography is the projective map between two views of a plane, or between two
views from a camera that only rotated. Eight degrees of freedom -- a 3x3 matrix
up to scale -- and four point correspondences determine it, since each pair gives
two equations.

**Why RANSAC and not least squares.** Least squares spreads the error over every
correspondence, which is right when the errors are small and random and
catastrophic when some matches are simply wrong. One bad match -- a repeated
window matched to the wrong window -- drags the whole fit. RANSAC instead takes
minimal samples of four, scores each candidate by how many matches it explains
within a few pixels, and keeps the best; the wrong matches never get a vote.
The final fit is then refined on the inliers alone, which recovers the accuracy
least squares would have had if the outliers had not been there.

**Why a homography is not always enough.** It describes a plane or a pure
rotation and nothing else. Point a translating camera at objects at different
depths and near things shift more than far ones -- parallax -- so no single
homography fits both, and whichever one RANSAC settles on, the rest ghosts.
That failure is measured in the README rather than asserted.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .errors import ConfigurationError, MatchError
from .features import Correspondences

MIN_POINTS = 4


@dataclass(frozen=True, slots=True)
class Fit:
    """An estimated homography and the evidence for it."""

    matrix: np.ndarray
    inliers: np.ndarray
    pairs: Correspondences
    ok: bool = True
    reason: str = ""

    @property
    def inlier_count(self) -> int:
        return int(self.inliers.sum())

    @property
    def inlier_ratio(self) -> float:
        return self.inlier_count / max(1, len(self.pairs))

    @property
    def residual(self) -> float:
        """Median reprojection error over the inliers, in pixels."""
        if not self.ok or self.inlier_count == 0:
            return float("inf")
        kept = self.pairs.subset(self.inliers)
        moved = transform_points(kept.source, self.matrix)
        return float(np.median(np.linalg.norm(moved - kept.target, axis=1)))

    @property
    def plausible(self) -> bool:
        """Whether the fit looks like a real view change rather than a fluke.

        RANSAC always returns *something*. These checks reject the shapes a
        genuine homography between overlapping photographs cannot have.
        """
        return self.ok and is_plausible(self.matrix) and self.inlier_count >= 10


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a homography to an (N, 2) array of points."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if points.size == 0:
        return points.astype(np.float32)
    moved = cv2.perspectiveTransform(points.reshape(-1, 1, 2), np.asarray(matrix, dtype=np.float64))
    return moved.reshape(-1, 2)


def normalise(matrix: np.ndarray) -> np.ndarray:
    """Scale a homography to a canonical size, without ever dividing by ~0.

    The usual recipe is to divide by the bottom-right entry so it becomes one.
    That is fine until the entry is near zero, which is not a pathological case
    at all: it happens whenever the mapping sends the origin near the horizon,
    and a rotated view composed with a large translation does exactly that. The
    division then inflates the matrix by several orders of magnitude, and the
    next inverse or product loses every significant digit -- producing a matrix
    that maps all four image corners to (0, 0) while every neighbouring view
    behaves perfectly.

    Scaling by the Frobenius norm instead is always safe, and a homography is
    defined up to scale so nothing is lost by it. The bottom-right entry is
    still used when it is comfortably non-zero, because the conventional form
    is easier to read.
    """
    matrix = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(matrix)):
        return matrix
    bottom_right = matrix[2, 2]
    size = float(np.linalg.norm(matrix))
    if size < 1e-12:
        return matrix
    if abs(bottom_right) > 1e-6 * size:
        return matrix / bottom_right
    return matrix / size


def is_plausible(matrix: np.ndarray, *, max_scale: float = 8.0) -> bool:
    """Reject homographies that no pair of overlapping photographs produces.

    Three failure shapes are worth catching. A near-singular matrix collapses
    the image to a line. A determinant far from one means an enormous change of
    scale, which overlapping frames do not have. A negative determinant is a
    *reflection*: it would mean the camera saw the scene mirrored, which is not
    something a camera can do.
    """
    matrix = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(matrix)):
        return False
    determinant = float(np.linalg.det(matrix[:2, :2]))
    if determinant <= 1e-6:
        return False
    if not 1.0 / max_scale < determinant < max_scale:
        return False
    # The perspective row should be small: large values bend the image into a
    # fan, which happens when the fit is driven by a tight cluster of points.
    if float(np.linalg.norm(matrix[2, :2])) > 0.01:
        return False
    return True


def estimate(
    pairs: Correspondences,
    *,
    threshold: float = 3.0,
    method: str = "ransac",
    max_iters: int = 5000,
    confidence: float = 0.995,
) -> Fit:
    """Fit the homography taking `pairs.source` onto `pairs.target`.

    `threshold` is the inlier band in pixels. It is the one parameter that
    really matters: too tight and a slightly imperfect fit rejects its own
    inliers, too loose and outliers get a vote.
    """
    methods = {
        "ransac": cv2.RANSAC,
        "lmeds": cv2.LMEDS,
        "magsac": cv2.USAC_MAGSAC,
        "none": 0,
    }
    if method not in methods:
        raise ConfigurationError(f"method must be one of {sorted(methods)}")
    if len(pairs) < MIN_POINTS:
        return Fit(
            np.eye(3), np.zeros(len(pairs), dtype=bool), pairs, False,
            f"only {len(pairs)} matches; four are needed",
        )
    try:
        matrix, mask = cv2.findHomography(
            pairs.source,
            pairs.target,
            methods[method],
            threshold,
            maxIters=max_iters,
            confidence=confidence,
        )
    except cv2.error as exc:
        return Fit(np.eye(3), np.zeros(len(pairs), dtype=bool), pairs, False, str(exc))
    if matrix is None:
        return Fit(
            np.eye(3), np.zeros(len(pairs), dtype=bool), pairs, False,
            "no homography could be fitted",
        )
    inliers = (
        np.ones(len(pairs), dtype=bool) if mask is None else mask.reshape(-1).astype(bool)
    )
    return Fit(normalise(matrix), inliers, pairs)


def corner_error(estimated: np.ndarray, truth: np.ndarray, width: int, height: int) -> float:
    """How far the estimate moves the image corners, against the true mapping.

    The right way to compare two homographies. Comparing matrix entries is
    meaningless -- they are defined up to scale, and the entries are not in
    comparable units. Pushing the four corners through both and measuring the
    distance in pixels gives a number that means what it says: how far off the
    stitch is, where it is most visible.
    """
    corners = np.array(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]], dtype=np.float64
    )
    return float(
        np.mean(
            np.linalg.norm(
                transform_points(corners, estimated) - transform_points(corners, truth),
                axis=1,
            )
        )
    )


def warped_corners(width: int, height: int, matrix: np.ndarray) -> np.ndarray:
    """Where an image's corners land under a homography."""
    corners = np.array(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]], dtype=np.float64
    )
    return transform_points(corners, matrix)


def overlap_ratio(
    width: int, height: int, matrix: np.ndarray
) -> float:
    """The fraction of the second image the first one covers once warped.

    Used to decide whether two images are worth trying to stitch at all: too
    little overlap and even a correct homography is supported by too few points
    to be stable.
    """
    corners = warped_corners(width, height, matrix).astype(np.float32)
    frame = np.array(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]], dtype=np.float32
    )
    try:
        intersection, _ = cv2.intersectConvexConvex(corners, frame)
    except cv2.error:
        return 0.0
    return float(intersection) / float(width * height)


def chain(matrices: list[np.ndarray]) -> np.ndarray:
    """Compose a list of homographies left to right."""
    result = np.eye(3)
    for matrix in matrices:
        result = np.asarray(matrix, dtype=np.float64) @ result
    return normalise(result)


def require(fit: Fit, context: str = "") -> np.ndarray:
    """Return the matrix, or raise with a message that says what went wrong."""
    if not fit.ok:
        raise MatchError(f"{context}{fit.reason}" if context else fit.reason)
    if not fit.plausible:
        raise MatchError(
            f"{context}the fitted homography is implausible "
            f"({fit.inlier_count} inliers, residual {fit.residual:.1f} px). "
            "The images may not overlap, or the scene may have strong parallax."
        )
    return fit.matrix
