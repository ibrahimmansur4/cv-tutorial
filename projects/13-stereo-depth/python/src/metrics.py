"""Score a disparity map against the truth.

**Why a single error number is not enough.** A stereo matcher has two ways to
be wrong, and they trade off against each other: it can report a wrong
disparity, or it can report none at all. Tuning for low error alone rewards an
algorithm that answers only where the answer is obvious, and tuning for high
coverage rewards one that guesses everywhere. Both numbers have to be read
together, which is why every row of every table here carries density beside its
error.

**The bad-pixel percentage** is the standard stereo measure: the fraction of
pixels whose disparity is off by more than a threshold, conventionally 1, 2 or
4 pixels. It is preferred to RMS error because disparity errors are not
Gaussian -- a mismatch is usually wrong by a lot, and a handful of them dominate
an RMS while barely changing what the depth map looks like.

**Occluded pixels are reported separately.** A point visible to only one camera
has no correct match for any algorithm to find. Counting those failures against
the matcher conflates "this algorithm is poor" with "the information was not
in the images", and the gap between the two numbers is usually large.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rig import StereoRig

DEFAULT_THRESHOLDS = (1.0, 2.0, 4.0)


@dataclass(frozen=True, slots=True)
class DisparityScore:
    """How well a disparity map matches the truth."""

    density: float  # fraction of matchable pixels given an answer
    bad_1: float
    bad_2: float
    bad_4: float
    mae: float  # mean absolute disparity error, over answered pixels
    rms: float
    bad_2_all: float  # including occluded pixels, for comparison
    answered: int
    total: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "density": self.density,
            "bad_1_percent": self.bad_1,
            "bad_2_percent": self.bad_2,
            "bad_4_percent": self.bad_4,
            "bad_2_percent_with_occlusions": self.bad_2_all,
            "mae_px": self.mae,
            "rms_px": self.rms,
            "answered": self.answered,
            "total": self.total,
        }

    def describe(self) -> str:
        return (
            f"density {self.density * 100:.1f}%  "
            f"bad>1px {self.bad_1:.1f}%  bad>2px {self.bad_2:.1f}%  "
            f"bad>4px {self.bad_4:.1f}%\n"
            f"mean error {self.mae:.2f} px, rms {self.rms:.2f} px "
            f"({self.answered} of {self.total} matchable pixels answered)"
        )


def score_disparity(
    estimate: np.ndarray,
    truth: np.ndarray,
    *,
    occluded: np.ndarray | None = None,
    thresholds: tuple[float, float, float] = DEFAULT_THRESHOLDS,
) -> DisparityScore:
    """Compare an estimated disparity map with the true one.

    Errors are measured only over pixels the estimate actually answered, since
    an unanswered pixel is a coverage failure rather than an accuracy one and
    is already counted in `density`.
    """
    estimate = np.asarray(estimate, dtype=np.float32)
    truth = np.asarray(truth, dtype=np.float32)
    if estimate.shape != truth.shape:
        raise ValueError("the estimate and the truth must be the same size")

    has_truth = truth > 0.0
    matchable = has_truth if occluded is None else has_truth & ~occluded
    answered = matchable & (estimate > 0.0)
    total = int(matchable.sum())
    count = int(answered.sum())
    if total == 0 or count == 0:
        return DisparityScore(0.0, 100.0, 100.0, 100.0, float("inf"), float("inf"), 100.0, 0, total)

    error = np.abs(estimate[answered] - truth[answered])
    percentages = [100.0 * float((error > limit).mean()) for limit in thresholds]

    # The same measure over every pixel with truth, occlusions included, which
    # is what a benchmark that ignores visibility would report.
    answered_all = has_truth & (estimate > 0.0)
    if int(answered_all.sum()) == 0:
        bad_all = 100.0
    else:
        error_all = np.abs(estimate[answered_all] - truth[answered_all])
        bad_all = 100.0 * float((error_all > thresholds[1]).mean())

    return DisparityScore(
        density=count / total,
        bad_1=percentages[0],
        bad_2=percentages[1],
        bad_4=percentages[2],
        mae=float(error.mean()),
        rms=float(np.sqrt((error**2).mean())),
        bad_2_all=bad_all,
        answered=count,
        total=total,
    )


@dataclass(frozen=True, slots=True)
class DepthScore:
    """Depth error in metres, which is what an application cares about."""

    mae: float
    median: float
    relative: float  # median |dZ| / Z, as a percentage
    answered: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "depth_mae_m": self.mae,
            "depth_median_m": self.median,
            "depth_relative_percent": self.relative,
            "answered": self.answered,
        }


def score_depth(
    estimate: np.ndarray,
    truth: np.ndarray,
    rig: StereoRig,
    *,
    occluded: np.ndarray | None = None,
    max_depth: float = 50.0,
) -> DepthScore:
    """Compare depth maps in metres.

    A **relative** error is reported alongside the absolute one because the
    absolute error is meaningless without a distance to attach it to: a
    reciprocal relation guarantees that the same disparity accuracy gives
    centimetres of error up close and metres far away, so an average over a
    scene with depth variety is dominated by whatever is furthest.
    """
    estimated_depth = rig.depth_from_disparity(estimate)
    true_depth = rig.depth_from_disparity(truth)
    has_truth = (true_depth > 0.0) & (true_depth < max_depth)
    matchable = has_truth if occluded is None else has_truth & ~occluded
    answered = matchable & (estimated_depth > 0.0) & (estimated_depth < max_depth)
    if not answered.any():
        return DepthScore(float("inf"), float("inf"), float("inf"), 0)
    error = np.abs(estimated_depth[answered] - true_depth[answered])
    relative = 100.0 * error / true_depth[answered]
    return DepthScore(
        mae=float(error.mean()),
        median=float(np.median(error)),
        relative=float(np.median(relative)),
        answered=int(answered.sum()),
    )


def depth_error_by_distance(
    estimate: np.ndarray,
    truth: np.ndarray,
    rig: StereoRig,
    *,
    edges: tuple[float, ...] = (0.8, 1.5, 2.5, 4.0, 6.0, 10.0),
    occluded: np.ndarray | None = None,
) -> list[tuple[float, float, float, int]]:
    """Depth error in bands of distance, which is where the theory shows.

    Returns (band centre, median absolute error, median relative error, count).
    The absolute column should grow roughly with the square of the distance,
    because depth is the reciprocal of disparity and the disparity error stays
    about constant.
    """
    estimated_depth = rig.depth_from_disparity(estimate)
    true_depth = rig.depth_from_disparity(truth)
    usable = (true_depth > 0.0) & (estimated_depth > 0.0)
    if occluded is not None:
        usable &= ~occluded
    results = []
    for low, high in zip(edges[:-1], edges[1:]):
        band = usable & (true_depth >= low) & (true_depth < high)
        count = int(band.sum())
        if count < 20:
            continue
        error = np.abs(estimated_depth[band] - true_depth[band])
        relative = 100.0 * error / true_depth[band]
        results.append(
            (
                (low + high) / 2.0,
                float(np.median(error)),
                float(np.median(relative)),
                count,
            )
        )
    return results


def region_scores(
    estimate: np.ndarray,
    scene,
    *,
    threshold: float = 2.0,
) -> dict[str, tuple[float, float]]:
    """Score each named surface separately, as (density, bad-pixel percent).

    The number that matters when comparing block matching with semi-global
    matching: an average over the whole frame hides the fact that the two agree
    everywhere except on the textureless patch, which is the only place the
    comparison is really about.
    """
    results: dict[str, tuple[float, float]] = {}
    truth = scene.disparity
    for surface in scene.surfaces:
        if not surface.name:
            continue
        x, y, width, height = surface.box
        region = np.zeros(truth.shape, dtype=bool)
        region[max(0, y) : y + height, max(0, x) : x + width] = True
        # Only the part of the surface still visible, and not occluded.
        region &= np.isclose(
            truth, scene.rig.focal_times_baseline / surface.depth, atol=0.5
        )
        region &= ~scene.occluded
        total = int(region.sum())
        if total < 50:
            continue
        answered = region & (estimate > 0.0)
        count = int(answered.sum())
        if count == 0:
            results[surface.name] = (0.0, 100.0)
            continue
        error = np.abs(estimate[answered] - truth[answered])
        results[surface.name] = (
            count / total,
            100.0 * float((error > threshold).mean()),
        )
    return results
