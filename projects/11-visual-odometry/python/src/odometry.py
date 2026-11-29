"""The odometry loop: frame in, pose out, sparse map on the side.

```
frame -> features -> match to previous -> essential matrix -> R, unit t
                                            |
                      triangulate ----------+-> relative scale -> scaled step
                            |                                        |
                        sparse map                               trajectory
```

Everything here is per-frame bookkeeping around the geometry in `pose.py`. The
two decisions that matter are what to do when a step cannot be recovered, and
how to stop the path collapsing because every translation came out the same
length.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import Camera
from .errors import ConfigurationError
from .features import FrameFeatures, Matcher, Matches, build_detector, detect
from .pose import (
    RelativePose,
    estimate_relative_pose,
    relative_scale,
    shared_features,
    triangulate,
)
from .trajectory import Trajectory


@dataclass(frozen=True, slots=True)
class StepResult:
    """What happened on one frame."""

    index: int
    pose: np.ndarray
    relative: RelativePose | None
    matches: int = 0
    inliers: int = 0
    points_added: int = 0
    scale: float = 1.0
    tracked: bool = True
    note: str = ""


@dataclass
class SparseMap:
    """Triangulated points, in world coordinates.

    Points are accumulated and never revisited. A real SLAM system would hold
    each point's observations and refine it; this keeps the first estimate,
    which is enough to show the structure and honest about being odometry
    rather than mapping.
    """

    points: list[np.ndarray] = field(default_factory=list)
    limit: int = 20000

    def __len__(self) -> int:
        return len(self.points)

    def add(self, points: np.ndarray) -> int:
        if points.size == 0:
            return 0
        room = max(0, self.limit - len(self.points))
        if room == 0:
            return 0
        chosen = points[:room]
        self.points.extend(chosen)
        return len(chosen)

    def as_array(self) -> np.ndarray:
        if not self.points:
            return np.zeros((0, 3))
        return np.array(self.points, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class OdometryConfig:
    detector: str = "orb"
    features: int = 2000
    ratio: float = 0.75
    cross_check: bool = True
    ransac_threshold: float = 1.0
    min_parallax: float = 0.5
    min_inliers: int = 12
    use_relative_scale: bool = False
    map_points: bool = True
    map_limit: int = 20000


class VisualOdometry:
    """Track a camera through a sequence of frames."""

    def __init__(self, camera: Camera, config: OdometryConfig | None = None) -> None:
        self.camera = camera
        self.config = config or OdometryConfig()
        self._detector = build_detector(self.config.detector, features=self.config.features)
        from .features import is_binary

        self._matcher = Matcher(
            binary=is_binary(self._detector),
            ratio=self.config.ratio,
            cross_check=self.config.cross_check,
        )
        self.trajectory = Trajectory()
        self.map = SparseMap(limit=self.config.map_limit)
        self.results: list[StepResult] = []

        self._previous: FrameFeatures | None = None
        self._previous_matches: Matches | None = None
        self._previous_points: np.ndarray | None = None
        self._previous_valid: np.ndarray | None = None
        self._scale = 1.0
        self._frames = 0

    @property
    def frames(self) -> int:
        return self._frames

    @property
    def tracked(self) -> int:
        return sum(1 for item in self.results if item.tracked)

    def process(self, image: np.ndarray) -> StepResult:
        """Take one frame and return the pose it implies."""
        features = detect(self._detector, image)
        index = self._frames
        self._frames += 1

        if self._previous is None:
            self._previous = features
            result = StepResult(index, self.trajectory.latest, None, note="first frame")
            self.results.append(result)
            return result

        matches = self._matcher.match(self._previous, features)
        relative = estimate_relative_pose(
            matches,
            self.camera,
            threshold=self.config.ransac_threshold,
            min_parallax=self.config.min_parallax,
            min_inliers=self.config.min_inliers,
        )

        if not relative.ok:
            # Nothing usable: hold the pose rather than inventing a motion, and
            # start the next step from this frame so a single bad pair does not
            # end tracking for good.
            pose = self.trajectory.hold()
            self._reset_after_failure(features)
            result = StepResult(
                index, pose, relative, len(matches), 0, 0, 1.0, False, relative.reason
            )
            self.results.append(result)
            return result

        inliers = matches.subset(relative.inliers)
        points, valid = triangulate(
            inliers, self.camera, relative.rotation, relative.translation
        )

        scale = self._step_scale(inliers, points, valid)
        pose = self.trajectory.extend(relative.rotation, relative.translation * scale)

        added = 0
        if self.config.map_points and valid.any():
            world = self._to_world(points[valid], pose, relative, scale)
            added = self.map.add(world)

        self._previous = features
        self._previous_matches = inliers
        self._previous_points = points
        self._previous_valid = valid
        result = StepResult(
            index,
            pose,
            relative,
            len(matches),
            relative.inlier_count,
            added,
            scale,
            True,
            relative.reason,
        )
        self.results.append(result)
        return result

    def _reset_after_failure(self, features: FrameFeatures) -> None:
        self._previous = features
        self._previous_matches = None
        self._previous_points = None
        self._previous_valid = None

    def _step_scale(
        self, inliers: Matches, points: np.ndarray, valid: np.ndarray
    ) -> float:
        """How long this step is, relative to the last one.

        Each pair of frames yields a unit-length translation, so a path built
        from them is only the right shape where the camera moved at constant
        speed. Points seen in three consecutive frames fix the ratio between
        consecutive step lengths, which in principle restores the shape.

        **It is off by default, because measuring it says it does more harm
        than good here.** The estimates track the real speed profile -- 0.96
        correlation against ground truth over a 20-frame run on a path that
        accelerates tenfold -- but they are combined by multiplying, so each
        step's error is permanent and they compound. Even on that short run the
        recovered speed-up was only about 2.4x against a true 9.5x, most of it
        lost in the first few steps, where the camera is slowest and the
        parallax is weakest; stretched over the 50 frames the benchmark uses,
        the correlation falls to 0.63 and the recovered speed-up to 1.3x. On a
        constant-speed path, where the true ratio is exactly 1.0 every time,
        the noise is all there is: drift went from 0.36% with this off to
        5.11% with it on.

        That is scale drift, and it is the defining weakness of monocular
        odometry rather than a bug to be tidied up. Fixing it properly needs an
        absolute reference -- a second camera, an IMU, a known object size --
        or bundle adjustment over a window of frames rather than a running
        product of independent estimates.
        """
        if not self.config.use_relative_scale:
            return 1.0
        if (
            self._previous_matches is None
            or self._previous_points is None
            or self._previous_valid is None
        ):
            return self._scale
        first, second = shared_features(self._previous_matches, inliers)
        ratio = relative_scale(
            self._previous_points,
            self._previous_valid,
            points,
            valid,
            first,
            second,
        )
        if ratio is not None:
            self._scale *= ratio
        return self._scale

    def _to_world(
        self,
        points: np.ndarray,
        pose: np.ndarray,
        relative: RelativePose,
        scale: float,
    ) -> np.ndarray:
        """Move triangulated points from the previous camera into the world.

        Triangulation places them in the *earlier* camera's frame at unit
        baseline, so they must be scaled by the step length and then carried by
        that camera's pose -- the one before the pose just appended.
        """
        if len(self.trajectory) < 2:
            reference = self.trajectory.latest
        else:
            reference = self.trajectory.poses[-2]
        scaled = points * scale
        return (reference[:3, :3] @ scaled.T).T + reference[:3, 3]

    def summary(self) -> dict[str, float | int]:
        failures = [item for item in self.results if not item.tracked]
        matched = [item.matches for item in self.results if item.relative is not None]
        inliers = [item.inliers for item in self.results if item.tracked]
        return {
            "frames": self._frames,
            "tracked": self.tracked,
            "lost": len(failures),
            "median_matches": float(np.median(matched)) if matched else 0.0,
            "median_inliers": float(np.median(inliers)) if inliers else 0.0,
            "map_points": len(self.map),
            "path_length": self.trajectory.length,
        }


def run_sequence(
    images: list[np.ndarray], camera: Camera, config: OdometryConfig | None = None
) -> VisualOdometry:
    """Convenience: run the whole pipeline over a list of frames."""
    if not images:
        raise ConfigurationError("the sequence is empty")
    odometry = VisualOdometry(camera, config)
    for image in images:
        odometry.process(image)
    return odometry
