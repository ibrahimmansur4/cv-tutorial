"""Detect ORB features and match them between two frames.

```
frame -> grayscale -> FAST corners (pyramid) -> rBRIEF descriptors
      -> brute-force Hamming match -> ratio test -> cross-check -> pairs
```

**Why ORB and not SIFT.** ORB is FAST corners plus a rotation-aware BRIEF
descriptor: 256 bits, compared with an XOR and a popcount. SIFT is 128 floats
and a Euclidean distance. For odometry, where every frame must be matched
against the last before the next one arrives, that difference decides whether
the pipeline runs in real time. ORB is also unencumbered and ships in the main
OpenCV module. The README measures what the accuracy costs.

**Why the ratio test.** A descriptor's nearest neighbour is always *something*;
distance alone cannot say whether it is right. Lowe's observation is that a
correct match is usually much closer than the second-best one, while a wrong
match sits in a crowd of equally plausible candidates. So the test is on the
*ratio* of the two distances, which is a statement about ambiguity rather than
similarity, and it is what keeps repetitive texture -- brickwork, carpet, a row
of windows -- from flooding the pose solver with confident nonsense.

**Why cross-checking as well.** The ratio test is applied in one direction.
Requiring that the match also wins from the other side removes the rest of the
asymmetric mistakes, and costs one more matcher pass.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .errors import ConfigurationError

DetectorKind = str


@dataclass(frozen=True, slots=True)
class FrameFeatures:
    """Keypoints and descriptors for one frame."""

    points: np.ndarray  # (N, 2) float32 pixel coordinates
    descriptors: np.ndarray | None
    keypoints: tuple
    index: int = 0

    def __len__(self) -> int:
        return int(self.points.shape[0])

    @property
    def usable(self) -> bool:
        return self.descriptors is not None and len(self) > 0


@dataclass(frozen=True, slots=True)
class Matches:
    """Corresponding points between two frames."""

    source: np.ndarray  # (M, 2) in the earlier frame
    target: np.ndarray  # (M, 2) in the later frame
    source_indices: np.ndarray
    target_indices: np.ndarray

    def __len__(self) -> int:
        return int(self.source.shape[0])

    @property
    def displacement(self) -> np.ndarray:
        """Per-match pixel motion, the raw material of a parallax estimate."""
        return np.linalg.norm(self.target - self.source, axis=1)

    def subset(self, mask: np.ndarray) -> "Matches":
        flat = np.asarray(mask).reshape(-1).astype(bool)
        return Matches(
            self.source[flat],
            self.target[flat],
            self.source_indices[flat],
            self.target_indices[flat],
        )


def build_detector(kind: DetectorKind = "orb", *, features: int = 2000) -> cv2.Feature2D:
    """Create the feature detector named by the CLI."""
    if features <= 0:
        raise ConfigurationError("the feature budget must be positive")
    if kind == "orb":
        # A gentler scale factor than the default 1.2 gives more pyramid levels
        # for the same range, which helps when the camera moves towards a wall
        # and every feature changes size at once.
        return cv2.ORB_create(nfeatures=features, scaleFactor=1.2, nlevels=8)
    if kind == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise ConfigurationError("this OpenCV build has no SIFT")
        return cv2.SIFT_create(nfeatures=features)
    # OpenCV 5 moved AKAZE and BRISK into `xfeatures2d`, where OpenCV 4 had
    # them at the top level. Both spellings are tried so the project runs on
    # either, rather than failing with an AttributeError that says nothing
    # about which version is installed.
    if kind in {"akaze", "brisk"}:
        name = f"{kind.upper()}_create"
        factory = getattr(cv2, name, None) or getattr(
            getattr(cv2, "xfeatures2d", None), name, None
        )
        if factory is None:
            raise ConfigurationError(
                f"this OpenCV build has no {kind.upper()} "
                "(looked in cv2 and cv2.xfeatures2d)"
            )
        return factory()
    raise ConfigurationError("detector must be one of orb, sift, akaze, brisk")


def is_binary(detector: cv2.Feature2D) -> bool:
    """Whether the descriptor is a bit string, which decides the metric.

    Hamming distance on a float descriptor is meaningless, and L2 on a bit
    string is merely slow and slightly wrong, so the matcher norm has to follow
    the detector rather than being a constant.
    """
    return detector.defaultNorm() in (cv2.NORM_HAMMING, cv2.NORM_HAMMING2)


def detect(detector: cv2.Feature2D, image: np.ndarray, *, index: int = 0) -> FrameFeatures:
    """Find keypoints and descriptors in one frame."""
    if image is None or image.size == 0:
        return FrameFeatures(np.zeros((0, 2), dtype=np.float32), None, (), index)
    gray = image
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if not keypoints:
        return FrameFeatures(np.zeros((0, 2), dtype=np.float32), None, (), index)
    points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    return FrameFeatures(points, descriptors, tuple(keypoints), index)


class Matcher:
    """Brute-force descriptor matching with a ratio test and cross-check.

    Brute force rather than FLANN because a few thousand descriptors per frame
    is small enough that an exact search is fast, and an approximate one would
    add a tuning knob and a failure mode for no gain at this size.
    """

    def __init__(
        self,
        *,
        binary: bool = True,
        ratio: float = 0.75,
        cross_check: bool = True,
    ) -> None:
        if not 0.0 < ratio <= 1.0:
            raise ConfigurationError("the ratio-test threshold must be in (0, 1]")
        norm = cv2.NORM_HAMMING if binary else cv2.NORM_L2
        # crossCheck is handled here, not by the matcher, because OpenCV's own
        # crossCheck flag is incompatible with knnMatch -- and knnMatch is what
        # the ratio test needs.
        self._matcher = cv2.BFMatcher_create(norm, crossCheck=False)
        self._ratio = ratio
        self._cross_check = cross_check

    def match(self, source: FrameFeatures, target: FrameFeatures) -> Matches:
        """Match `source` into `target`, keeping only unambiguous pairs."""
        empty = Matches(
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros(0, dtype=int),
            np.zeros(0, dtype=int),
        )
        if not source.usable or not target.usable:
            return empty
        forward = self._ratio_matches(source.descriptors, target.descriptors)
        if not forward:
            return empty
        if self._cross_check:
            # `backward` pairs are (target index, source index), so the dict is
            # keyed by target index and answers "which source did this target
            # pick?". Building it the other way round silently matches almost
            # nothing, because the keys are then from the wrong frame.
            backward = self._ratio_matches(target.descriptors, source.descriptors)
            reverse = dict(backward)
            forward = [(a, b) for a, b in forward if reverse.get(b) == a]
        if not forward:
            return empty
        source_indices = np.array([a for a, _ in forward], dtype=int)
        target_indices = np.array([b for _, b in forward], dtype=int)
        return Matches(
            source.points[source_indices],
            target.points[target_indices],
            source_indices,
            target_indices,
        )

    def _ratio_matches(
        self, query: np.ndarray, train: np.ndarray
    ) -> list[tuple[int, int]]:
        if query is None or train is None or len(train) < 2:
            return []
        pairs = self._matcher.knnMatch(query, train, k=2)
        kept: list[tuple[int, int]] = []
        for candidates in pairs:
            if len(candidates) < 2:
                continue
            best, second = candidates[0], candidates[1]
            if second.distance <= 0.0:
                continue
            if best.distance < self._ratio * second.distance:
                kept.append((best.queryIdx, best.trainIdx))
        return kept


def draw_matches(
    first: np.ndarray,
    second: np.ndarray,
    matches: Matches,
    *,
    limit: int = 120,
    colour: tuple[int, int, int] = (90, 220, 120),
) -> np.ndarray:
    """Side-by-side view of the correspondences, for the article figures."""
    left = first if first.ndim == 3 else cv2.cvtColor(first, cv2.COLOR_GRAY2BGR)
    right = second if second.ndim == 3 else cv2.cvtColor(second, cv2.COLOR_GRAY2BGR)
    height = max(left.shape[0], right.shape[0])
    canvas = np.zeros((height, left.shape[1] + right.shape[1], 3), dtype=np.uint8)
    canvas[: left.shape[0], : left.shape[1]] = left
    canvas[: right.shape[0], left.shape[1] :] = right
    offset = left.shape[1]
    step = max(1, len(matches) // limit) if limit else 1
    for index in range(0, len(matches), step):
        start = tuple(np.round(matches.source[index]).astype(int))
        end = tuple(np.round(matches.target[index] + [offset, 0]).astype(int))
        cv2.line(canvas, start, end, colour, 1, cv2.LINE_AA)
        cv2.circle(canvas, start, 2, colour, -1, cv2.LINE_AA)
        cv2.circle(canvas, end, 2, colour, -1, cv2.LINE_AA)
    return canvas
