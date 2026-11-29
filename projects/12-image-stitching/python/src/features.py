"""Detect features and match them between two images.

```
image -> grayscale -> keypoints + descriptors
      -> nearest-neighbour search (brute force or FLANN)
      -> ratio test -> cross-check -> correspondences
```

**ORB against SIFT.** ORB is FAST corners plus a rotation-aware BRIEF
descriptor: 256 bits, compared with an XOR and a popcount. SIFT is 128 floats
compared with a Euclidean distance, with sub-pixel keypoint refinement and a
scale-space that ORB's image pyramid only approximates. ORB is faster; SIFT
localises better. Which difference matters depends on what happens downstream,
and the README has the measurement.

**Brute force against FLANN.** Brute force compares every descriptor with every
other and is exact. FLANN builds an index and searches it approximately -- for
float descriptors a forest of k-d trees, for binary ones locality-sensitive
hashing. The crossover where the index pays for itself is further out than most
tutorials suggest, because building it costs real time and a panorama's few
thousand descriptors are a small problem.

**The ratio test** is a statement about *ambiguity*, not similarity. A
descriptor's nearest neighbour is always something; distance alone cannot say
whether it is right. Lowe's observation is that a correct match is much closer
than the second-best candidate, while a wrong one sits in a crowd. Repetitive
texture -- brickwork, windows, foliage -- is exactly where that matters.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .errors import ConfigurationError

DETECTORS = ("orb", "sift", "akaze", "brisk")
MATCHERS = ("bf", "flann")


@dataclass(frozen=True, slots=True)
class Features:
    """Keypoints and descriptors for one image."""

    points: np.ndarray  # (N, 2) float32
    descriptors: np.ndarray | None
    keypoints: tuple
    index: int = 0

    def __len__(self) -> int:
        return int(self.points.shape[0])

    @property
    def usable(self) -> bool:
        return self.descriptors is not None and len(self) >= 2


@dataclass(frozen=True, slots=True)
class Correspondences:
    """Matched points between two images."""

    source: np.ndarray  # (M, 2) in the first image
    target: np.ndarray  # (M, 2) in the second
    distances: np.ndarray

    def __len__(self) -> int:
        return int(self.source.shape[0])

    def subset(self, mask: np.ndarray) -> "Correspondences":
        flat = np.asarray(mask).reshape(-1).astype(bool)
        return Correspondences(self.source[flat], self.target[flat], self.distances[flat])


EMPTY = Correspondences(
    np.zeros((0, 2), dtype=np.float32),
    np.zeros((0, 2), dtype=np.float32),
    np.zeros(0, dtype=np.float32),
)


def build_detector(kind: str = "orb", *, features: int = 4000) -> cv2.Feature2D:
    """Create the named detector, tolerating where OpenCV 5 moved things."""
    if features <= 0:
        raise ConfigurationError("the feature budget must be positive")
    if kind == "orb":
        return cv2.ORB_create(nfeatures=features, scaleFactor=1.2, nlevels=8)
    if kind == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise ConfigurationError("this OpenCV build has no SIFT")
        return cv2.SIFT_create(nfeatures=features)
    if kind in {"akaze", "brisk"}:
        # OpenCV 5 moved these into `xfeatures2d`; OpenCV 4 had them at the top
        # level. Trying both keeps the project working on either.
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
    raise ConfigurationError(f"detector must be one of {', '.join(DETECTORS)}")


def is_binary(detector: cv2.Feature2D) -> bool:
    """Whether the descriptor is a bit string, which decides the metric."""
    return detector.defaultNorm() in (cv2.NORM_HAMMING, cv2.NORM_HAMMING2)


def detect(detector: cv2.Feature2D, image: np.ndarray, *, index: int = 0) -> Features:
    """Find keypoints and descriptors in one image."""
    if image is None or image.size == 0:
        return Features(np.zeros((0, 2), dtype=np.float32), None, (), index)
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if not keypoints:
        return Features(np.zeros((0, 2), dtype=np.float32), None, (), index)
    points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    return Features(points, descriptors, tuple(keypoints), index)


class Matcher:
    """Nearest-neighbour matching with a ratio test and optional cross-check."""

    def __init__(
        self,
        *,
        binary: bool = True,
        kind: str = "bf",
        ratio: float = 0.75,
        cross_check: bool = True,
    ) -> None:
        if kind not in MATCHERS:
            raise ConfigurationError(f"matcher must be one of {', '.join(MATCHERS)}")
        if not 0.0 < ratio <= 1.0:
            raise ConfigurationError("the ratio-test threshold must be in (0, 1]")
        self.kind = kind
        self.binary = binary
        self._ratio = ratio
        self._cross_check = cross_check
        if kind == "bf":
            # crossCheck is handled here rather than by OpenCV, because its own
            # crossCheck flag cannot be combined with knnMatch -- and knnMatch
            # is what the ratio test needs.
            norm = cv2.NORM_HAMMING if binary else cv2.NORM_L2
            self._matcher = cv2.BFMatcher_create(norm, crossCheck=False)
        else:
            self._matcher = _flann(binary)

    def match(self, source: Features, target: Features) -> Correspondences:
        """Match `source` into `target`, keeping only unambiguous pairs."""
        if not source.usable or not target.usable:
            return EMPTY
        forward = self._ratio_matches(source.descriptors, target.descriptors)
        if not forward:
            return EMPTY
        if self._cross_check:
            backward = self._ratio_matches(target.descriptors, source.descriptors)
            # `backward` entries are (target index, source index, distance), so
            # the lookup is keyed by target and answers "which source did this
            # target pick?". Keying it the other way round matches almost
            # nothing, and does so silently.
            reverse = {t: s for t, s, _ in backward}
            forward = [(a, b, d) for a, b, d in forward if reverse.get(b) == a]
        if not forward:
            return EMPTY
        source_indices = np.array([a for a, _, _ in forward], dtype=int)
        target_indices = np.array([b for _, b, _ in forward], dtype=int)
        distances = np.array([d for _, _, d in forward], dtype=np.float32)
        return Correspondences(
            source.points[source_indices], target.points[target_indices], distances
        )

    def _ratio_matches(
        self, query: np.ndarray, train: np.ndarray
    ) -> list[tuple[int, int, float]]:
        if query is None or train is None or len(train) < 2:
            return []
        query_data, train_data = _prepare(query, train, self.kind, self.binary)
        try:
            pairs = self._matcher.knnMatch(query_data, train_data, k=2)
        except cv2.error:
            return []
        kept: list[tuple[int, int, float]] = []
        for candidates in pairs:
            if len(candidates) < 2:
                continue
            best, second = candidates[0], candidates[1]
            if second.distance <= 0.0:
                continue
            if best.distance < self._ratio * second.distance:
                kept.append((best.queryIdx, best.trainIdx, float(best.distance)))
        return kept


def _flann(binary: bool):
    """A FLANN matcher configured for the descriptor type.

    Binary descriptors need LSH; the k-d tree index assumes a continuous space
    and gives nonsense on bit strings. Passing the wrong one is a quiet failure
    rather than an error, which is why this is a function rather than a flag.
    """
    if binary:
        index = dict(algorithm=6, table_number=12, key_size=20, multi_probe_level=2)
    else:
        index = dict(algorithm=1, trees=5)
    return cv2.FlannBasedMatcher(index, dict(checks=50))


def _prepare(query: np.ndarray, train: np.ndarray, kind: str, binary: bool):
    """FLANN wants float32 even for binary descriptors under some builds."""
    if kind == "flann" and not binary:
        return query.astype(np.float32), train.astype(np.float32)
    return query, train


def match_images(
    first: np.ndarray,
    second: np.ndarray,
    *,
    detector: str = "orb",
    matcher: str = "bf",
    features: int = 4000,
    ratio: float = 0.75,
    cross_check: bool = True,
) -> tuple[Correspondences, Features, Features]:
    """Convenience: detect in both images and match them."""
    engine = build_detector(detector, features=features)
    binary = is_binary(engine)
    first_features = detect(engine, first, index=0)
    second_features = detect(engine, second, index=1)
    pairs = Matcher(
        binary=binary, kind=matcher, ratio=ratio, cross_check=cross_check
    ).match(first_features, second_features)
    return pairs, first_features, second_features


def draw_correspondences(
    first: np.ndarray,
    second: np.ndarray,
    pairs: Correspondences,
    *,
    limit: int = 150,
    inliers: np.ndarray | None = None,
) -> np.ndarray:
    """Side-by-side view of the matches, inliers in green and the rest grey."""
    left = first if first.ndim == 3 else cv2.cvtColor(first, cv2.COLOR_GRAY2BGR)
    right = second if second.ndim == 3 else cv2.cvtColor(second, cv2.COLOR_GRAY2BGR)
    height = max(left.shape[0], right.shape[0])
    canvas = np.zeros((height, left.shape[1] + right.shape[1], 3), dtype=np.uint8)
    canvas[: left.shape[0], : left.shape[1]] = left
    canvas[: right.shape[0], left.shape[1] :] = right
    offset = left.shape[1]
    step = max(1, len(pairs) // limit) if limit else 1
    for index in range(0, len(pairs), step):
        good = True if inliers is None else bool(np.asarray(inliers).reshape(-1)[index])
        colour = (90, 220, 120) if good else (70, 70, 90)
        start = tuple(np.round(pairs.source[index]).astype(int))
        end = tuple(np.round(pairs.target[index] + [offset, 0]).astype(int))
        cv2.line(canvas, start, end, colour, 1, cv2.LINE_AA)
        cv2.circle(canvas, start, 2, colour, -1, cv2.LINE_AA)
        cv2.circle(canvas, end, 2, colour, -1, cv2.LINE_AA)
    return canvas
