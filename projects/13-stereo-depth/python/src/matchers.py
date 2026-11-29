"""Compute disparity with OpenCV's two stereo matchers.

```
rectified pair -> grayscale -> block matching or semi-global matching
               -> 16-bit fixed point -> float disparity -> optional filtering
```

**Block matching (StereoBM)** slides a window along the row and keeps the shift
with the smallest sum of absolute differences. It is fast, local, and makes one
decision per pixel from one window of evidence. Where that window contains no
texture there is no evidence, and the answer is whatever noise suggests.

**Semi-global matching (StereoSGBM)** keeps the per-pixel costs and then adds a
smoothness term: changing disparity between neighbouring pixels costs `P1` for
a step of one and `P2` for more. Minimising that exactly over a 2D image is
intractable, so Hirschmüller's insight was to minimise it exactly along several
1D paths through each pixel and sum the results -- hence *semi*-global. The
effect is that a textureless patch inherits a disparity from its edges, where
there was evidence, instead of inventing one.

That difference is the whole reason to prefer SGBM, and the README measures it.

**The fixed-point gotcha.** Both return `CV_16S` with disparity multiplied by
16, so sub-pixel precision survives in an integer type. Forgetting to divide
gives depths sixteen times too small, and the map still looks plausible --
which is what makes it such a persistent bug.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .errors import ConfigurationError, MatchingError

ALGORITHMS = ("bm", "sgbm")
DISPARITY_SCALE = 16.0


@dataclass(frozen=True, slots=True)
class MatcherConfig:
    """Parameters shared by both matchers, plus the ones unique to each."""

    algorithm: str = "sgbm"
    min_disparity: int = 0
    num_disparities: int = 96
    block_size: int = 7
    uniqueness: int = 10
    speckle_window: int = 100
    speckle_range: int = 2
    disp12_max_diff: int = 1
    prefilter_cap: int = 31
    texture_threshold: int = 10  # BM only
    p1_factor: int = 8  # SGBM only, multiplied by channels * block^2
    p2_factor: int = 32
    mode: str = "sgbm"

    def __post_init__(self) -> None:
        if self.algorithm not in ALGORITHMS:
            raise ConfigurationError(f"algorithm must be one of {', '.join(ALGORITHMS)}")
        if self.num_disparities <= 0 or self.num_disparities % 16 != 0:
            raise ConfigurationError(
                "the disparity range must be a positive multiple of 16 "
                f"(got {self.num_disparities})"
            )
        if self.block_size < 3 or self.block_size % 2 == 0:
            raise ConfigurationError(
                f"block size must be an odd number of at least 3 (got {self.block_size})"
            )
        if self.algorithm == "bm" and self.block_size > 51:
            raise ConfigurationError("StereoBM rejects a block size above 51")


SGBM_MODES = {
    "sgbm": cv2.STEREO_SGBM_MODE_SGBM,
    "hh": cv2.STEREO_SGBM_MODE_HH,
    "sgbm3way": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    "hh4": cv2.STEREO_SGBM_MODE_HH4,
}


def build_matcher(config: MatcherConfig) -> cv2.StereoMatcher:
    """Create and configure the matcher named by the config."""
    if config.algorithm == "bm":
        matcher = cv2.StereoBM_create(
            numDisparities=config.num_disparities, blockSize=config.block_size
        )
        matcher.setMinDisparity(config.min_disparity)
        matcher.setUniquenessRatio(config.uniqueness)
        matcher.setSpeckleWindowSize(config.speckle_window)
        matcher.setSpeckleRange(config.speckle_range)
        matcher.setDisp12MaxDiff(config.disp12_max_diff)
        matcher.setPreFilterCap(config.prefilter_cap)
        # Matching on gradients rather than raw brightness is what lets a pair
        # from two slightly different cameras work at all.
        matcher.setPreFilterType(cv2.STEREO_BM_PREFILTER_XSOBEL)
        matcher.setTextureThreshold(config.texture_threshold)
        return matcher

    if config.mode not in SGBM_MODES:
        raise ConfigurationError(f"SGBM mode must be one of {sorted(SGBM_MODES)}")
    channels = 3
    # P1 and P2 are scaled by the window area because the cost they penalise is
    # summed over that window; a fixed value would mean something different at
    # every block size.
    p1 = config.p1_factor * channels * config.block_size * config.block_size
    p2 = config.p2_factor * channels * config.block_size * config.block_size
    return cv2.StereoSGBM_create(
        minDisparity=config.min_disparity,
        numDisparities=config.num_disparities,
        blockSize=config.block_size,
        P1=p1,
        P2=p2,
        disp12MaxDiff=config.disp12_max_diff,
        uniquenessRatio=config.uniqueness,
        speckleWindowSize=config.speckle_window,
        speckleRange=config.speckle_range,
        preFilterCap=config.prefilter_cap,
        mode=SGBM_MODES[config.mode],
    )


def _prepare(image: np.ndarray, algorithm: str) -> np.ndarray:
    """StereoBM insists on single-channel input; SGBM accepts either."""
    if algorithm == "bm" and image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def compute(
    left: np.ndarray, right: np.ndarray, config: MatcherConfig | None = None
) -> np.ndarray:
    """Return a float32 disparity map, with non-matches as zero.

    OpenCV reports failures as the minimum disparity minus one, scaled by 16,
    which is a negative number for the usual settings. Those are turned into
    zero here so that "no match" has one representation everywhere downstream
    rather than a magic negative value that arithmetic will happily use.
    """
    config = config or MatcherConfig()
    if left is None or right is None or left.size == 0 or right.size == 0:
        raise MatchingError("both images are needed to compute disparity")
    if left.shape[:2] != right.shape[:2]:
        raise MatchingError(
            f"the images differ in size ({left.shape[:2]} and {right.shape[:2]}); "
            "a stereo pair must be rectified to a common size first"
        )
    matcher = build_matcher(config)
    try:
        raw = matcher.compute(_prepare(left, config.algorithm), _prepare(right, config.algorithm))
    except cv2.error as exc:
        raise MatchingError(f"OpenCV could not compute disparity: {exc}") from exc
    disparity = raw.astype(np.float32) / DISPARITY_SCALE
    disparity[disparity < config.min_disparity + 0.5] = 0.0
    return disparity


def compute_filtered(
    left: np.ndarray,
    right: np.ndarray,
    config: MatcherConfig | None = None,
    *,
    lambda_value: float = 8000.0,
    sigma: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Disparity with the WLS edge-preserving filter, if it is available.

    The filter takes the raw map and the left image and smooths disparity while
    refusing to smooth across intensity edges, on the assumption that depth
    discontinuities coincide with visible ones. It also fills the holes a
    consistency check leaves behind, which is the main reason to use it.

    It needs a second matcher run on the swapped pair -- the right-view
    disparity -- so the filter can see where the two disagree. Returns the
    filtered map and the raw one, so the cost can be judged against the gain.
    """
    config = config or MatcherConfig()
    raw = compute(left, right, config)
    extension = getattr(cv2, "ximgproc", None)
    if extension is None or not hasattr(extension, "createDisparityWLSFilter"):
        raise MatchingError(
            "this OpenCV build has no ximgproc WLS filter; "
            "install opencv-contrib-python"
        )
    matcher = build_matcher(config)
    right_matcher = extension.createRightMatcher(matcher)
    left_raw = matcher.compute(
        _prepare(left, config.algorithm), _prepare(right, config.algorithm)
    )
    right_raw = right_matcher.compute(
        _prepare(right, config.algorithm), _prepare(left, config.algorithm)
    )
    wls = extension.createDisparityWLSFilter(matcher_left=matcher)
    wls.setLambda(lambda_value)
    wls.setSigmaColor(sigma)
    filtered = wls.filter(left_raw, left, disparity_map_right=right_raw)
    result = filtered.astype(np.float32) / DISPARITY_SCALE
    result[result < config.min_disparity + 0.5] = 0.0
    return result, raw


def left_right_check(
    left: np.ndarray,
    right: np.ndarray,
    config: MatcherConfig | None = None,
    *,
    tolerance: float = 1.0,
) -> np.ndarray:
    """Disparity with occlusions removed by matching in both directions.

    A point visible to both cameras gets the same answer whichever image leads.
    A point visible to one does not, because the match it found in the other
    image belongs to something else. Running the matcher both ways and
    discarding pixels that disagree is the standard way to find occlusions
    without knowing the scene -- and it is why a good disparity map has holes in
    it rather than confident numbers everywhere.
    """
    config = config or MatcherConfig()
    forward = compute(left, right, config)
    # The right-view map is computed by mirroring both images, matching, and
    # mirroring back: the flip turns the right-to-left search into the
    # left-to-right one the matcher is built for.
    flipped = compute(np.fliplr(right), np.fliplr(left), config)
    backward = np.fliplr(flipped)

    height, width = forward.shape
    columns = np.arange(width)
    consistent = np.zeros_like(forward, dtype=bool)
    for row in range(height):
        shifted = np.round(columns - forward[row]).astype(int)
        inside = (shifted >= 0) & (shifted < width) & (forward[row] > 0)
        valid_columns = columns[inside]
        difference = np.abs(forward[row, valid_columns] - backward[row, shifted[inside]])
        consistent[row, valid_columns[difference <= tolerance]] = True
    checked = forward.copy()
    checked[~consistent] = 0.0
    return checked
