"""Assemble several overlapping images into one panorama.

```
images -> pairwise matches -> homographies -> chain onto a reference
       -> canvas bounds -> warp each -> gain compensate -> blend -> panorama
```

**Choosing a reference.** Every homography is measured between a *pair*, so
turning a chain of pairs into one canvas means composing them onto a common
frame. Which frame matters: compose everything onto image 0 of a long sweep and
the last image is warped through every intermediate homography, so each one's
small error multiplies into the next. Using the **middle** image as the
reference halves the longest chain, and halves the worst accumulated error with
it. That one choice is worth more than any amount of tuning at the ends.

**Sizing the canvas.** The panorama is bigger than any input and starts at
negative coordinates, because warping pushes corners outside the reference
frame. Pushing all four corners of every image through its homography and
taking the bounding box gives the extent; a translation then moves the whole
thing back into positive coordinates, and that translation has to be composed
into every homography, not applied afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .blend import MODES, apply_gains, blend, compensate_gain, seam_strength
from .errors import CompositionError, ConfigurationError, MatchError
from .features import (
    Correspondences,
    Features,
    Matcher,
    build_detector,
    detect,
    is_binary,
)
from .homography import Fit, estimate, normalise, warped_corners

MAX_CANVAS_PIXELS = 80_000_000


@dataclass(frozen=True, slots=True)
class PairResult:
    """The relationship found between two images."""

    source: int
    target: int
    fit: Fit

    @property
    def ok(self) -> bool:
        return self.fit.plausible


@dataclass(frozen=True, slots=True)
class Panorama:
    """A finished panorama and how it was built."""

    image: np.ndarray
    homographies: list[np.ndarray]
    reference: int
    pairs: list[PairResult] = field(default_factory=list)
    gains: list[float] = field(default_factory=list)
    used: list[int] = field(default_factory=list)
    skipped: list[int] = field(default_factory=list)
    seam: float = 0.0
    canvas_offset: tuple[float, float] = (0.0, 0.0)

    @property
    def size(self) -> tuple[int, int]:
        return self.image.shape[1], self.image.shape[0]


@dataclass(frozen=True, slots=True)
class StitchConfig:
    detector: str = "sift"
    matcher: str = "bf"
    features: int = 4000
    ratio: float = 0.75
    cross_check: bool = True
    ransac_threshold: float = 3.0
    method: str = "ransac"
    blend_mode: str = "multiband"
    feather: int = 60
    levels: int = 5
    compensate: bool = True
    reference: int | None = None
    max_dimension: int = 0


def _checked(config: StitchConfig) -> None:
    if config.blend_mode not in MODES:
        raise ConfigurationError(f"blend mode must be one of {', '.join(MODES)}")


def match_pair(
    first: Features,
    second: Features,
    matcher: Matcher,
    *,
    threshold: float = 3.0,
    method: str = "ransac",
) -> Fit:
    """Match two images' features and fit a homography to the result."""
    pairs = matcher.match(first, second)
    return estimate(pairs, threshold=threshold, method=method)


def sequential_homographies(
    features: list[Features], matcher: Matcher, config: StitchConfig
) -> tuple[list[np.ndarray | None], list[PairResult]]:
    """Fit each neighbouring pair, then chain them onto the reference frame.

    Only adjacent pairs are matched, which assumes the images arrive in sweep
    order. That is what a panorama usually is, and it keeps the work linear
    instead of quadratic. Images are allowed to drop out: if a pair cannot be
    related, everything beyond the break is skipped rather than being attached
    at a wrong position.
    """
    count = len(features)
    reference = config.reference if config.reference is not None else count // 2
    if not 0 <= reference < count:
        raise ConfigurationError(f"reference image {reference} is out of range")

    steps: list[Fit | None] = [None] * count
    results: list[PairResult] = []
    for index in range(count - 1):
        fit = match_pair(
            features[index],
            features[index + 1],
            matcher,
            threshold=config.ransac_threshold,
            method=config.method,
        )
        steps[index] = fit
        results.append(PairResult(index, index + 1, fit))

    homographies: list[np.ndarray | None] = [None] * count
    homographies[reference] = np.eye(3)

    # Walk outwards from the reference, composing as we go. Going right, the
    # map from image i to the reference is H(i -> i-1) composed with whatever
    # took i-1 there; going left it is the inverse step.
    for index in range(reference + 1, count):
        previous = homographies[index - 1]
        fit = steps[index - 1]
        if previous is None or fit is None or not fit.plausible:
            break
        try:
            homographies[index] = normalise(previous @ np.linalg.inv(fit.matrix))
        except np.linalg.LinAlgError:
            break
    for index in range(reference - 1, -1, -1):
        following = homographies[index + 1]
        fit = steps[index]
        if following is None or fit is None or not fit.plausible:
            break
        homographies[index] = normalise(following @ fit.matrix)
    return homographies, results


def canvas_bounds(
    sizes: list[tuple[int, int]], homographies: list[np.ndarray]
) -> tuple[int, int, np.ndarray]:
    """The panorama's size, and the shift that brings it into view.

    Warping moves corners outside the reference frame, usually into negative
    coordinates, and `warpPerspective` silently discards anything negative. So
    the extent is computed first and folded into every homography as a
    translation -- not applied to the result afterwards, which would be too late.
    """
    corners = []
    for (width, height), matrix in zip(sizes, homographies):
        corners.append(warped_corners(width, height, matrix))
    if not corners:
        raise CompositionError("no images to place on the canvas")
    stacked = np.vstack(corners)
    if not np.all(np.isfinite(stacked)):
        raise CompositionError("a homography sent image corners to infinity")
    min_x, min_y = np.floor(stacked.min(axis=0)).astype(int)
    max_x, max_y = np.ceil(stacked.max(axis=0)).astype(int)
    width = int(max_x - min_x)
    height = int(max_y - min_y)
    if width <= 0 or height <= 0:
        raise CompositionError("the panorama came out empty")
    if width * height > MAX_CANVAS_PIXELS:
        raise CompositionError(
            f"the panorama would be {width}x{height} pixels, which is "
            "implausibly large; one of the homographies is probably wrong"
        )
    shift = np.array([[1.0, 0.0, -min_x], [0.0, 1.0, -min_y], [0.0, 0.0, 1.0]])
    return width, height, shift


def warp_all(
    images: list[np.ndarray], homographies: list[np.ndarray], width: int, height: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Warp every image onto the canvas, with a mask of where it landed.

    The mask comes from warping a filled rectangle rather than from testing the
    warped image for non-black pixels. A dark part of a photograph is not the
    same thing as absent data, and treating it as such punches holes in the
    blend.
    """
    warped: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for image, matrix in zip(images, homographies):
        warped.append(
            cv2.warpPerspective(
                image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
            )
        )
        solid = np.full(image.shape[:2], 255, dtype=np.uint8)
        masks.append(
            cv2.warpPerspective(
                solid, matrix, (width, height), flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
        )
    return warped, masks


def _resized(images: list[np.ndarray], max_dimension: int) -> list[np.ndarray]:
    if max_dimension <= 0:
        return images
    output = []
    for image in images:
        height, width = image.shape[:2]
        longest = max(width, height)
        if longest <= max_dimension:
            output.append(image)
            continue
        scale = max_dimension / longest
        output.append(
            cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        )
    return output


def stitch(images: list[np.ndarray], config: StitchConfig | None = None) -> Panorama:
    """Build a panorama from images given in sweep order."""
    config = config or StitchConfig()
    _checked(config)
    if len(images) < 2:
        raise ConfigurationError("stitching needs at least two images")
    images = _resized(images, config.max_dimension)

    detector = build_detector(config.detector, features=config.features)
    matcher = Matcher(
        binary=is_binary(detector),
        kind=config.matcher,
        ratio=config.ratio,
        cross_check=config.cross_check,
    )
    features = [detect(detector, image, index=index) for index, image in enumerate(images)]
    empty = [index for index, item in enumerate(features) if not item.usable]
    if empty:
        raise MatchError(
            f"no features found in image(s) {empty}. They may be blank, "
            "very dark, or out of focus."
        )

    homographies, results = sequential_homographies(features, matcher, config)
    used = [index for index, matrix in enumerate(homographies) if matrix is not None]
    skipped = [index for index in range(len(images)) if index not in used]
    if len(used) < 2:
        failures = "; ".join(
            f"{item.source}->{item.target}: {item.fit.reason or 'implausible fit'}"
            for item in results
            if not item.ok
        )
        raise MatchError(
            "could not relate the images to one another. "
            + (failures or "too few matches survived.")
        )

    kept_images = [images[index] for index in used]
    kept = [homographies[index] for index in used]
    assert all(matrix is not None for matrix in kept)
    kept_matrices: list[np.ndarray] = [np.asarray(matrix) for matrix in kept]

    sizes = [(image.shape[1], image.shape[0]) for image in kept_images]
    width, height, shift = canvas_bounds(sizes, kept_matrices)
    placed = [normalise(shift @ matrix) for matrix in kept_matrices]

    warped, masks = warp_all(kept_images, placed, width, height)
    gains = [1.0] * len(warped)
    if config.compensate and len(warped) > 1:
        gains = compensate_gain(warped, masks)
        warped = apply_gains(warped, gains)
    canvas = blend(
        warped, masks, mode=config.blend_mode, feather=config.feather, levels=config.levels
    )
    reference = config.reference if config.reference is not None else len(images) // 2
    return Panorama(
        image=canvas,
        homographies=placed,
        reference=reference,
        pairs=results,
        gains=gains,
        used=used,
        skipped=skipped,
        seam=seam_strength(canvas, masks),
        canvas_offset=(float(shift[0, 2]), float(shift[1, 2])),
    )


def fidelity(
    canvas: np.ndarray, truth: np.ndarray, *, match_gain: bool = True
) -> tuple[float, float]:
    """Compare a finished panorama with the scene it should show.

    The measure that actually judges *blending*, which neither corner error nor
    overlap disagreement can: both of those look at the inputs and the geometry,
    and are unchanged by how the warped images are joined.

    A global gain is matched first, because a panorama assembled from
    differently-exposed frames has no reason to sit at the scene's absolute
    brightness, and charging it for that would swamp the banding and seam
    artefacts the comparison is for. Returns (mean absolute error, PSNR) over
    the pixels the panorama actually covers.
    """
    if canvas.shape != truth.shape:
        raise CompositionError("fidelity needs images of the same size")
    covered = _intensity(canvas) > 0
    if not covered.any():
        return float("inf"), 0.0
    estimate = canvas.astype(np.float32)
    reference = truth.astype(np.float32)
    if match_gain:
        mine = float(estimate[covered].mean())
        theirs = float(reference[covered].mean())
        if mine > 1e-6:
            estimate = np.clip(estimate * (theirs / mine), 0, 255)
    difference = np.abs(estimate - reference)[covered]
    mean_error = float(difference.mean())
    mse = float((difference**2).mean())
    psnr = 10.0 * float(np.log10(255.0**2 / mse)) if mse > 1e-12 else 99.0
    return mean_error, psnr


def _intensity(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.float32)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)


def reference_panorama(views, panorama: "Panorama") -> np.ndarray:
    """Render the true scene into the finished panorama's frame.

    The panorama sits in the reference view's coordinates, shifted onto the
    canvas. Composing that shift with the scene-to-reference-view homography
    puts the ground truth in exactly the same frame, so the two can be
    subtracted pixel for pixel.
    """
    width, height = panorama.size
    reference_index = panorama.used[len(panorama.used) // 2]
    scene_to_view = views.views[reference_index].homography
    placed = panorama.homographies[panorama.used.index(reference_index)]
    matrix = normalise(placed @ scene_to_view)
    return cv2.warpPerspective(
        views.scene, matrix, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )


def overlap_error(
    images: list[np.ndarray], homographies: list[np.ndarray], width: int, height: int
) -> float:
    """Mean absolute intensity difference where two images overlap.

    The measure that catches what a corner-error cannot. With strong parallax,
    RANSAC locks onto whichever surface supplies the most matches and fits it
    very well -- so the homography looks excellent against that surface's ground
    truth while everything at a different depth is doubled. Comparing the warped
    images to *each other* in the overlap finds the ghosting that the geometry
    check misses.
    """
    warped, masks = warp_all(images, homographies, width, height)
    total = 0.0
    count = 0
    for first in range(len(warped)):
        for second in range(first + 1, len(warped)):
            shared = (masks[first] > 0) & (masks[second] > 0)
            if int(shared.sum()) < 100:
                continue
            left = warped[first].astype(np.float32)
            right = warped[second].astype(np.float32)
            if left.ndim == 3:
                left = cv2.cvtColor(warped[first], cv2.COLOR_BGR2GRAY).astype(np.float32)
                right = cv2.cvtColor(warped[second], cv2.COLOR_BGR2GRAY).astype(np.float32)
            total += float(np.abs(left[shared] - right[shared]).mean())
            count += 1
    return total / count if count else 0.0
