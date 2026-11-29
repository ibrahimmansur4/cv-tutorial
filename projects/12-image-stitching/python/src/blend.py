"""Join warped images without a visible seam.

Three strategies, in increasing order of effort and quality:

- `overwrite` -- the later image wins. Instant, and leaves a hard edge wherever
  the images disagree, which they always do: exposure differs, vignetting
  differs, and the geometry is never perfect to the pixel.
- `feather` -- weight each pixel by its distance from its own image's edge, so
  contributions fade in and out. Removes the hard edge and introduces a new
  problem: over a wide blend band, detail from the two images is averaged, and
  a slight misalignment turns into visible blur or doubling.
- `multiband` -- the proper answer, from Burt and Adelson (1983).

**Why multi-band blending is the right idea.** The two artefacts above want
opposite things. Hiding an exposure step needs a *wide* transition, because the
eye notices an abrupt change in brightness over a few pixels. Hiding a small
misalignment needs a *narrow* one, because a wide average of two slightly
offset edges is a double edge.

Both can be had at once by splitting each image into frequency bands with a
Laplacian pyramid and blending each band over a width suited to it: low
frequencies -- the broad brightness -- over a very wide band, high frequencies --
the detail -- over a band only a few pixels across. Reconstructing from the
blended pyramid gives a join that is smooth in brightness and sharp in detail.

Gain compensation is separate and comes first: it removes the *average*
brightness difference, leaving blending to deal with what remains.
"""

from __future__ import annotations

import cv2
import numpy as np

from .errors import ConfigurationError

MODES = ("overwrite", "feather", "multiband")


def distance_weights(mask: np.ndarray, *, feather: int = 0) -> np.ndarray:
    """Weight each pixel by how far inside the image it is.

    A distance transform of the valid-pixel mask gives zero at the border and
    rises inward, which is exactly the fade a feathered blend wants: an image
    contributes least where it is about to run out.
    """
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if not binary.any():
        return np.zeros(binary.shape, dtype=np.float32)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 3).astype(np.float32)
    if feather > 0:
        # Cap the ramp so the fade happens near the edge instead of across the
        # whole image, which would make the centre dominate everything.
        distance = np.minimum(distance, float(feather))
    peak = float(distance.max())
    if peak <= 0.0:
        return binary.astype(np.float32)
    return distance / peak


def compensate_gain(
    images: list[np.ndarray], masks: list[np.ndarray], *, reference: int = 0
) -> list[float]:
    """Find a per-image brightness gain that makes overlaps agree.

    An auto-exposing camera re-meters as it pans, so adjacent frames of the
    same scene differ in brightness and a joined panorama shows bands. For each
    image, the mean intensity over its overlap with the reference gives the
    ratio to correct, and the gains chain outward so an image that does not
    touch the reference is still corrected through its neighbours.

    This is the simple version: one scalar per image. Real systems solve all
    the pairwise constraints together and allow a gain that varies across the
    frame, which also absorbs vignetting.
    """
    count = len(images)
    if count == 0:
        return []
    gains = [1.0] * count
    resolved = {reference}
    pending = True
    while pending:
        pending = False
        for index in range(count):
            if index in resolved:
                continue
            for other in resolved:
                shared = (masks[index] > 0) & (masks[other] > 0)
                if int(shared.sum()) < 50:
                    continue
                mine = float(_intensity(images[index])[shared].mean())
                theirs = float(_intensity(images[other])[shared].mean())
                if mine > 1e-6:
                    gains[index] = gains[other] * (theirs / mine)
                    resolved.add(index)
                    pending = True
                    break
    # Keep the overall brightness where it was rather than drifting with the
    # reference's exposure.
    average = float(np.mean(gains))
    if average > 1e-6:
        gains = [gain / average for gain in gains]
    return [float(np.clip(gain, 0.25, 4.0)) for gain in gains]


def _intensity(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.float32)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)


def apply_gains(images: list[np.ndarray], gains: list[float]) -> list[np.ndarray]:
    return [
        np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        for image, gain in zip(images, gains)
    ]


def blend_overwrite(
    images: list[np.ndarray], masks: list[np.ndarray]
) -> np.ndarray:
    """Paste each image in turn; the last one wins where they overlap."""
    canvas = np.zeros_like(images[0])
    for image, mask in zip(images, masks):
        where = mask > 0
        canvas[where] = image[where]
    return canvas


def blend_feather(
    images: list[np.ndarray], masks: list[np.ndarray], *, feather: int = 60
) -> np.ndarray:
    """Weighted average, with each image fading out towards its own border."""
    accumulator = np.zeros(images[0].shape, dtype=np.float32)
    weights = np.zeros(images[0].shape[:2], dtype=np.float32)
    for image, mask in zip(images, masks):
        weight = distance_weights(mask, feather=feather)
        accumulator += image.astype(np.float32) * weight[..., None]
        weights += weight
    safe = np.maximum(weights, 1e-6)
    blended = accumulator / safe[..., None]
    # Where no image contributed, leave black rather than dividing by nothing.
    blended[weights <= 1e-6] = 0.0
    return np.clip(blended, 0, 255).astype(np.uint8)


def _pyramid_down(image: np.ndarray, levels: int) -> list[np.ndarray]:
    pyramid = [image]
    for _ in range(levels - 1):
        pyramid.append(cv2.pyrDown(pyramid[-1]))
    return pyramid


def _laplacian(gaussian: list[np.ndarray]) -> list[np.ndarray]:
    """Band-pass layers: each level minus the next level expanded back."""
    layers = []
    for index in range(len(gaussian) - 1):
        size = (gaussian[index].shape[1], gaussian[index].shape[0])
        expanded = cv2.pyrUp(gaussian[index + 1], dstsize=size)
        layers.append(gaussian[index].astype(np.float32) - expanded.astype(np.float32))
    layers.append(gaussian[-1].astype(np.float32))
    return layers


def blend_multiband(
    images: list[np.ndarray], masks: list[np.ndarray], *, levels: int = 5
) -> np.ndarray:
    """Burt-Adelson blending: each frequency band joined over its own width.

    The weights are blurred *in step with* the image bands, by building a
    Gaussian pyramid of the weight maps. At the coarsest level a weight map has
    been blurred enormously, so the low frequencies cross over gradually; at the
    finest it is still sharp, so detail switches over in a few pixels. That is
    the whole mechanism, and it is why one pyramid handles both artefacts.
    """
    if not images:
        raise ConfigurationError("nothing to blend")
    height, width = images[0].shape[:2]
    # Each level halves the image, so a pyramid deeper than the image is small
    # enough to be meaningless and `pyrDown` eventually fails.
    usable = max(1, min(levels, int(np.floor(np.log2(max(1, min(height, width))))) - 1))
    if usable < 2:
        return blend_feather(images, masks)

    weight_maps = [distance_weights(mask) for mask in masks]
    total = np.sum(weight_maps, axis=0)
    total = np.maximum(total, 1e-6)
    weight_maps = [weight / total for weight in weight_maps]

    accumulated: list[np.ndarray] | None = None
    for image, weight in zip(images, weight_maps):
        image_pyramid = _laplacian(_pyramid_down(image.astype(np.float32), usable))
        weight_pyramid = _pyramid_down(weight.astype(np.float32), usable)
        if accumulated is None:
            accumulated = [np.zeros_like(layer) for layer in image_pyramid]
        for level, layer in enumerate(image_pyramid):
            mask_layer = weight_pyramid[level]
            if mask_layer.shape[:2] != layer.shape[:2]:
                mask_layer = cv2.resize(
                    mask_layer, (layer.shape[1], layer.shape[0]), interpolation=cv2.INTER_LINEAR
                )
            accumulated[level] += layer * mask_layer[..., None]

    assert accumulated is not None
    result = accumulated[-1]
    for level in range(len(accumulated) - 2, -1, -1):
        size = (accumulated[level].shape[1], accumulated[level].shape[0])
        result = cv2.pyrUp(result, dstsize=size) + accumulated[level]
    blended = np.clip(result, 0, 255).astype(np.uint8)

    # Outside every mask there is no data; multi-band reconstruction can bleed
    # a little colour there, so it is cleared explicitly.
    covered = np.zeros((height, width), dtype=bool)
    for mask in masks:
        covered |= mask > 0
    blended[~covered] = 0
    return blended


def blend(
    images: list[np.ndarray],
    masks: list[np.ndarray],
    *,
    mode: str = "multiband",
    feather: int = 60,
    levels: int = 5,
) -> np.ndarray:
    """Join warped images using the named strategy."""
    if mode not in MODES:
        raise ConfigurationError(f"blend mode must be one of {', '.join(MODES)}")
    if not images:
        raise ConfigurationError("nothing to blend")
    if len(images) == 1:
        return images[0].copy()
    if mode == "overwrite":
        return blend_overwrite(images, masks)
    if mode == "feather":
        return blend_feather(images, masks, feather=feather)
    return blend_multiband(images, masks, levels=levels)


def seam_strength(canvas: np.ndarray, masks: list[np.ndarray]) -> float:
    """How visible the joins are, as a number.

    Measured as the mean gradient magnitude along the boundaries where one
    image's coverage ends, relative to the mean gradient of the whole canvas. A
    perfect blend leaves the seam indistinguishable from ordinary image detail,
    giving a ratio near one; a hard paste spikes well above it.

    Comparing against the image's own gradient rather than an absolute
    threshold is what makes this comparable between a busy scene and a smooth
    one.
    """
    if len(masks) < 2:
        return 0.0
    gray = _intensity(canvas)
    gradient = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    )
    border = np.zeros(gray.shape, dtype=bool)
    covered = np.zeros(gray.shape, dtype=np.uint8)
    for mask in masks:
        covered = np.maximum(covered, (mask > 0).astype(np.uint8))
    for mask in masks:
        binary = (mask > 0).astype(np.uint8)
        eroded = cv2.erode(binary, np.ones((3, 3), np.uint8))
        edge = (binary - eroded).astype(bool)
        # Only interior boundaries count; the outside of the panorama is not a
        # seam, it is the edge of the picture.
        border |= edge & (covered > 0)
    inner = border & (cv2.erode(covered, np.ones((5, 5), np.uint8)) > 0)
    if not inner.any():
        return 0.0
    overall = float(gradient[covered > 0].mean())
    if overall <= 1e-6:
        return 0.0
    return float(gradient[inner].mean() / overall)
