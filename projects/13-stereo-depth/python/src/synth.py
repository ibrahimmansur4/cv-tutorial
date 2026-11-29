"""Render a rectified stereo pair with exact ground-truth disparity.

The roadmap for this project suggests using a published stereo dataset. There
is a better option available offline, and it is better for more than
convenience: rendering the pair means the **true disparity of every pixel is
known by construction**, including which pixels are occluded, so "the depth map
looks about right" becomes a bad-pixel percentage.

**How the pair is built.** The scene is a stack of fronto-parallel textured
surfaces, each at a constant depth. For a rectified rig, a surface at depth `Z`
appears in the right image shifted left by exactly `d = f*B/Z` pixels, the same
shift for every pixel on that surface. So each view is painted by drawing the
surfaces far to near, the right view offset by each surface's disparity.

Painting back to front is a z-buffer by another name, and it gives **occlusion
for free**. Where a near surface covers background in the right view but not
the left, the background behind it becomes visible in one view only. Those
pixels have no correct match in the other image -- not a hard match, no match at
all -- and they are where every stereo algorithm fails. The renderer records
them, so the benchmark can report scores with and without them and show how
much of the apparent error is actually the algorithm's fault.

**Textureless regions are included on purpose.** A flat-coloured surface gives
a matcher nothing to lock onto: every position along the row looks equally
good. It is the other half of why stereo fails in practice, and a scene made
entirely of rich texture would hide it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .errors import ConfigurationError
from .rig import StereoRig


@dataclass(frozen=True, slots=True)
class Surface:
    """A rectangle of texture at a constant depth."""

    depth: float  # metres
    box: tuple[int, int, int, int]  # left, top, width, height in the left view
    texture: np.ndarray
    name: str = ""


@dataclass(frozen=True, slots=True)
class StereoScene:
    """A rendered pair and everything known to be true about it."""

    left: np.ndarray
    right: np.ndarray
    disparity: np.ndarray  # float32, true disparity of the left view
    depth: np.ndarray  # float32, metres
    occluded: np.ndarray  # bool, visible in the left view only
    rig: StereoRig
    surfaces: tuple[Surface, ...] = field(default_factory=tuple)

    @property
    def valid(self) -> np.ndarray:
        """Pixels with a true disparity, which is all of them here."""
        return self.disparity > 0.0

    @property
    def matchable(self) -> np.ndarray:
        """Pixels a stereo algorithm could in principle get right."""
        return self.valid & ~self.occluded

    def depth_range(self) -> tuple[float, float]:
        values = self.depth[self.valid]
        return float(values.min()), float(values.max())

    def disparity_range(self) -> tuple[float, float]:
        values = self.disparity[self.valid]
        return float(values.min()), float(values.max())


def texture(
    width: int,
    height: int,
    *,
    seed: int = 0,
    density: float = 0.0012,
    contrast: float = 1.0,
    colour: bool = True,
) -> np.ndarray:
    """Dense, locally distinctive texture: what a matcher needs to work at all."""
    generator = np.random.default_rng(seed)
    base = generator.normal(0.0, 1.0, (height, width)).astype(np.float32)
    base = cv2.GaussianBlur(base, (5, 5), 0)
    spread = float(base.std())
    base = base / spread if spread > 1e-6 else base
    plain = np.clip(128.0 + 34.0 * contrast * base, 0, 255).astype(np.uint8)
    image = cv2.cvtColor(plain, cv2.COLOR_GRAY2BGR) if colour else plain

    marks = int(max(8, density * width * height))
    smallest = max(2, int(0.01 * min(width, height)))
    largest = max(smallest + 2, int(0.06 * min(width, height)))
    for _ in range(marks):
        x = int(generator.integers(0, width))
        y = int(generator.integers(0, height))
        radius = int(generator.integers(smallest, largest))
        shade = (
            tuple(int(value) for value in generator.integers(0, 256, 3))
            if colour
            else int(generator.integers(0, 256))
        )
        if generator.random() < 0.5:
            cv2.circle(image, (x, y), radius, shade, -1, cv2.LINE_AA)
        else:
            angle = float(generator.uniform(0, 180))
            box = ((x, y), (radius * 2.0, radius * generator.uniform(0.5, 1.6)), angle)
            cv2.fillConvexPoly(image, cv2.boxPoints(box).astype(np.int32), shade, cv2.LINE_AA)
    return image


def flat(width: int, height: int, *, level: int = 150, colour: bool = True) -> np.ndarray:
    """A plain surface: the case that defeats matching, included deliberately."""
    if colour:
        return np.full((height, width, 3), level, dtype=np.uint8)
    return np.full((height, width), level, dtype=np.uint8)


def gradient(width: int, height: int, *, colour: bool = True) -> np.ndarray:
    """A smooth horizontal ramp. Included because it is *not* the problem.

    The intuition is that a smooth gradient should defeat a block matcher: it
    has no corners, no detail, nothing that looks like a feature. Measuring says
    otherwise -- it is recovered with 99% density and 2% bad pixels, about as
    well as rich texture.

    The reason is that matching does not need features, it needs *uniqueness
    along the row*. A ramp gives every column a different brightness, so the
    correct shift is the only one that lines the values up. What actually
    defeats matching is ambiguity: a flat patch, where every shift is equally
    good, or a repeating pattern, where several shifts are equally good. Those
    are `flat` and `periodic`.
    """
    ramp = np.linspace(60, 200, width, dtype=np.float32)
    plain = np.repeat(ramp.reshape(1, -1), height, axis=0).astype(np.uint8)
    return cv2.cvtColor(plain, cv2.COLOR_GRAY2BGR) if colour else plain


def periodic(
    width: int, height: int, *, period: int = 16, colour: bool = True
) -> np.ndarray:
    """A repeating stripe pattern: the case that produces confident errors.

    Worse than a flat patch, and differently worse. A flat region is ambiguous
    everywhere, so the matcher's uniqueness check notices and declines to
    answer -- leaving a hole, which is honest. A periodic pattern has a sharp
    best match at the right shift *and* at the right shift plus one period, so
    the matcher can lock onto the wrong one with full confidence and report it
    as a solid, plausible surface at the wrong depth.

    Brickwork, fencing, railings, tiled floors and window grids all do this to
    real stereo rigs.
    """
    columns = np.arange(width)
    stripes = ((columns // max(1, period // 2)) % 2) * 160 + 48
    plain = np.repeat(stripes.reshape(1, -1), height, axis=0).astype(np.uint8)
    return cv2.cvtColor(plain, cv2.COLOR_GRAY2BGR) if colour else plain


def _paste(canvas: np.ndarray, patch: np.ndarray, left: int, top: int) -> None:
    """Paste with clipping, so a surface may hang off the frame."""
    height, width = canvas.shape[:2]
    patch_height, patch_width = patch.shape[:2]
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(width, left + patch_width), min(height, top + patch_height)
    if x1 <= x0 or y1 <= y0:
        return
    canvas[y0:y1, x0:x1] = patch[y0 - top : y1 - top, x0 - left : x1 - left]


def render(rig: StereoRig, surfaces: list[Surface]) -> StereoScene:
    """Paint both views and the ground truth from a stack of surfaces.

    Surfaces are drawn far to near, so a nearer one simply overwrites what is
    behind it -- a painter's-algorithm z-buffer, exact here because every
    surface is fronto-parallel and cannot interpenetrate.

    The right view is painted the same way with each surface shifted left by
    its own disparity. That single difference is the whole of stereo geometry,
    and it is what makes the occlusions come out right without any special
    handling: a near surface covers different background in each view.
    """
    if not surfaces:
        raise ConfigurationError("a scene needs at least one surface")
    height, width = rig.height, rig.width
    left_view = np.zeros((height, width, 3), dtype=np.uint8)
    right_view = np.zeros((height, width, 3), dtype=np.uint8)
    disparity = np.zeros((height, width), dtype=np.float32)
    # Tracks which surface is frontmost at each pixel of the *right* view, so
    # occlusion can be found by comparing the two views' visibility.
    right_owner = np.full((height, width), -1, dtype=np.int32)
    left_owner = np.full((height, width), -1, dtype=np.int32)

    ordered = sorted(enumerate(surfaces), key=lambda item: -item[1].depth)
    for index, surface in ordered:
        if surface.depth <= 0.0:
            raise ConfigurationError(f"surface depth must be positive, got {surface.depth}")
        x, y, box_width, box_height = surface.box
        patch = surface.texture
        if patch.shape[0] != box_height or patch.shape[1] != box_width:
            patch = cv2.resize(patch, (box_width, box_height), interpolation=cv2.INTER_AREA)
        shift = float(rig.focal_times_baseline / surface.depth)

        _paste(left_view, patch, x, y)
        _paste(disparity, np.full((box_height, box_width), shift, dtype=np.float32), x, y)
        _paste(left_owner, np.full((box_height, box_width), index, dtype=np.int32), x, y)

        # In the right view the same surface sits `shift` pixels to the left.
        offset = int(round(shift))
        _paste(right_view, patch, x - offset, y)
        _paste(right_owner, np.full((box_height, box_width), index, dtype=np.int32), x - offset, y)

    occluded = _find_occlusions(disparity, left_owner, right_owner)
    depth = rig.depth_from_disparity(disparity)
    return StereoScene(
        left=left_view,
        right=right_view,
        disparity=disparity,
        depth=depth,
        occluded=occluded,
        rig=rig,
        surfaces=tuple(surfaces),
    )


def _find_occlusions(
    disparity: np.ndarray, left_owner: np.ndarray, right_owner: np.ndarray
) -> np.ndarray:
    """Left-view pixels with no counterpart in the right view.

    A left pixel at column `x` on a surface of disparity `d` should land at
    column `x - d` in the right view. If a *different* surface is frontmost
    there, something nearer has moved in front of it and the point is hidden:
    there is no correct match to be found, and any disparity the algorithm
    reports for it is a guess.

    Reporting scores both with and without these pixels separates "the
    algorithm was wrong" from "the information was not there", which are very
    different criticisms.
    """
    height, width = disparity.shape
    occluded = np.zeros((height, width), dtype=bool)
    columns = np.arange(width)
    for row in range(height):
        shifted = np.round(columns - disparity[row]).astype(int)
        inside = (shifted >= 0) & (shifted < width)
        # Falling outside the right image is its own kind of occlusion: the
        # left edge of the left view simply has no overlap to match against.
        occluded[row, ~inside] = True
        valid_columns = columns[inside]
        targets = shifted[inside]
        mismatch = right_owner[row, targets] != left_owner[row, valid_columns]
        occluded[row, valid_columns[mismatch]] = True
    return occluded


# --------------------------------------------------------------------------
# Scenes
# --------------------------------------------------------------------------


def staircase_scene(rig: StereoRig, *, seed: int = 0, steps: int = 4) -> list[Surface]:
    """Slabs at increasing depth: the cleanest test of depth accuracy.

    Known, constant depths make the error at each distance directly readable,
    which is what the depth-resolution table needs.
    """
    width, height = rig.width, rig.height
    surfaces = [
        Surface(
            depth=8.0,
            box=(0, 0, width, height),
            texture=texture(width, height, seed=seed),
            name="background",
        )
    ]
    slab_width = int(width / (steps + 1))
    for index in range(steps):
        depth = 1.0 + index * 1.2
        left = int((index + 0.5) * slab_width)
        top = int(height * 0.18)
        surfaces.append(
            Surface(
                depth=depth,
                box=(left, top, slab_width, int(height * 0.64)),
                texture=texture(slab_width, int(height * 0.64), seed=seed + 11 * (index + 1)),
                name=f"slab at {depth:.1f} m",
            )
        )
    return surfaces


def textureless_scene(rig: StereoRig, *, seed: int = 0) -> list[Surface]:
    """Rich texture, a flat patch and a smooth ramp, all at known depths.

    The scene that separates the two matchers: block matching needs local
    texture and gives up without it, while semi-global matching propagates a
    guess in from the edges of the region.
    """
    width, height = rig.width, rig.height
    patch_width, patch_height = int(width * 0.2), int(height * 0.5)
    top = int(height * 0.25)
    gap = (width - 4 * patch_width) // 5
    def left_of(index: int) -> int:
        return gap + index * (patch_width + gap)

    return [
        Surface(8.0, (0, 0, width, height), texture(width, height, seed=seed), "background"),
        Surface(
            2.0,
            (left_of(0), top, patch_width, patch_height),
            texture(patch_width, patch_height, seed=seed + 5),
            "textured block",
        ),
        Surface(
            2.0,
            (left_of(1), top, patch_width, patch_height),
            flat(patch_width, patch_height),
            "flat block",
        ),
        Surface(
            2.0,
            (left_of(2), top, patch_width, patch_height),
            gradient(patch_width, patch_height),
            "ramp block",
        ),
        Surface(
            2.0,
            (left_of(3), top, patch_width, patch_height),
            periodic(patch_width, patch_height),
            "periodic block",
        ),
    ]


def occlusion_scene(rig: StereoRig, *, seed: int = 0) -> list[Surface]:
    """One near object over a far background: a wide occluded band.

    The closer the foreground, the larger its disparity and the wider the strip
    of background that only one camera can see.
    """
    width, height = rig.width, rig.height
    block_width, block_height = int(width * 0.3), int(height * 0.6)
    return [
        Surface(10.0, (0, 0, width, height), texture(width, height, seed=seed), "background"),
        Surface(
            0.9,
            (int(width * 0.35), int(height * 0.2), block_width, block_height),
            texture(block_width, block_height, seed=seed + 3),
            "near block at 0.9 m",
        ),
    ]


def slanted_scene(rig: StereoRig, *, seed: int = 0, layers: int = 12) -> list[Surface]:
    """A staircase fine enough to approximate a receding surface.

    Fronto-parallel surfaces are the easy case for a block matcher, because
    every pixel in a window shares one disparity. Approximating a slant with
    many thin steps breaks that assumption in the way a real slanted wall or
    floor does.
    """
    width, height = rig.width, rig.height
    surfaces = [
        Surface(12.0, (0, 0, width, height), texture(width, height, seed=seed), "background")
    ]
    strip = max(1, width // layers)
    for index in range(layers):
        depth = 1.2 + index * 0.45
        surfaces.append(
            Surface(
                depth,
                (index * strip, int(height * 0.3), strip, int(height * 0.45)),
                texture(strip, int(height * 0.45), seed=seed + 7 * index),
                f"strip {index}",
            )
        )
    return surfaces


SCENES = {
    "staircase": staircase_scene,
    "textureless": textureless_scene,
    "occlusion": occlusion_scene,
    "slanted": slanted_scene,
}


def add_noise(scene: StereoScene, sigma: float, *, seed: int = 0) -> StereoScene:
    """Independent sensor noise in each camera, as a real pair would have."""
    if sigma <= 0.0:
        return scene
    generator = np.random.default_rng(seed)

    def grainy(image: np.ndarray) -> np.ndarray:
        noise = generator.normal(0.0, sigma, image.shape)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return StereoScene(
        left=grainy(scene.left),
        right=grainy(scene.right),
        disparity=scene.disparity,
        depth=scene.depth,
        occluded=scene.occluded,
        rig=scene.rig,
        surfaces=scene.surfaces,
    )


def add_exposure_difference(scene: StereoScene, gain: float = 1.25) -> StereoScene:
    """Make the right camera brighter than the left.

    Two cameras are never identical, and block matching on raw intensities is
    sensitive to it. This is what a pre-filter -- OpenCV's X-Sobel stage -- exists
    to remove, by matching on gradients instead of on brightness.
    """
    right = np.clip(scene.right.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return StereoScene(
        left=scene.left,
        right=right,
        disparity=scene.disparity,
        depth=scene.depth,
        occluded=scene.occluded,
        rig=scene.rig,
        surfaces=scene.surfaces,
    )


def build_scene(
    kind: str = "staircase",
    *,
    rig: StereoRig | None = None,
    seed: int = 0,
    noise: float = 0.0,
    exposure: float = 1.0,
    **kwargs: int,
) -> StereoScene:
    """Render a named scene through a stereo rig."""
    if kind not in SCENES:
        raise ConfigurationError(f"scene must be one of {sorted(SCENES)}")
    rig = rig or StereoRig.from_fov(640, 480, 60.0, 0.12)
    scene = render(rig, SCENES[kind](rig, seed=seed, **kwargs))  # type: ignore[operator]
    if exposure != 1.0:
        scene = add_exposure_difference(scene, exposure)
    if noise > 0.0:
        scene = add_noise(scene, noise, seed=seed)
    return scene
