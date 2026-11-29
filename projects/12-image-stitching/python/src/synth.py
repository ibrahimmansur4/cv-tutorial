"""Render overlapping views of a scene, with the exact homography between them.

Stitching is easy to judge by eye and hard to judge honestly. A panorama can
look convincing and still have its geometry half a degree off, and "it lines
up" is not a number. Rendering the views from a known camera gives the **true**
homography for every pair, so an estimate can be scored by how far it moves the
image corners -- in pixels, which is the unit the error actually matters in.

**When a homography is exactly right.** Two views of a scene are related by a
homography in exactly two situations:

1. the scene is **planar**, whatever the camera does; or
2. the camera only **rotates about its optical centre**, whatever the scene is.

Those are the two cases this module can render, and between them they cover
what panorama stitching assumes. Anything else -- a camera that translates while
looking at objects at different depths -- produces **parallax**, where near things
shift more than far ones, and no single homography can describe the pair. That
case is rendered too, by `parallax_views`, because the interesting question is
not whether stitching works when its assumptions hold but how it fails when
they do not.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .errors import ConfigurationError


def texture(
    width: int = 1600,
    height: int = 900,
    *,
    seed: int = 0,
    density: float = 0.00035,
    colour: bool = True,
) -> np.ndarray:
    """A feature-rich surface: scattered distinctive marks over soft noise.

    Filtered noise alone is corner-rich but not *distinctive* -- every patch
    resembles every other, so a descriptor's best match is barely closer than
    its second best and the ratio test discards nearly everything. Marks of
    varying size, shape and colour give each neighbourhood something to say,
    which is what a real scene provides and what a fair test needs.
    """
    generator = np.random.default_rng(seed)
    base = generator.normal(0.0, 1.0, (height, width)).astype(np.float32)
    base = cv2.GaussianBlur(base, (7, 7), 0)
    spread = float(base.std())
    base = base / spread if spread > 1e-6 else base
    canvas = np.clip(128.0 + 20.0 * base, 0, 255).astype(np.uint8)
    image = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR) if colour else canvas

    marks = int(max(24, density * width * height))
    smallest = max(3, int(0.006 * min(width, height)))
    largest = max(smallest + 3, int(0.045 * min(width, height)))
    for _ in range(marks):
        x = int(generator.integers(0, width))
        y = int(generator.integers(0, height))
        radius = int(generator.integers(smallest, largest))
        if colour:
            shade = tuple(int(value) for value in generator.integers(0, 256, 3))
        else:
            shade = int(generator.integers(0, 256))
        roll = generator.random()
        if roll < 0.4:
            cv2.circle(image, (x, y), radius, shade, -1, cv2.LINE_AA)
        elif roll < 0.8:
            angle = float(generator.uniform(0, 180))
            box = ((x, y), (radius * 2.0, radius * generator.uniform(0.4, 1.8)), angle)
            cv2.fillConvexPoly(image, cv2.boxPoints(box).astype(np.int32), shade, cv2.LINE_AA)
        else:
            cv2.line(
                image,
                (x, y),
                (x + int(generator.integers(-3 * radius, 3 * radius)),
                 y + int(generator.integers(-3 * radius, 3 * radius))),
                shade,
                max(1, radius // 3),
                cv2.LINE_AA,
            )
    return cv2.GaussianBlur(image, (3, 3), 0)


@dataclass(frozen=True, slots=True)
class View:
    """One rendered image and the homography that produced it.

    `homography` maps **scene coordinates to this view's pixels**. The exact
    transform between two views is then `H_j @ inv(H_i)`, which is the ground
    truth an estimate is scored against.

    It is stored unnormalised on purpose. Scaling it so the bottom-right entry
    is one is the conventional thing to do and is unsafe here: for a rotated
    view composed with a large scene offset that entry passes through zero, and
    dividing by it destroys the matrix.
    """

    image: np.ndarray
    homography: np.ndarray
    index: int = 0

    @property
    def size(self) -> tuple[int, int]:
        return self.image.shape[1], self.image.shape[0]


@dataclass(frozen=True, slots=True)
class ViewSet:
    """A set of overlapping views and the scene they came from."""

    views: tuple[View, ...]
    scene: np.ndarray
    kind: str = "planar"

    def __len__(self) -> int:
        return len(self.views)

    def __iter__(self):
        return iter(self.views)

    def images(self) -> list[np.ndarray]:
        return [view.image for view in self.views]

    def true_homography(self, source: int, target: int) -> np.ndarray:
        """The exact homography taking view `source` into view `target`.

        Normalised through `homography.normalise`, which refuses to divide by a
        bottom-right entry that is near zero -- the case that silently produced
        a matrix mapping every corner to the origin for one view in a wide
        sweep, while its neighbours were accurate to a twentieth of a pixel.
        """
        from .homography import normalise

        return normalise(
            self.views[target].homography @ np.linalg.inv(self.views[source].homography)
        )


def intrinsics(width: int, height: int, fov_degrees: float = 60.0) -> np.ndarray:
    """A pinhole camera matrix from an assumed field of view."""
    focal = (width / 2.0) / np.tan(np.radians(fov_degrees) / 2.0)
    return np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def rotation_y(degrees: float) -> np.ndarray:
    angle = np.radians(degrees)
    return np.array(
        [[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]]
    )


def rotation_x(degrees: float) -> np.ndarray:
    angle = np.radians(degrees)
    return np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(angle), -np.sin(angle)], [0.0, np.sin(angle), np.cos(angle)]]
    )


def _render(
    scene: np.ndarray,
    matrix: np.ndarray,
    size: tuple[int, int],
    *,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    rendered = cv2.warpPerspective(
        scene,
        matrix,
        size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    if valid is not None:
        rendered[~valid] = 0
    return rendered


def _front_of_camera(
    camera: np.ndarray, rotation: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Which pixels of a rotated view see scene content that is actually there.

    A homography has no idea what is behind the camera. Rotate far enough and
    part of the scene plane passes the horizon; `warpPerspective` keeps
    sampling, and the projected coordinates come back mirrored, so the frame
    fills with a wrapped copy of the scene.

    That content is not merely ugly -- it breaks the ground truth. Features
    found in it are real and consistent between two views, so a homography fits
    them beautifully while the *claimed* true transform describes something
    else, and the measured corner error jumps by hundreds of pixels for one
    pair while every other pair reads a fraction of one. Masking the wrapped
    region keeps the rendered views honest.

    A view pixel q corresponds to the ray `R^-1 K^-1 q` in the reference
    camera's frame; the pixel is valid when that ray still points forwards.
    """
    xs, ys = np.meshgrid(np.arange(width), np.arange(height))
    rays = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)], axis=0).astype(np.float64)
    directions = np.linalg.inv(rotation) @ np.linalg.inv(camera) @ rays
    return (directions[2] > 1e-9).reshape(height, width)


def rotating_views(
    scene: np.ndarray,
    *,
    count: int = 4,
    width: int = 640,
    height: int = 480,
    step_degrees: float = 12.0,
    fov_degrees: float = 60.0,
    tilt_degrees: float = 0.0,
) -> ViewSet:
    """Views from a camera pivoting about its own optical centre.

    This is the case a panorama assumes, and the reason tripod heads for
    panoramas are built to rotate about the lens's entrance pupil rather than
    the camera body. Rotate about the right point and every pair of views is
    related by a homography *exactly*, whatever the scene contains. Rotate
    about the wrong one and the camera translates a little, which is parallax,
    which is ghosting.

    The scene image is treated as a plane the camera looks at, so the mapping
    from it into each view is `K R K^-1` composed with the plane's placement.
    """
    if count < 2:
        raise ConfigurationError("a view set needs at least two views")
    camera = intrinsics(width, height, fov_degrees)
    inverse = np.linalg.inv(camera)
    scene_height, scene_width = scene.shape[:2]

    # Centre the scene on the optical axis so the middle view looks at its
    # middle; otherwise the sweep walks off the edge of the texture.
    recentre = np.array(
        [[1.0, 0.0, -(scene_width - width) / 2.0],
         [0.0, 1.0, -(scene_height - height) / 2.0],
         [0.0, 0.0, 1.0]]
    )
    views: list[View] = []
    first = -step_degrees * (count - 1) / 2.0
    for index in range(count):
        yaw = first + index * step_degrees
        pitch = tilt_degrees * (index - (count - 1) / 2.0) / max(1, count - 1)
        rotation = rotation_x(pitch) @ rotation_y(yaw)
        matrix = camera @ rotation @ inverse @ recentre
        valid = _front_of_camera(camera, rotation, width, height)
        views.append(
            View(_render(scene, matrix, (width, height), valid=valid), matrix, index)
        )
    return ViewSet(tuple(views), scene, "rotating")


def planar_views(
    scene: np.ndarray,
    *,
    count: int = 4,
    width: int = 640,
    height: int = 480,
    shift: float = 220.0,
    tilt: float = 0.06,
    scale_step: float = 0.0,
) -> ViewSet:
    """Views of a flat surface from a camera that moves and tilts.

    The other exact case: for a planar scene, *any* camera motion still relates
    the views by a homography. This is what makes document scanning and
    whiteboard stitching work even when the photographer walks around.
    """
    if count < 2:
        raise ConfigurationError("a view set needs at least two views")
    scene_height, scene_width = scene.shape[:2]
    views: list[View] = []
    for index in range(count):
        offset = (index - (count - 1) / 2.0) * shift
        corners = np.array(
            [[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32
        )
        lean = tilt * width * (index - (count - 1) / 2.0) / max(1, count - 1)
        growth = 1.0 + scale_step * index
        target = np.array(
            [
                [offset - lean, 0],
                [offset + width * growth + lean, 0],
                [offset + width * growth - lean, height],
                [offset + lean, height],
            ],
            dtype=np.float32,
        )
        # From view pixels back to scene pixels, then inverted so the stored
        # homography maps scene -> view, as the dataclass documents.
        to_scene = cv2.getPerspectiveTransform(corners, target)
        recentre = np.array(
            [[1.0, 0.0, (scene_width - width) / 2.0],
             [0.0, 1.0, (scene_height - height) / 2.0],
             [0.0, 0.0, 1.0]]
        )
        matrix = np.linalg.inv(recentre @ to_scene)
        views.append(View(_render(scene, matrix, (width, height)), matrix, index))
    return ViewSet(tuple(views), scene, "planar")


def parallax_views(
    scene: np.ndarray,
    *,
    count: int = 3,
    width: int = 640,
    height: int = 480,
    shift: float = 200.0,
    depth_ratio: float = 2.2,
    foreground: float = 0.42,
) -> ViewSet:
    """Two surfaces at different depths, seen from a *translating* camera.

    The case where stitching is not merely inaccurate but impossible. A near
    surface and a far one shift by different amounts as the camera moves, so no
    single homography fits both; whichever one RANSAC settles on, the other
    ghosts.

    The stored homography is the far plane's, which is what a stitcher will
    tend to find when the background dominates -- so the "ground truth" here is
    deliberately only part of the truth, and the error it reports is a floor
    rather than a measure of success.
    """
    if count < 2:
        raise ConfigurationError("a view set needs at least two views")
    scene_height, scene_width = scene.shape[:2]
    near = texture(width, height, seed=991, density=0.0006)
    views: list[View] = []
    for index in range(count):
        offset = (index - (count - 1) / 2.0) * shift
        background = np.array(
            [[1.0, 0.0, -((scene_width - width) / 2.0 + offset)],
             [0.0, 1.0, -(scene_height - height) / 2.0],
             [0.0, 0.0, 1.0]]
        )
        image = _render(scene, background, (width, height))

        # The near surface moves `depth_ratio` times further for the same
        # camera motion. That ratio *is* the parallax.
        patch_width = int(width * foreground)
        patch_height = int(height * foreground)
        near_patch = cv2.resize(near, (patch_width, patch_height))
        left = int(round(width / 2.0 - patch_width / 2.0 - offset * depth_ratio))
        top = int(round(height / 2.0 - patch_height / 2.0))
        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(width, left + patch_width), min(height, top + patch_height)
        if x1 > x0 and y1 > y0:
            image[y0:y1, x0:x1] = near_patch[y0 - top : y1 - top, x0 - left : x1 - left]
        views.append(View(image, background, index))
    return ViewSet(tuple(views), scene, "parallax")


def apply_exposure(views: ViewSet, *, spread: float = 0.35, seed: int = 0) -> ViewSet:
    """Vary brightness between views, as an auto-exposing camera would.

    Every real panorama has this: the camera re-meters as it pans, so adjacent
    frames differ in brightness and a naive paste leaves visible bands. It is
    the problem gain compensation exists for.
    """
    generator = np.random.default_rng(seed)
    adjusted = []
    for view in views.views:
        gain = float(np.exp(generator.uniform(-spread, spread)))
        image = np.clip(view.image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        adjusted.append(View(image, view.homography, view.index))
    return ViewSet(tuple(adjusted), views.scene, views.kind)


def add_noise(views: ViewSet, sigma: float, *, seed: int = 0) -> ViewSet:
    if sigma <= 0.0:
        return views
    generator = np.random.default_rng(seed)
    noisy = []
    for view in views.views:
        grain = generator.normal(0.0, sigma, view.image.shape)
        image = np.clip(view.image.astype(np.float32) + grain, 0, 255).astype(np.uint8)
        noisy.append(View(image, view.homography, view.index))
    return ViewSet(tuple(noisy), views.scene, views.kind)


SCENES = {
    "rotating": rotating_views,
    "planar": planar_views,
    "parallax": parallax_views,
}


def build_views(
    kind: str = "rotating",
    *,
    count: int = 4,
    width: int = 640,
    height: int = 480,
    seed: int = 0,
    noise: float = 0.0,
    exposure: float = 0.0,
    scene_scale: float = 3.0,
    **kwargs: float,
) -> ViewSet:
    """Render a named set of overlapping views."""
    if kind not in SCENES:
        raise ConfigurationError(f"scene must be one of {sorted(SCENES)}")
    scene = texture(
        int(width * scene_scale), int(height * scene_scale), seed=seed
    )
    views = SCENES[kind](scene, count=count, width=width, height=height, **kwargs)  # type: ignore[operator]
    if exposure > 0.0:
        views = apply_exposure(views, spread=exposure, seed=seed)
    if noise > 0.0:
        views = add_noise(views, noise, seed=seed)
    return views
