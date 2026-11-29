"""A textured 3D scene rendered through a known camera path.

Visual odometry is hard to check against a webcam, because nothing tells you
where the camera really went. Rendering the sequence instead gives an exact
pose for every frame, so "the trajectory looks about right" becomes a number.

**Why the scene is a corridor and not a wall.** Recovering relative pose from
an essential matrix fails on a *planar* scene. With every point on one plane,
the correspondences are explained exactly by a homography, the essential matrix
is no longer determined by the data, and the five-point solver returns
confident nonsense. This is a real degeneracy, not an implementation detail --
pointing a monocular VO system at a flat wall is one of the standard ways to
break it.

So the world is a corridor: two side walls, a floor, a ceiling and a back wall,
at genuinely different depths. The README has the measurement of what happens
when you use a single plane instead.

**Why the textures are noise.** ORB finds corners. A smooth gradient has none,
and a repeating pattern produces matches that are confidently wrong. Band-pass
noise -- random values, blurred a little, stretched back to full contrast --
gives dense, locally distinctive corners, which is what a real brick wall or
carpet provides and what a synthetic test needs to be fair.

Rendering is painter's algorithm: sort the planes far to near and warp each one
into the frame through the homography its projected corners define. Planes here
never interpenetrate, so a depth sort is exact and a per-pixel z-buffer would
buy nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import Camera, invert_pose, look_at, pose_matrix
from .errors import ConfigurationError


def texture(
    width: int = 512,
    height: int = 512,
    *,
    seed: int = 0,
    blur: int = 3,
    contrast: float = 1.0,
    density: float = 0.00035,
) -> np.ndarray:
    """A surface ORB can actually track: scattered distinctive marks.

    The obvious synthetic texture is band-pass noise, and it does not work. It
    is corner-rich -- ORB happily returns its full budget of keypoints -- but
    the corners are not *distinctive*. Every patch of filtered noise looks
    much like every other, so each descriptor's best match is barely closer
    than its second best, and the ratio test, doing exactly its job, throws
    nearly all of them away. Measured on a pair of frames 0.3 m apart: median
    best-match distance 70 bits of 256, median ratio 0.93, two matches
    surviving out of two thousand keypoints.

    What ORB needs is **landmarks**: marks that differ from one another, at a
    range of sizes, so a descriptor has something to say. Scattered blobs and
    bars of varying size and brightness over a mild noise background give that,
    and they are also closer to a real scene, where features come from objects
    rather than from grain.

    `density` is marks per pixel of area, so a long wall gets proportionally
    more of them and feature density stays uniform across the scene.
    """
    generator = np.random.default_rng(seed)
    base = generator.normal(0.0, 1.0, (height, width)).astype(np.float32)
    if blur > 0:
        size = 2 * int(blur) + 1
        base = cv2.GaussianBlur(base, (size, size), 0)
    spread = float(base.std())
    base = base / spread if spread > 1e-6 else np.zeros_like(base)
    image = 128.0 + 18.0 * contrast * base

    marks = int(max(12, density * width * height))
    smallest = max(2, int(0.004 * min(width, height)))
    largest = max(smallest + 2, int(0.03 * min(width, height)))
    for _ in range(marks):
        x = int(generator.integers(0, width))
        y = int(generator.integers(0, height))
        radius = int(generator.integers(smallest, largest))
        level = float(generator.uniform(0, 255))
        if generator.random() < 0.45:
            cv2.circle(image, (x, y), radius, level, -1, cv2.LINE_AA)
        else:
            angle = float(generator.uniform(0, 180))
            box = ((x, y), (radius * 2.0, radius * generator.uniform(0.4, 1.6)), angle)
            cv2.fillConvexPoly(
                image, cv2.boxPoints(box).astype(np.int32), level, cv2.LINE_AA
            )
    # A touch of blur keeps the marks from aliasing into different shapes when
    # the plane is seen small, which is what makes a feature repeatable.
    image = cv2.GaussianBlur(image, (3, 3), 0)
    return np.clip(image, 0, 255).astype(np.uint8)


@dataclass(frozen=True, slots=True)
class Plane:
    """A textured quadrilateral in the world.

    `corners` are the four 3D corners in the order that matches the texture's
    top-left, top-right, bottom-right, bottom-left.
    """

    corners: np.ndarray  # (4, 3) float64
    image: np.ndarray

    @property
    def centroid(self) -> np.ndarray:
        return self.corners.mean(axis=0)


@dataclass(frozen=True, slots=True)
class Frame:
    """One rendered image and the pose it was rendered from."""

    image: np.ndarray
    pose: np.ndarray  # 4x4 camera-to-world
    index: int = 0

    @property
    def position(self) -> np.ndarray:
        return self.pose[:3, 3].copy()


@dataclass(frozen=True, slots=True)
class World:
    """A set of textured planes and the camera that sees them."""

    planes: tuple[Plane, ...]
    camera: Camera
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

    def render(self, pose: np.ndarray, *, index: int = 0) -> Frame:
        """Render the world from a camera-to-world pose."""
        image = np.full((self.camera.height, self.camera.width), 110, dtype=np.uint8)
        world_to_camera = invert_pose(pose)
        ordered = sorted(
            self.planes,
            key=lambda plane: -float(
                (world_to_camera[:3, :3] @ plane.centroid + world_to_camera[:3, 3])[2]
            ),
        )
        for plane in ordered:
            _draw_plane(image, plane, world_to_camera, self.camera)
        return Frame(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), pose.copy(), index)

    def visible_points(self, pose: np.ndarray) -> np.ndarray:
        """Scene points that project inside the frame, for map comparisons."""
        if self.points.size == 0:
            return np.zeros((0, 3))
        world_to_camera = invert_pose(pose)
        local = (world_to_camera[:3, :3] @ self.points.T).T + world_to_camera[:3, 3]
        in_front = local[:, 2] > 1e-6
        return self.points[in_front]


NEAR_PLANE = 0.05


def _clip_near(points: np.ndarray, near: float = NEAR_PLANE) -> np.ndarray:
    """Clip a camera-space polygon against the near plane z = near.

    Needed because the corridor walls run past the camera on both sides, so
    most frames contain planes with corners *behind* the lens. Projecting those
    corners divides by a negative depth and lands them, mirrored, somewhere in
    front -- which paints the wall across the frame as a smear of texture that
    ORB happily finds hundreds of features in. Dropping any plane with a corner
    behind the camera is no better: the side walls would simply vanish, leaving
    one distant wall, and the scene would be the planar degenerate case the
    corridor exists to avoid.

    Clipping first is the only option that keeps the geometry honest. One
    Sutherland-Hodgman pass against a single plane is all it takes.
    """
    if len(points) == 0:
        return points
    output: list[np.ndarray] = []
    count = len(points)
    for index in range(count):
        current = points[index]
        following = points[(index + 1) % count]
        current_in = current[2] >= near
        following_in = following[2] >= near
        if current_in:
            output.append(current)
        if current_in != following_in:
            # The edge crosses the near plane; add the crossing point.
            span = following[2] - current[2]
            if abs(span) > 1e-12:
                alpha = (near - current[2]) / span
                output.append(current + alpha * (following - current))
    return np.array(output) if output else np.zeros((0, 3))


def _plane_homography(
    plane: Plane, world_to_camera: np.ndarray, camera: Camera
) -> np.ndarray | None:
    """The exact texture-to-image homography for a plane.

    Deriving this from the plane's own parametrisation, rather than from four
    projected corners, is what makes clipping possible: it stays valid over the
    whole plane even where the corners are behind the camera and cannot be
    projected at all.

    A texture coordinate (u, v) names the world point `origin + u*E1 + v*E2`,
    so the image point is

        K * (R*(origin + u*E1 + v*E2) + t)
      = K * [R*E1 | R*E2 | R*origin + t] * (u, v, 1)

    which is a 3x3 homography read straight off that bracket.
    """
    height, width = plane.image.shape[:2]
    origin = plane.corners[0]
    edge_u = (plane.corners[1] - plane.corners[0]) / max(1.0, width - 1.0)
    edge_v = (plane.corners[3] - plane.corners[0]) / max(1.0, height - 1.0)
    rotation = world_to_camera[:3, :3]
    translation = world_to_camera[:3, 3]
    basis = np.column_stack(
        [rotation @ edge_u, rotation @ edge_v, rotation @ origin + translation]
    )
    matrix = camera.matrix @ basis
    if abs(float(np.linalg.det(matrix))) < 1e-12:
        return None
    return matrix


def _draw_plane(
    image: np.ndarray, plane: Plane, world_to_camera: np.ndarray, camera: Camera
) -> None:
    local = (world_to_camera[:3, :3] @ plane.corners.T).T + world_to_camera[:3, 3]
    visible = _clip_near(local)
    if len(visible) < 3:
        return
    pixels = (camera.matrix @ visible.T).T
    polygon = (pixels[:, :2] / pixels[:, 2:3]).astype(np.float32)
    if not np.all(np.isfinite(polygon)):
        return
    # A plane seen edge-on projects to a sliver worth no pixels.
    if cv2.contourArea(polygon) < 16.0:
        return
    matrix = _plane_homography(plane, world_to_camera, camera)
    if matrix is None:
        return
    try:
        warped = cv2.warpPerspective(
            plane.image,
            matrix,
            (camera.width, camera.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    except cv2.error:
        return
    mask = np.zeros((camera.height, camera.width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, polygon.astype(np.int32), 255)
    np.copyto(image, warped, where=mask.astype(bool))


TEXELS_PER_METRE = 56.0
MAX_TEXTURE_SIDE = 2048


def textured_plane(corners: np.ndarray, *, seed: int, texels: float = TEXELS_PER_METRE) -> Plane:
    """Build a plane whose texture has square texels in world units.

    Giving every plane the same square texture is the obvious thing to do and
    looks wrong immediately: a corridor wall 32 m long and 3 m high stretches
    its texture more than tenfold along its length, and the rendered frame is
    full of long smears rather than texture. Those smears are worse than ugly.
    ORB finds its corners along them, and a smeared corner slides as the camera
    moves, which is exactly the correlated error a feature matcher cannot
    detect and the pose solver cannot tolerate.

    Sizing each texture from the plane's real dimensions keeps texel density
    uniform across the whole scene, so a feature looks the same whichever
    surface it sits on.
    """
    corners = np.asarray(corners, dtype=np.float64)
    span_u = float(np.linalg.norm(corners[1] - corners[0]))
    span_v = float(np.linalg.norm(corners[3] - corners[0]))
    width = int(np.clip(round(span_u * texels), 32, MAX_TEXTURE_SIDE))
    height = int(np.clip(round(span_v * texels), 32, MAX_TEXTURE_SIDE))
    return Plane(corners, texture(width, height, seed=seed))


def corridor_world(
    camera: Camera,
    *,
    width: float = 4.0,
    height: float = 3.0,
    length: float = 30.0,
    behind: float = 2.0,
    seed: int = 0,
    planar: bool = False,
) -> World:
    """A corridor: side walls, floor, ceiling and a back wall.

    With `planar=True` only the back wall is built, which makes the scene
    degenerate for essential-matrix estimation. That is not a bug to be fixed
    but the control case for the experiment -- see the README.
    """
    if width <= 0.0 or height <= 0.0 or length <= 0.0:
        raise ConfigurationError("corridor dimensions must be positive")
    half_width = width / 2.0
    half_height = height / 2.0
    far = length
    near = -abs(behind)

    back = textured_plane(
        np.array(
            [
                [-half_width, -half_height, far],
                [half_width, -half_height, far],
                [half_width, half_height, far],
                [-half_width, half_height, far],
            ]
        ),
        seed=seed,
    )
    if planar:
        return World((back,), camera)

    left = textured_plane(
        np.array(
            [
                [-half_width, -half_height, far],
                [-half_width, -half_height, near],
                [-half_width, half_height, near],
                [-half_width, half_height, far],
            ]
        ),
        seed=seed + 17,
    )
    right = textured_plane(
        np.array(
            [
                [half_width, -half_height, near],
                [half_width, -half_height, far],
                [half_width, half_height, far],
                [half_width, half_height, near],
            ]
        ),
        seed=seed + 34,
    )
    floor = textured_plane(
        np.array(
            [
                [-half_width, half_height, near],
                [half_width, half_height, near],
                [half_width, half_height, far],
                [-half_width, half_height, far],
            ]
        ),
        seed=seed + 51,
    )
    ceiling = textured_plane(
        np.array(
            [
                [-half_width, -half_height, far],
                [half_width, -half_height, far],
                [half_width, -half_height, near],
                [-half_width, -half_height, near],
            ]
        ),
        seed=seed + 68,
    )
    return World((back, left, right, floor, ceiling), camera)


# --------------------------------------------------------------------------
# Camera paths
# --------------------------------------------------------------------------


def straight_path(frames: int = 60, *, step: float = 0.12, start: float = 0.0) -> list[np.ndarray]:
    """Drive forward down the corridor, looking straight ahead."""
    poses = []
    for index in range(frames):
        z = start + index * step
        poses.append(look_at(np.array([0.0, 0.0, z]), np.array([0.0, 0.0, z + 1.0])))
    return poses


def curved_path(
    frames: int = 60, *, step: float = 0.12, sway: float = 0.6, turns: float = 1.0
) -> list[np.ndarray]:
    """Move forward while swaying sideways and turning to follow the motion.

    More interesting than a straight line, because translation and rotation are
    both non-trivial: a pipeline that silently ignores rotation still looks
    right on a straight path.
    """
    poses = []
    for index in range(frames):
        phase = 2.0 * np.pi * turns * index / max(1, frames - 1)
        z = index * step
        x = sway * np.sin(phase)
        ahead_z = z + 1.0
        ahead_x = sway * np.sin(phase + 0.35)
        poses.append(
            look_at(np.array([x, 0.0, z]), np.array([ahead_x, 0.0, ahead_z]))
        )
    return poses


def orbit_path(
    frames: int = 60, *, radius: float = 1.2, centre_z: float = 10.0, arc: float = 0.5
) -> list[np.ndarray]:
    """Arc around a point, always facing it.

    The hardest of the three for a monocular pipeline, because the baseline
    between consecutive frames is small relative to the scene depth.

    The radius is kept inside the corridor's half-width on purpose. A wider
    orbit walks the camera through the wall, which produces frames of nothing
    and loses tracking -- a property of the test scene rather than of the
    odometry, and a confusing thing to measure.
    """
    poses = []
    centre = np.array([0.0, 0.0, centre_z])
    for index in range(frames):
        angle = 2.0 * np.pi * arc * index / max(1, frames - 1)
        position = centre + np.array([radius * np.sin(angle), 0.0, -radius * np.cos(angle)])
        poses.append(look_at(position, centre))
    return poses


def accelerating_path(
    frames: int = 60, *, slow: float = 0.04, fast: float = 0.40
) -> list[np.ndarray]:
    """Drive forward, speeding up steadily from `slow` to `fast` per frame.

    The path that makes relative-scale recovery mean something. Every other
    path here moves at a constant speed, where giving each step unit length
    happens to be exactly right -- so a pipeline that cannot recover scale
    scores just as well as one that can, and the feature looks pointless.

    Here the last step is ten times the first. A unit-length-per-step
    trajectory has to draw them the same, so it gets the *shape* of the path
    wrong no matter how good the rotations are.
    """
    poses = []
    z = 0.0
    for index in range(frames):
        poses.append(look_at(np.array([0.0, 0.0, z]), np.array([0.0, 0.0, z + 1.0])))
        fraction = index / max(1, frames - 1)
        z += slow + (fast - slow) * fraction
    return poses


def rotation_only_path(frames: int = 40, *, degrees: float = 30.0) -> list[np.ndarray]:
    """Spin on the spot: the other classic degeneracy.

    With no translation there is no parallax, no baseline, and the essential
    matrix has nothing to estimate a direction from. A pipeline that does not
    notice reports a confident translation that is pure noise.
    """
    poses = []
    for index in range(frames):
        angle = np.radians(degrees) * index / max(1, frames - 1)
        target = np.array([np.sin(angle), 0.0, np.cos(angle)]) * 5.0
        poses.append(look_at(np.zeros(3), target))
    return poses


PATHS = {
    "straight": straight_path,
    "curved": curved_path,
    "orbit": orbit_path,
    "accelerating": accelerating_path,
    "rotation": rotation_only_path,
}


def render_sequence(
    world: World, poses: list[np.ndarray], *, noise: float = 0.0, seed: int = 0
) -> list[Frame]:
    """Render every pose, optionally adding sensor noise."""
    generator = np.random.default_rng(seed)
    frames = []
    for index, pose in enumerate(poses):
        frame = world.render(pose, index=index)
        image = frame.image
        if noise > 0.0:
            grain = generator.normal(0.0, noise, image.shape)
            image = np.clip(image.astype(np.float32) + grain, 0, 255).astype(np.uint8)
        frames.append(Frame(image, frame.pose, index))
    return frames


def build_sequence(
    *,
    path: str = "curved",
    frames: int = 60,
    camera: Camera | None = None,
    seed: int = 0,
    noise: float = 0.0,
    planar: bool = False,
    **path_kwargs: float,
) -> tuple[World, list[Frame]]:
    """Make a world and render a named camera path through it."""
    if path not in PATHS:
        raise ConfigurationError(f"path must be one of {sorted(PATHS)}")
    camera = camera or Camera.from_fov(640, 480, 70.0)
    world = corridor_world(camera, seed=seed, planar=planar)
    poses = PATHS[path](frames, **path_kwargs)  # type: ignore[operator]
    return world, render_sequence(world, poses, noise=noise, seed=seed)
