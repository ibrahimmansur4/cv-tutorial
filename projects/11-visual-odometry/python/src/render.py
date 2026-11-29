"""Draw the trajectory, the sparse map and the per-frame overlay.

Plotted with OpenCV rather than a charting library, which keeps the dependency
list at NumPy and OpenCV and means the trajectory view can be a live window
beside the video rather than something produced after the run.

The map is drawn as a **bird's-eye view**: the world's x-z plane, looking down.
For a camera moving through a scene that is the informative projection -- it
shows where the camera went and how the structure is laid out around it, while
a view down the z axis would mostly show the inside of the corridor wall.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
BACKGROUND = (22, 22, 24)
GRID_COLOR = (48, 48, 52)
ESTIMATE_COLOR = (90, 220, 120)
TRUTH_COLOR = (90, 170, 255)
POINT_COLOR = (120, 120, 130)
TEXT_COLOR = (238, 238, 238)
MUTED_COLOR = (150, 150, 155)
LOST_COLOR = (80, 120, 255)


@dataclass(frozen=True, slots=True)
class Viewport:
    """Maps world x-z metres onto image pixels.

    Built once from the full extent of whatever is being drawn, so the plot
    neither crawls into a corner nor rescales every frame -- a trajectory view
    that keeps changing scale is impossible to read while it is running.
    """

    centre: tuple[float, float]
    scale: float
    width: int
    height: int

    def project(self, points: np.ndarray) -> np.ndarray:
        """World (x, y, z) to pixels, using x across and z up the image."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        x = (points[:, 0] - self.centre[0]) * self.scale + self.width / 2.0
        # z grows away from the camera, and the image's y axis grows downward,
        # so z is negated to keep "further away" at the top of the plot.
        y = -(points[:, 2] - self.centre[1]) * self.scale + self.height / 2.0
        return np.column_stack([x, y])

    @classmethod
    def fit(
        cls,
        clouds: list[np.ndarray],
        width: int = 640,
        height: int = 640,
        margin: float = 0.12,
    ) -> "Viewport":
        usable = [np.asarray(c).reshape(-1, 3) for c in clouds if c is not None and len(c)]
        if not usable:
            return cls((0.0, 0.0), 40.0, width, height)
        stacked = np.vstack(usable)
        min_x, max_x = float(stacked[:, 0].min()), float(stacked[:, 0].max())
        min_z, max_z = float(stacked[:, 2].min()), float(stacked[:, 2].max())
        centre = ((min_x + max_x) / 2.0, (min_z + max_z) / 2.0)
        span_x = max(max_x - min_x, 1e-3)
        span_z = max(max_z - min_z, 1e-3)
        scale = min(width / span_x, height / span_z) * (1.0 - 2.0 * margin)
        return cls(centre, max(scale, 1e-6), width, height)


def _grid(canvas: np.ndarray, view: Viewport, step: float = 1.0) -> None:
    """One-metre grid lines, so the plot has a readable sense of scale."""
    if view.scale * step < 8.0:
        step = max(step, 8.0 / view.scale)
    half_x = view.width / (2.0 * view.scale)
    half_z = view.height / (2.0 * view.scale)
    start_x = np.floor((view.centre[0] - half_x) / step) * step
    start_z = np.floor((view.centre[1] - half_z) / step) * step
    for index in range(int(2 * half_x / step) + 2):
        world_x = start_x + index * step
        pixel = view.project(np.array([[world_x, 0.0, view.centre[1]]]))[0]
        cv2.line(canvas, (int(pixel[0]), 0), (int(pixel[0]), view.height), GRID_COLOR, 1)
    for index in range(int(2 * half_z / step) + 2):
        world_z = start_z + index * step
        pixel = view.project(np.array([[view.centre[0], 0.0, world_z]]))[0]
        cv2.line(canvas, (0, int(pixel[1])), (view.width, int(pixel[1])), GRID_COLOR, 1)


def _polyline(
    canvas: np.ndarray, view: Viewport, points: np.ndarray, colour, thickness: int = 2
) -> None:
    if len(points) < 2:
        return
    pixels = view.project(points).astype(np.int32)
    cv2.polylines(canvas, [pixels.reshape(-1, 1, 2)], False, colour, thickness, cv2.LINE_AA)


def draw_map(
    estimate: np.ndarray,
    *,
    truth: np.ndarray | None = None,
    points: np.ndarray | None = None,
    width: int = 640,
    height: int = 640,
    view: Viewport | None = None,
    title: str = "",
    lost: list[int] | None = None,
) -> np.ndarray:
    """Bird's-eye plot of the trajectory, optionally with truth and map points."""
    canvas = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    clouds = [estimate]
    if truth is not None:
        clouds.append(truth)
    if points is not None and len(points):
        # Trim the long tail of badly-triangulated points before fitting the
        # view, or one stray point at 200 m squeezes the trajectory to a dot.
        clouds.append(_trimmed(points))
    view = view or Viewport.fit(clouds, width, height)
    _grid(canvas, view)

    if points is not None and len(points):
        pixels = view.project(_trimmed(points)).astype(np.int32)
        inside = (
            (pixels[:, 0] >= 0)
            & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < height)
        )
        for x, y in pixels[inside]:
            canvas[y, x] = POINT_COLOR

    if truth is not None:
        _polyline(canvas, view, truth, TRUTH_COLOR, 2)
    _polyline(canvas, view, estimate, ESTIMATE_COLOR, 2)

    if lost:
        for index in lost:
            if 0 <= index < len(estimate):
                pixel = view.project(estimate[index : index + 1])[0]
                cv2.drawMarker(
                    canvas,
                    (int(pixel[0]), int(pixel[1])),
                    LOST_COLOR,
                    cv2.MARKER_TILTED_CROSS,
                    8,
                    1,
                )

    if len(estimate):
        last = view.project(estimate[-1:])[0]
        cv2.circle(canvas, (int(last[0]), int(last[1])), 5, ESTIMATE_COLOR, -1, cv2.LINE_AA)

    legend = [("estimate", ESTIMATE_COLOR)]
    if truth is not None:
        legend.append(("ground truth", TRUTH_COLOR))
    if points is not None and len(points):
        legend.append(("map points", POINT_COLOR))
    for row, (label, colour) in enumerate(legend):
        y = height - 14 - 18 * (len(legend) - 1 - row)
        cv2.line(canvas, (14, y - 4), (34, y - 4), colour, 2, cv2.LINE_AA)
        cv2.putText(canvas, label, (42, y), FONT, 0.45, MUTED_COLOR, 1, cv2.LINE_AA)

    if title:
        cv2.putText(canvas, title, (14, 26), FONT, 0.55, TEXT_COLOR, 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"{1.0 / view.scale * 100:.0f} cm/px",
        (width - 110, height - 14),
        FONT,
        0.42,
        MUTED_COLOR,
        1,
        cv2.LINE_AA,
    )
    return canvas


def _trimmed(points: np.ndarray, percentile: float = 98.0) -> np.ndarray:
    """Drop the furthest few points, which are triangulation noise.

    Points from nearly-parallel rays land at enormous, meaningless depths. They
    are a small fraction of the cloud but they dominate any automatic scaling,
    so the plot is fitted to the bulk of the map instead.
    """
    points = np.asarray(points).reshape(-1, 3)
    if len(points) < 20:
        return points
    distance = np.linalg.norm(points, axis=1)
    cutoff = np.percentile(distance, percentile)
    kept = points[distance <= cutoff]
    return kept if len(kept) else points


def draw_frame_overlay(
    image: np.ndarray,
    result,
    *,
    fps: float = 0.0,
    total: int = 0,
    show_tracks: bool = True,
) -> np.ndarray:
    """Annotate a video frame with its features and tracking state."""
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    relative = getattr(result, "relative", None)
    if show_tracks and relative is not None and len(relative.matches):
        matches = relative.matches
        inliers = relative.inliers
        for index in range(len(matches)):
            start = tuple(np.round(matches.source[index]).astype(int))
            end = tuple(np.round(matches.target[index]).astype(int))
            colour = ESTIMATE_COLOR if inliers[index] else (70, 70, 90)
            cv2.line(canvas, start, end, colour, 1, cv2.LINE_AA)
            cv2.circle(canvas, end, 2, colour, -1, cv2.LINE_AA)

    lines = [
        f"frame {result.index}" + (f"/{total}" if total else ""),
        f"matches {result.matches}  inliers {result.inliers}",
    ]
    if relative is not None:
        lines.append(f"parallax {relative.parallax:.1f} px  H {relative.homography_ratio:.2f}")
    if fps:
        lines.append(f"{fps:.1f} fps")
    if not result.tracked:
        lines.append(f"LOST: {result.note}")
    elif relative is not None and relative.planar:
        lines.append("scene looks planar: pose may be unreliable")

    for row, text in enumerate(lines):
        colour = LOST_COLOR if text.startswith("LOST") else TEXT_COLOR
        _plate(canvas, text, (8, 24 + 22 * row), colour)
    return canvas


def _plate(image: np.ndarray, text: str, origin: tuple[int, int], colour) -> None:
    """Text on a dark plate, so it stays readable over any frame."""
    (width, height), baseline = cv2.getTextSize(text, FONT, 0.5, 1)
    x, y = origin
    top = max(0, y - height - baseline)
    bottom = min(image.shape[0], y + baseline)
    right = min(image.shape[1], x + width + 10)
    if right <= x or bottom <= top:
        return
    patch = image[top:bottom, x:right]
    plate = np.full_like(patch, BACKGROUND)
    cv2.addWeighted(plate, 0.65, patch, 0.35, 0.0, dst=patch)
    cv2.putText(image, text, (x + 5, y - 2), FONT, 0.5, colour, 1, cv2.LINE_AA)


def side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Join the video frame and the map into one window."""
    height = max(left.shape[0], right.shape[0])

    def pad(image: np.ndarray) -> np.ndarray:
        if image.shape[0] == height:
            return image
        padding = np.full(
            (height - image.shape[0], image.shape[1], 3), BACKGROUND, dtype=np.uint8
        )
        return np.vstack([image, padding])

    return np.hstack([pad(left), pad(right)])
