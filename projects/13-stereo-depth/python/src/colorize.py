"""Turn disparity and depth maps into pictures.

**Why not just normalise and show it as grey.** A disparity map scaled to 0-255
hides exactly what matters. Unmatched pixels become black and so do the most
distant surfaces, so "no answer" and "far away" look identical; and grey levels
make a 2-pixel error invisible while a false-colour map makes it a visible band.

So: unmatched pixels are drawn in a flat neutral colour that appears nowhere in
the ramp, and everything else gets a perceptually ordered colour map. The scale
is quoted in the corner, because a false-colour image without a scale is
decoration.
"""

from __future__ import annotations

import cv2
import numpy as np

from .errors import ConfigurationError

FONT = cv2.FONT_HERSHEY_SIMPLEX
NO_MATCH = (40, 40, 44)
TEXT = (245, 245, 245)
PANEL = (24, 24, 26)

COLORMAPS = {
    "turbo": cv2.COLORMAP_TURBO,
    "magma": cv2.COLORMAP_MAGMA,
    "inferno": cv2.COLORMAP_INFERNO,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "jet": cv2.COLORMAP_JET,
}


def colorize_disparity(
    disparity: np.ndarray,
    *,
    low: float | None = None,
    high: float | None = None,
    colormap: str = "turbo",
) -> np.ndarray:
    """False-colour a disparity map, leaving unmatched pixels neutral.

    The range is taken from the data unless given. Fixing it explicitly is what
    makes two maps comparable: auto-scaling each one separately makes a map with
    a smaller depth range look identical to one with a larger one.
    """
    if colormap not in COLORMAPS:
        raise ConfigurationError(f"colormap must be one of {sorted(COLORMAPS)}")
    disparity = np.asarray(disparity, dtype=np.float32)
    valid = disparity > 0.0
    if not valid.any():
        return np.full((*disparity.shape, 3), NO_MATCH, dtype=np.uint8)
    bottom = float(disparity[valid].min()) if low is None else low
    top = float(disparity[valid].max()) if high is None else high
    if top - bottom < 1e-6:
        top = bottom + 1.0
    scaled = np.clip((disparity - bottom) / (top - bottom), 0.0, 1.0)
    coloured = cv2.applyColorMap((scaled * 255).astype(np.uint8), COLORMAPS[colormap])
    coloured[~valid] = NO_MATCH
    return coloured


def colorize_depth(
    depth: np.ndarray,
    *,
    low: float | None = None,
    high: float | None = None,
    colormap: str = "turbo",
    invert: bool = True,
) -> np.ndarray:
    """False-colour a depth map in metres.

    Inverted by default so near is warm and far is cool, matching the disparity
    view and the way people read depth images.
    """
    depth = np.asarray(depth, dtype=np.float32)
    valid = depth > 0.0
    if not valid.any():
        return np.full((*depth.shape, 3), NO_MATCH, dtype=np.uint8)
    bottom = float(np.percentile(depth[valid], 2)) if low is None else low
    top = float(np.percentile(depth[valid], 98)) if high is None else high
    if top - bottom < 1e-6:
        top = bottom + 1.0
    scaled = np.clip((depth - bottom) / (top - bottom), 0.0, 1.0)
    if invert:
        scaled = 1.0 - scaled
    coloured = cv2.applyColorMap((scaled * 255).astype(np.uint8), COLORMAPS[colormap])
    coloured[~valid] = NO_MATCH
    return coloured


def error_map(
    estimate: np.ndarray, truth: np.ndarray, *, limit: float = 4.0
) -> np.ndarray:
    """Where the estimate went wrong, and by how much.

    Three states are distinguished because they mean different things: correct,
    wrong, and unanswered. A plain difference image conflates the last two,
    which is how an algorithm that simply declines to answer comes to look
    accurate.
    """
    estimate = np.asarray(estimate, dtype=np.float32)
    truth = np.asarray(truth, dtype=np.float32)
    answered = (estimate > 0.0) & (truth > 0.0)
    error = np.zeros(estimate.shape, dtype=np.float32)
    error[answered] = np.abs(estimate[answered] - truth[answered])
    scaled = np.clip(error / max(limit, 1e-6), 0.0, 1.0)
    coloured = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    coloured[~answered] = NO_MATCH
    return coloured


def label(image: np.ndarray, text: str, *, origin: tuple[int, int] = (10, 26)) -> np.ndarray:
    """Caption an image on a translucent plate."""
    canvas = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    canvas = canvas.copy()
    (width, height), baseline = cv2.getTextSize(text, FONT, 0.55, 1)
    x, y = origin
    top = max(0, y - height - baseline - 2)
    bottom = min(canvas.shape[0], y + baseline)
    right = min(canvas.shape[1], x + width + 12)
    if right > x and bottom > top:
        patch = canvas[top:bottom, x:right]
        plate = np.full_like(patch, PANEL)
        cv2.addWeighted(plate, 0.7, patch, 0.3, 0.0, dst=patch)
    cv2.putText(canvas, text, (x + 6, y - 3), FONT, 0.55, TEXT, 1, cv2.LINE_AA)
    return canvas


def scale_bar(
    image: np.ndarray, low: float, high: float, unit: str = "px", *, colormap: str = "turbo"
) -> np.ndarray:
    """Draw the colour ramp and its end values along the bottom."""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    bar_height = max(10, height // 28)
    margin = max(8, width // 60)
    bar_width = max(60, width // 3)
    ramp = np.linspace(0, 255, bar_width, dtype=np.uint8)
    ramp = np.repeat(ramp.reshape(1, -1), bar_height, axis=0)
    coloured = cv2.applyColorMap(ramp, COLORMAPS.get(colormap, cv2.COLORMAP_TURBO))
    top = height - bar_height - margin - 16
    canvas[top : top + bar_height, margin : margin + bar_width] = coloured
    cv2.putText(
        canvas, f"{low:.0f}{unit}", (margin, top + bar_height + 14), FONT, 0.42, TEXT, 1, cv2.LINE_AA
    )
    text = f"{high:.0f}{unit}"
    (text_width, _), _ = cv2.getTextSize(text, FONT, 0.42, 1)
    cv2.putText(
        canvas,
        text,
        (margin + bar_width - text_width, top + bar_height + 14),
        FONT,
        0.42,
        TEXT,
        1,
        cv2.LINE_AA,
    )
    return canvas


def grid(panels: list[np.ndarray], columns: int = 2) -> np.ndarray:
    """Tile images into one figure, padding to a common size."""
    if not panels:
        raise ConfigurationError("nothing to tile")
    height = max(panel.shape[0] for panel in panels)
    width = max(panel.shape[1] for panel in panels)

    def pad(panel: np.ndarray) -> np.ndarray:
        canvas = np.full((height, width, 3), PANEL, dtype=np.uint8)
        source = panel if panel.ndim == 3 else cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
        canvas[: source.shape[0], : source.shape[1]] = source
        return canvas

    padded = [pad(panel) for panel in panels]
    rows = []
    for start in range(0, len(padded), columns):
        row = padded[start : start + columns]
        while len(row) < columns:
            row.append(np.full((height, width, 3), PANEL, dtype=np.uint8))
        rows.append(np.hstack(row))
    return np.vstack(rows)
