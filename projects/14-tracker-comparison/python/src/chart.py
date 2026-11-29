"""Draw the comparison charts with OpenCV.

No matplotlib. The project already depends on OpenCV and NumPy, and the charts
it needs -- a few line plots and bar charts -- are a few hundred lines of
drawing. Keeping the dependency list at two also means the figures can be
rendered inside the same loop that produces the comparison video.

**Palette.** Categorical hues are assigned in a fixed order and never cycled,
so a tracker keeps its colour whichever subset of trackers is being shown --
filtering the set must not repaint the survivors. The eight slots are a
validated sequence: worst adjacent colour-vision-deficient separation ΔE 9.1,
worst normal-vision separation ΔE 19.6, both above their floors. Several slots
fall below 3:1 contrast against the surface, which is why **every series also
carries a direct label and a legend entry** -- identity is never carried by
colour alone.

**One axis, always.** Frame rate and accuracy are not plotted against a shared
vertical scale however tempting it is; they are different measures with
different units, and a dual-axis chart lets the author choose the story by
choosing the scaling. They get separate panels.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .errors import ConfigurationError

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Light surface and ink, from the validated reference palette.
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#8a8982"
GRID = "#e4e3df"
AXIS = "#b8b7b1"

# Categorical slots, in fixed order. Never cycled, never reordered.
SERIES = (
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
)


def bgr(colour: str) -> tuple[int, int, int]:
    """Hex to the BGR tuple OpenCV wants."""
    value = colour.lstrip("#")
    if len(value) != 6:
        raise ConfigurationError(f"not a hex colour: {colour}")
    red, green, blue = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return blue, green, red


def series_colour(index: int) -> tuple[int, int, int]:
    """The categorical slot for a series index.

    Beyond eight series the right answer is to fold the rest into "other" or to
    use small multiples, not to generate a ninth hue -- a generated hue has no
    guarantee of separating from the eight that were validated. Raising here
    makes that a decision rather than a silent degradation.
    """
    if index >= len(SERIES):
        raise ConfigurationError(
            f"only {len(SERIES)} categorical colours are validated; "
            "show fewer series, or group the rest"
        )
    return bgr(SERIES[index])


@dataclass(frozen=True, slots=True)
class Axes:
    """A plotting area inside an image, and the data range it shows."""

    left: int
    top: int
    width: int
    height: int
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def point(self, x: float, y: float) -> tuple[int, int]:
        span_x = max(self.x_max - self.x_min, 1e-9)
        span_y = max(self.y_max - self.y_min, 1e-9)
        px = self.left + (x - self.x_min) / span_x * self.width
        py = self.top + self.height - (y - self.y_min) / span_y * self.height
        return int(round(px)), int(round(py))


def _canvas(width: int, height: int) -> np.ndarray:
    return np.full((height, width, 3), bgr(SURFACE), dtype=np.uint8)


def _text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    colour: str = TEXT_SECONDARY,
    scale: float = 0.44,
    thickness: int = 1,
    anchor: str = "left",
) -> None:
    (text_width, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = origin
    if anchor == "right":
        x -= text_width
    elif anchor == "centre":
        x -= text_width // 2
    cv2.putText(image, text, (x, y), FONT, scale, bgr(colour), thickness, cv2.LINE_AA)


def _frame(
    image: np.ndarray,
    axes: Axes,
    *,
    title: str,
    x_label: str,
    y_label: str,
    x_ticks: list[float],
    y_ticks: list[float],
    x_format: str = "{:.1f}",
    y_format: str = "{:.1f}",
) -> None:
    """Title, recessive grid, axis lines and tick labels."""
    _text(image, title, (axes.left, axes.top - 26), colour=TEXT_PRIMARY, scale=0.6)
    for value in y_ticks:
        _, y = axes.point(axes.x_min, value)
        cv2.line(image, (axes.left, y), (axes.left + axes.width, y), bgr(GRID), 1, cv2.LINE_AA)
        _text(image, y_format.format(value), (axes.left - 10, y + 4), anchor="right", scale=0.4)
    for value in x_ticks:
        x, _ = axes.point(value, axes.y_min)
        cv2.line(
            image, (x, axes.top), (x, axes.top + axes.height), bgr(GRID), 1, cv2.LINE_AA
        )
        _text(
            image, x_format.format(value), (x, axes.top + axes.height + 20),
            anchor="centre", scale=0.4,
        )
    cv2.line(
        image, (axes.left, axes.top + axes.height),
        (axes.left + axes.width, axes.top + axes.height), bgr(AXIS), 1, cv2.LINE_AA,
    )
    cv2.line(
        image, (axes.left, axes.top), (axes.left, axes.top + axes.height),
        bgr(AXIS), 1, cv2.LINE_AA,
    )
    _text(
        image, x_label, (axes.left + axes.width // 2, axes.top + axes.height + 44),
        anchor="centre", scale=0.44, colour=TEXT_SECONDARY,
    )
    _text(image, y_label, (axes.left - 56, axes.top - 8), scale=0.44, colour=TEXT_SECONDARY)


def _legend(
    image: np.ndarray, axes: Axes, labels: list[str], *, columns: int = 3
) -> None:
    """A legend is always present for two or more series.

    Not optional: several palette slots fall below 3:1 contrast against the
    surface, so a reader must be able to recover identity from something other
    than the colour.
    """
    if len(labels) < 2:
        return
    top = axes.top + axes.height + 62
    cell = max(118, axes.width // columns)
    for index, name in enumerate(labels):
        row, column = divmod(index, columns)
        x = axes.left + column * cell
        y = top + row * 22
        cv2.line(image, (x, y - 4), (x + 18, y - 4), series_colour(index), 2, cv2.LINE_AA)
        _text(image, name, (x + 24, y), scale=0.42, colour=TEXT_SECONDARY)


def line_chart(
    curves: list[tuple[str, np.ndarray, np.ndarray]],
    *,
    title: str,
    x_label: str,
    y_label: str,
    width: int = 760,
    height: int = 560,
    x_range: tuple[float, float] = (0.0, 1.0),
    y_range: tuple[float, float] = (0.0, 1.0),
    x_format: str = "{:.1f}",
    annotate: bool = True,
) -> np.ndarray:
    """One line per series, with a legend and selective direct labels."""
    if not curves:
        raise ConfigurationError("a chart needs at least one series")
    image = _canvas(width, height)
    rows = (len(curves) + 2) // 3
    axes = Axes(
        left=86, top=58, width=width - 130, height=height - 150 - 22 * max(0, rows - 1),
        x_min=x_range[0], x_max=x_range[1], y_min=y_range[0], y_max=y_range[1],
    )
    ticks_x = list(np.linspace(x_range[0], x_range[1], 6))
    ticks_y = list(np.linspace(y_range[0], y_range[1], 6))
    _frame(
        image, axes, title=title, x_label=x_label, y_label=y_label,
        x_ticks=ticks_x, y_ticks=ticks_y, x_format=x_format,
    )

    for index, (name, xs, ys) in enumerate(curves):
        colour = series_colour(index)
        points = np.array([axes.point(float(x), float(y)) for x, y in zip(xs, ys)])
        cv2.polylines(image, [points.reshape(-1, 1, 2)], False, colour, 2, cv2.LINE_AA)

    # Direct labels for up to four series; beyond that they collide and the
    # legend carries identity on its own.
    if annotate and len(curves) <= 4:
        for index, (name, xs, ys) in enumerate(curves):
            x, y = axes.point(float(xs[len(xs) // 3]), float(ys[len(ys) // 3]))
            _text(image, name, (x + 6, y - 6), colour=TEXT_SECONDARY, scale=0.4)

    _legend(image, axes, [name for name, _, _ in curves])
    return image


def bar_chart(
    values: list[tuple[str, float]],
    *,
    title: str,
    x_label: str = "",
    y_label: str = "",
    width: int = 760,
    height: int = 480,
    y_max: float | None = None,
    value_format: str = "{:.2f}",
    log_scale: bool = False,
) -> np.ndarray:
    """Horizontal bars, each directly labelled with its value.

    Horizontal because the category labels are words: vertical bars force the
    names to be rotated or truncated, and a rotated label is harder to read than
    a shorter bar.
    """
    if not values:
        raise ConfigurationError("a chart needs at least one bar")
    image = _canvas(width, height)
    left = 126
    top = 58
    plot_width = width - left - 86
    plot_height = height - top - 72
    highest = y_max if y_max is not None else max(value for _, value in values)
    if log_scale:
        highest = max(highest, 1.0)
    highest = max(highest, 1e-9)

    _text(image, title, (left - 40, top - 26), colour=TEXT_PRIMARY, scale=0.6)
    slot = plot_height / max(1, len(values))
    bar_height = int(min(34, slot * 0.6))

    for index, (name, value) in enumerate(values):
        centre = int(top + slot * (index + 0.5))
        if log_scale:
            fraction = np.log10(max(value, 1.0)) / np.log10(highest) if highest > 1 else 0.0
        else:
            fraction = value / highest
        length = int(max(2, fraction * plot_width))
        colour = series_colour(index)
        # 4 px rounded ends on the data side, anchored flat to the baseline.
        cv2.rectangle(
            image,
            (left, centre - bar_height // 2),
            (left + length, centre + bar_height // 2),
            colour,
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            image, (left + length - 4, centre - bar_height // 2 + 4), 4, colour, -1, cv2.LINE_AA
        )
        cv2.circle(
            image, (left + length - 4, centre + bar_height // 2 - 4), 4, colour, -1, cv2.LINE_AA
        )
        _text(image, name, (left - 12, centre + 5), anchor="right", scale=0.46,
              colour=TEXT_PRIMARY)
        _text(
            image, value_format.format(value), (left + length + 10, centre + 5),
            scale=0.44, colour=TEXT_SECONDARY,
        )

    cv2.line(image, (left, top), (left, top + plot_height), bgr(AXIS), 1, cv2.LINE_AA)
    if x_label:
        _text(
            image, x_label, (left + plot_width // 2, height - 24),
            anchor="centre", scale=0.44,
        )
    if y_label:
        _text(image, y_label, (14, top - 8), scale=0.44)
    return image


def overlap_over_time(
    series: list[tuple[str, np.ndarray]],
    *,
    title: str,
    width: int = 900,
    height: int = 480,
    hidden: np.ndarray | None = None,
) -> np.ndarray:
    """Overlap against frame number, with occluded frames shaded.

    The chart that shows *when* a tracker failed rather than how often, which
    is what distinguishes "drifted away gradually" from "lost it at the
    occlusion and never came back".
    """
    if not series:
        raise ConfigurationError("a chart needs at least one series")
    length = max(len(values) for _, values in series)
    image = _canvas(width, height)
    rows = (len(series) + 2) // 3
    axes = Axes(
        left=86, top=58, width=width - 130, height=height - 150 - 22 * max(0, rows - 1),
        x_min=0.0, x_max=float(max(1, length - 1)), y_min=0.0, y_max=1.0,
    )

    if hidden is not None and hidden.any():
        # Shade the frames where the target is not visible, so a drop there is
        # not read as a failure. Drawn first, under the grid and the lines.
        inside = np.flatnonzero(hidden)
        start = inside[0]
        bands: list[tuple[int, int]] = []
        for position in range(1, len(inside) + 1):
            at_end = position == len(inside)
            if at_end or inside[position] != inside[position - 1] + 1:
                finish = inside[position - 1]
                x0, _ = axes.point(float(start), 0.0)
                x1, _ = axes.point(float(finish), 0.0)
                cv2.rectangle(
                    image, (x0, axes.top), (max(x1, x0 + 1), axes.top + axes.height),
                    bgr("#f0efe9"), -1,
                )
                bands.append((x0, max(x1, x0 + 1)))
                if not at_end:
                    start = inside[position]
        # Label the band at the foot of the plot. Putting it at the top collides
        # with the lines, which sit near an overlap of 1.0 for most of a run.
        x0, x1 = bands[0]
        _text(
            image, "target hidden", ((x0 + x1) // 2, axes.top + axes.height - 8),
            colour=TEXT_MUTED, scale=0.4, anchor="centre",
        )

    _frame(
        image, axes, title=title, x_label="frame", y_label="overlap (IoU)",
        x_ticks=list(np.linspace(0, max(1, length - 1), 6)),
        y_ticks=list(np.linspace(0.0, 1.0, 6)),
        x_format="{:.0f}",
    )
    for index, (name, values) in enumerate(series):
        points = np.array(
            [axes.point(float(i), float(v)) for i, v in enumerate(values)]
        )
        cv2.polylines(
            image, [points.reshape(-1, 1, 2)], False, series_colour(index), 2, cv2.LINE_AA
        )
    _legend(image, axes, [name for name, _ in series])
    return image


def grid(panels: list[np.ndarray], columns: int = 2) -> np.ndarray:
    """Tile charts into one figure."""
    if not panels:
        raise ConfigurationError("nothing to tile")
    height = max(panel.shape[0] for panel in panels)
    width = max(panel.shape[1] for panel in panels)

    def pad(panel: np.ndarray) -> np.ndarray:
        canvas = _canvas(width, height)
        canvas[: panel.shape[0], : panel.shape[1]] = panel
        return canvas

    padded = [pad(panel) for panel in panels]
    rows = []
    for start in range(0, len(padded), columns):
        row = padded[start : start + columns]
        while len(row) < columns:
            row.append(_canvas(width, height))
        rows.append(np.hstack(row))
    return np.vstack(rows)
