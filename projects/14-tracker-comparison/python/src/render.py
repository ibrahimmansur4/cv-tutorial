"""Draw tracker boxes on frames, and write the side-by-side comparison video.

The figure the article needs: every tracker's box on the same frame, in its own
colour, with the ground truth drawn as a thin outline behind them. Seeing five
boxes diverge over a few seconds says more than any table about *how* they
fail — one drifts, one shrinks, one jumps to a distractor and stays there.
"""

from __future__ import annotations

import cv2
import numpy as np

from .chart import FONT, TEXT_PRIMARY, bgr, series_colour
from .errors import MediaError
from .evaluate import TrackResult
from .synth import Box, Sequence

TRUTH_COLOUR = (190, 190, 190)
PANEL = (28, 28, 30)


def draw_box(
    frame: np.ndarray,
    box: Box | None,
    colour: tuple[int, int, int],
    *,
    label: str = "",
    thickness: int = 2,
) -> None:
    """Outline a box, with the label above it and inside the frame."""
    if box is None:
        return
    x, y, width, height = (int(round(value)) for value in box)
    if width <= 0 or height <= 0:
        return
    cv2.rectangle(frame, (x, y), (x + width, y + height), colour, thickness, cv2.LINE_AA)
    if not label:
        return
    (text_width, text_height), baseline = cv2.getTextSize(label, FONT, 0.44, 1)
    top = y - text_height - baseline - 2
    if top < 0:
        top = y + height + 2  # the box is at the top edge; put the label below
    left = max(0, min(x, frame.shape[1] - text_width - 8))
    cv2.rectangle(
        frame,
        (left, top),
        (left + text_width + 8, top + text_height + baseline + 2),
        colour,
        -1,
    )
    cv2.putText(
        frame,
        label,
        (left + 4, top + text_height + 2),
        FONT,
        0.44,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def annotate_frame(
    frame: np.ndarray,
    index: int,
    results: list[TrackResult],
    truth: Box | None,
    *,
    visible: bool = True,
    show_truth: bool = True,
) -> np.ndarray:
    """One frame with the truth and every tracker's box drawn on it."""
    canvas = frame.copy()
    if show_truth and truth is not None:
        draw_box(canvas, truth, TRUTH_COLOUR, thickness=1)
    for position, result in enumerate(results):
        if index >= len(result.boxes):
            continue
        box = result.boxes[index]
        if box is None:
            continue
        draw_box(canvas, box, series_colour(position), label=result.tracker)

    header = f"frame {index}"
    if not visible:
        header += "   target hidden"
    (text_width, text_height), baseline = cv2.getTextSize(header, FONT, 0.5, 1)
    cv2.rectangle(canvas, (0, 0), (text_width + 16, text_height + baseline + 10), PANEL, -1)
    cv2.putText(
        canvas, header, (8, text_height + 6), FONT, 0.5, (240, 240, 240), 1, cv2.LINE_AA
    )
    return canvas


def status_strip(
    results: list[TrackResult], index: int, width: int, *, height: int = 34
) -> np.ndarray:
    """A bar showing which trackers are still on target at this frame.

    Reading five overlapping boxes in a moving video is hard; a strip that goes
    from solid to hollow the moment a tracker's overlap collapses makes the
    failure point obvious at a glance.
    """
    strip = np.full((height, width, 3), PANEL, dtype=np.uint8)
    if not results:
        return strip
    cell = width // len(results)
    for position, result in enumerate(results):
        overlap = (
            float(result.overlaps[index]) if index < len(result.overlaps) else 0.0
        )
        colour = series_colour(position)
        x = position * cell
        thickness = -1 if overlap > 0.5 else 1
        cv2.rectangle(strip, (x + 6, 8), (x + 22, 24), colour, thickness, cv2.LINE_AA)
        text = f"{result.tracker} {overlap:.2f}"
        cv2.putText(
            strip, text, (x + 30, 22), FONT, 0.42, (225, 225, 225), 1, cv2.LINE_AA
        )
    return strip


def write_comparison_video(
    path,
    sequence: Sequence,
    results: list[TrackResult],
    *,
    fps: float = 25.0,
    show_truth: bool = True,
) -> int:
    """Write the annotated sequence as a video, with the status strip beneath."""
    width, height = sequence.size
    strip_height = 34
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height + strip_height),
    )
    if not writer.isOpened():
        raise MediaError(
            f"could not open {path} for writing; try a .avi extension"
        )
    try:
        for index, frame in enumerate(sequence.frames):
            annotated = annotate_frame(
                frame,
                index,
                results,
                sequence.boxes[index],
                visible=sequence.visible[index],
                show_truth=show_truth,
            )
            writer.write(np.vstack([annotated, status_strip(results, index, width, height=strip_height)]))
    finally:
        writer.release()
    return len(sequence)


def contact_sheet(
    sequence: Sequence,
    results: list[TrackResult],
    *,
    count: int = 6,
    columns: int = 3,
    scale: float = 0.5,
) -> np.ndarray:
    """A few evenly-spaced annotated frames, tiled.

    A still figure for the article, since a video cannot be embedded in a
    README. Frames are spaced evenly rather than chosen, so the sheet cannot be
    accused of picking the moment that flatters one tracker.
    """
    if len(sequence) == 0:
        raise MediaError("the sequence is empty")
    picks = np.linspace(0, len(sequence) - 1, min(count, len(sequence))).astype(int)
    panels = []
    for index in picks:
        annotated = annotate_frame(
            sequence.frames[index],
            int(index),
            results,
            sequence.boxes[index],
            visible=sequence.visible[index],
        )
        if scale != 1.0:
            annotated = cv2.resize(
                annotated, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        panels.append(annotated)
    height, width = panels[0].shape[:2]
    rows = []
    for start in range(0, len(panels), columns):
        row = panels[start : start + columns]
        while len(row) < columns:
            row.append(np.full((height, width, 3), PANEL, dtype=np.uint8))
        rows.append(np.hstack(row))
    return np.vstack(rows)
