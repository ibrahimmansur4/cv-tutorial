"""Run trackers over a sequence and score them the way the literature does.

**One-pass evaluation (OPE).** Initialise on the first frame, run to the end,
never re-initialise. It is the honest protocol for the question "can I point
this at an object and walk away", and it is unforgiving: a tracker that fails
at frame 30 of 120 scores badly for the remaining 90, which is exactly right,
because that is what it would do in an application.

**The two standard curves.**

- *Success plot*: the fraction of frames whose overlap with the truth exceeds a
  threshold, swept from 0 to 1. The area under it -- **success AUC** -- is the
  single number this project ranks on. It rewards getting the box right, not
  just being nearby.
- *Precision plot*: the fraction of frames whose centre is within a distance of
  the truth, conventionally reported at 20 pixels. It ignores the box size
  entirely, which makes it kinder to trackers that do not adapt scale.

Reporting both is the point. A fixed-scale tracker following a growing object
keeps a good precision score and a collapsing success score, and the gap
between the two columns *is* the scale-adaptation story.

**Occluded frames are excluded** from scoring. Nothing can track what is not
visible, and counting those frames measures the sequence rather than the
tracker. What happens after the occlusion is counted in full.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .errors import EvaluationError
from .synth import Box, Sequence
from .trackers import create, init, update

CENTRE_THRESHOLD = 20.0  # pixels, the conventional precision point
SUCCESS_THRESHOLD = 0.5  # the conventional "tracked" overlap
FAILURE_OVERLAP = 0.1  # below this the track is treated as lost


def iou(first: Box | None, second: Box | None) -> float:
    """Intersection over union of two boxes."""
    if first is None or second is None:
        return 0.0
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0.0
    overlap = (right - left) * (bottom - top)
    union = aw * ah + bw * bh - overlap
    return float(overlap / union) if union > 0 else 0.0


def centre_error(first: Box | None, second: Box | None) -> float:
    """Distance between box centres, in pixels; infinite if either is missing."""
    if first is None or second is None:
        return float("inf")
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    return float(np.hypot((ax + aw / 2) - (bx + bw / 2), (ay + ah / 2) - (by + bh / 2)))


@dataclass(frozen=True, slots=True)
class TrackResult:
    """Everything one tracker did on one sequence."""

    tracker: str
    sequence: str
    boxes: tuple[Box | None, ...]
    overlaps: np.ndarray
    centres: np.ndarray
    scored: np.ndarray  # which frames counted towards the metrics
    reported_ok: tuple[bool, ...]
    seconds: float
    frames: int

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds > 0 else 0.0

    @property
    def success_auc(self) -> float:
        """Area under the success plot: the headline number."""
        return float(np.mean([self.success_rate(t) for t in np.linspace(0.0, 1.0, 101)]))

    def success_rate(self, threshold: float = SUCCESS_THRESHOLD) -> float:
        counted = self.overlaps[self.scored]
        if counted.size == 0:
            return 0.0
        return float((counted > threshold).mean())

    def precision_rate(self, threshold: float = CENTRE_THRESHOLD) -> float:
        counted = self.centres[self.scored]
        if counted.size == 0:
            return 0.0
        return float((counted <= threshold).mean())

    @property
    def mean_overlap(self) -> float:
        counted = self.overlaps[self.scored]
        return float(counted.mean()) if counted.size else 0.0

    @property
    def median_centre_error(self) -> float:
        counted = self.centres[self.scored]
        finite = counted[np.isfinite(counted)]
        return float(np.median(finite)) if finite.size else float("inf")

    @property
    def failure_frame(self) -> int | None:
        """The first scored frame where overlap collapsed and never recovered.

        "Never recovered" matters: a tracker that dips during a hard frame and
        comes back has not failed, and counting that as a failure would mark
        almost everything as broken.
        """
        indices = np.flatnonzero(self.scored)
        for position, index in enumerate(indices):
            if self.overlaps[index] > FAILURE_OVERLAP:
                continue
            rest = indices[position:]
            if np.all(self.overlaps[rest] <= FAILURE_OVERLAP):
                return int(index)
        return None

    @property
    def recovered(self) -> bool | None:
        """Whether the track came back after dropping out.

        None when it never dropped out, so "did not need to recover" is not
        reported as "failed to recover".
        """
        counted = self.overlaps[self.scored]
        if counted.size == 0:
            return None
        lost = counted <= FAILURE_OVERLAP
        if not lost.any():
            return None
        first_loss = int(np.argmax(lost))
        return bool((counted[first_loss:] > SUCCESS_THRESHOLD).any())

    @property
    def honesty(self) -> float | None:
        """Of the frames where the track was really lost, how many it admitted.

        A tracker that reports failure when it has genuinely lost the target is
        far more useful than one that silently returns a confident wrong box,
        because the application can act on the first.

        **Measuring plain agreement between the flag and reality does not work**,
        and the first version of this metric did exactly that. Agreement is
        dominated by the frames where the tracker is on target and says so, so a
        tracker that never reports failure at all scored 0.85 simply by being
        right most of the time — ranking it above one with a genuine self-check.

        Conditioning on the frames that were actually lost removes that: the
        question is only ever asked where the answer matters. `None` when the
        tracker was never lost, so "had nothing to admit" is not reported as
        perfect self-awareness.
        """
        if not self.scored.any():
            return None
        claimed = np.array(self.reported_ok, dtype=bool)[self.scored]
        lost = self.overlaps[self.scored] <= FAILURE_OVERLAP
        if not lost.any():
            return None
        return float((~claimed[lost]).mean())

    def as_dict(self) -> dict[str, object]:
        return {
            "tracker": self.tracker,
            "sequence": self.sequence,
            "success_auc": round(self.success_auc, 4),
            "success_at_0.5": round(self.success_rate(), 4),
            "precision_at_20px": round(self.precision_rate(), 4),
            "mean_overlap": round(self.mean_overlap, 4),
            "median_centre_error_px": round(self.median_centre_error, 2),
            "fps": round(self.fps, 1),
            "frames": self.frames,
            "failure_frame": self.failure_frame,
            "recovered": self.recovered,
            "failures_admitted": None if self.honesty is None else round(self.honesty, 4),
        }


def success_curve(result: TrackResult, points: int = 101) -> tuple[np.ndarray, np.ndarray]:
    thresholds = np.linspace(0.0, 1.0, points)
    rates = np.array([result.success_rate(float(t)) for t in thresholds])
    return thresholds, rates


def precision_curve(
    result: TrackResult, limit: float = 50.0, points: int = 101
) -> tuple[np.ndarray, np.ndarray]:
    thresholds = np.linspace(0.0, limit, points)
    rates = np.array([result.precision_rate(float(t)) for t in thresholds])
    return thresholds, rates


def run_tracker(
    name: str, sequence: Sequence, *, initial: Box | None = None
) -> TrackResult:
    """One-pass evaluation of one tracker over one sequence."""
    if len(sequence) < 2:
        raise EvaluationError("a sequence needs at least two frames")
    tracker = create(name)
    start_box = initial if initial is not None else sequence.first_box
    init(tracker, sequence.frames[0], start_box)

    boxes: list[Box | None] = [start_box]
    reported: list[bool] = [True]
    overlaps = [iou(start_box, sequence.boxes[0])]
    centres = [centre_error(start_box, sequence.boxes[0])]

    elapsed = 0.0
    for index in range(1, len(sequence)):
        frame = sequence.frames[index]
        begin = time.perf_counter()
        ok, box = update(tracker, frame)
        elapsed += time.perf_counter() - begin
        boxes.append(box)
        reported.append(ok)
        # A tracker that reports failure still scores zero rather than being
        # skipped: declining to answer is not the same as being right, and the
        # metric has to reflect that the target was not found.
        overlaps.append(iou(box, sequence.boxes[index]) if ok else 0.0)
        centres.append(centre_error(box, sequence.boxes[index]) if ok else float("inf"))

    scored = np.array(sequence.visible, dtype=bool)
    # The first frame is where the tracker was told the answer, so counting it
    # inflates every score by one perfect frame.
    scored[0] = False
    return TrackResult(
        tracker=name,
        sequence=sequence.name,
        boxes=tuple(boxes),
        overlaps=np.array(overlaps, dtype=np.float64),
        centres=np.array(centres, dtype=np.float64),
        scored=scored,
        reported_ok=tuple(reported),
        seconds=elapsed,
        frames=len(sequence) - 1,
    )


def run_all(
    names: list[str], sequence: Sequence, *, initial: Box | None = None
) -> list[TrackResult]:
    """Run several trackers over the same sequence."""
    return [run_tracker(name, sequence, initial=initial) for name in names]


@dataclass(frozen=True, slots=True)
class Summary:
    """One tracker's results aggregated over several sequences."""

    tracker: str
    success_auc: float
    precision: float
    fps: float
    failures: int
    sequences: int
    per_sequence: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "tracker": self.tracker,
            "success_auc": round(self.success_auc, 4),
            "precision_at_20px": round(self.precision, 4),
            "fps": round(self.fps, 1),
            "failures": self.failures,
            "sequences": self.sequences,
            "per_sequence_auc": {k: round(v, 4) for k, v in self.per_sequence.items()},
        }


def summarise(results: list[TrackResult]) -> list[Summary]:
    """Aggregate per-tracker results across sequences.

    FPS is averaged over sequences rather than pooled, so a long sequence does
    not dominate; the per-sequence AUCs are kept so the average can be checked
    against the spread it came from.
    """
    by_tracker: dict[str, list[TrackResult]] = {}
    for result in results:
        by_tracker.setdefault(result.tracker, []).append(result)
    summaries = []
    for name, runs in by_tracker.items():
        summaries.append(
            Summary(
                tracker=name,
                success_auc=float(np.mean([run.success_auc for run in runs])),
                precision=float(np.mean([run.precision_rate() for run in runs])),
                fps=float(np.mean([run.fps for run in runs])),
                failures=sum(1 for run in runs if run.failure_frame is not None),
                sequences=len(runs),
                per_sequence={run.sequence: run.success_auc for run in runs},
            )
        )
    return sorted(summaries, key=lambda item: -item.success_auc)
