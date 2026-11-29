"""One interface over OpenCV's scattered tracker APIs.

OpenCV's trackers live in two places and have moved between releases: the
maintained ones (KCF, CSRT, MIL, and the neural ones) sit at the top level,
while MOSSE, MedianFlow, Boosting and TLD were moved into `cv2.legacy` when
they stopped being developed. Their constructors differ, and so does what
`update` returns. Benchmarking them side by side means hiding all of that
behind one call.

**What each one actually does**, because the comparison in the README only
makes sense if the mechanisms are clear:

- **MOSSE** learns a correlation filter that, convolved with the patch, peaks at
  the target. One filter, one channel, updated by a running average. It is the
  fastest thing here by a wide margin and knows nothing about scale.
- **KCF** is the same idea with a kernel and multiple feature channels, using
  the circulant structure of shifted patches to train on thousands of samples
  for the cost of an FFT. Much stronger than MOSSE; still fixed-scale.
- **CSRT** adds a spatial reliability map -- it learns which parts of the box are
  really the object and down-weights the rest -- plus channel reliability and a
  scale search. The most accurate and the slowest of the classical set.
- **MedianFlow** tracks points forward and then backward, and keeps those whose
  round trip returns to where it started. That **forward-backward error** is the
  one design here that can tell it has failed, which makes it the odd one out.
- **MIL** trains an online classifier on bags of patches, so a slightly
  misplaced positive example does not poison it.
- **Boosting** and **TLD** are older and slower, kept for completeness.

Trackers are created fresh for every sequence. None of them can be reset, and
reusing one carries its learned appearance into the next run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import cv2

from .errors import ConfigurationError, UnavailableTrackerError

Box = tuple[float, float, float, float]  # x, y, width, height


@dataclass(frozen=True, slots=True)
class TrackerSpec:
    """How to build one tracker, and what to say about it.

    `detects_failure` records whether `update` was *observed* to return False,
    not what the algorithm's description implies. Two of these were annotated
    from the documentation first and both were wrong: MOSSE does report
    failure, and TLD -- which carries a detector and might be expected to know
    best -- never did across 360 frames of the hardest sequences here.
    """

    name: str
    factory: Callable[[], Any]
    family: str
    note: str
    adapts_scale: bool
    detects_failure: bool


def _top_level(name: str) -> Callable[[], Any]:
    def build() -> Any:
        factory = getattr(cv2, name, None)
        if factory is None:
            raise UnavailableTrackerError(f"this OpenCV build has no cv2.{name}")
        return factory()

    return build


def _legacy(name: str) -> Callable[[], Any]:
    def build() -> Any:
        namespace = getattr(cv2, "legacy", None)
        factory = getattr(namespace, name, None) if namespace else None
        if factory is None:
            raise UnavailableTrackerError(
                f"this OpenCV build has no cv2.legacy.{name}; "
                "install opencv-contrib-python"
            )
        return factory()

    return build


SPECS: dict[str, TrackerSpec] = {
    "MOSSE": TrackerSpec(
        "MOSSE", _legacy("TrackerMOSSE_create"), "correlation filter",
        "single-channel correlation filter; fastest, fixed scale",
        adapts_scale=False, detects_failure=True,
    ),
    "KCF": TrackerSpec(
        "KCF", _top_level("TrackerKCF_create"), "correlation filter",
        "kernelised correlation filter with multiple channels; fixed scale",
        adapts_scale=False, detects_failure=True,
    ),
    "CSRT": TrackerSpec(
        "CSRT", _top_level("TrackerCSRT_create"), "correlation filter",
        "channel and spatial reliability, with a scale search",
        adapts_scale=True, detects_failure=True,
    ),
    "MedianFlow": TrackerSpec(
        "MedianFlow", _legacy("TrackerMedianFlow_create"), "optical flow",
        "forward-backward error; the one design that knows when it has failed",
        adapts_scale=True, detects_failure=True,
    ),
    "MIL": TrackerSpec(
        "MIL", _top_level("TrackerMIL_create"), "online classifier",
        "multiple-instance learning over bags of patches",
        adapts_scale=False, detects_failure=False,
    ),
    "Boosting": TrackerSpec(
        "Boosting", _legacy("TrackerBoosting_create"), "online classifier",
        "online AdaBoost; the oldest here",
        adapts_scale=False, detects_failure=False,
    ),
    "TLD": TrackerSpec(
        "TLD", _legacy("TrackerTLD_create"), "detector + tracker",
        "tracking-learning-detection; re-detects, but drifts and is slow",
        adapts_scale=True, detects_failure=False,
    ),
}

# The four the roadmap asks about, plus MIL as a different family for contrast.
DEFAULT_SET = ("MOSSE", "KCF", "CSRT", "MedianFlow", "MIL")
ALL_NAMES = tuple(SPECS)


def available() -> list[str]:
    """Which trackers this OpenCV build can actually create."""
    names = []
    for name, spec in SPECS.items():
        try:
            spec.factory()
        except (UnavailableTrackerError, cv2.error):
            continue
        names.append(name)
    return names


def resolve(names: list[str] | tuple[str, ...] | None) -> list[str]:
    """Normalise a requested set of tracker names, case-insensitively."""
    if not names:
        return list(DEFAULT_SET)
    lookup = {name.lower(): name for name in SPECS}
    resolved = []
    for raw in names:
        key = raw.strip().lower()
        if key == "all":
            return list(ALL_NAMES)
        if key not in lookup:
            raise ConfigurationError(
                f"unknown tracker {raw!r}; choose from {', '.join(ALL_NAMES)}"
            )
        if lookup[key] not in resolved:
            resolved.append(lookup[key])
    return resolved


def create(name: str) -> Any:
    """Build a fresh tracker by name.

    Fresh every time on purpose: OpenCV trackers have no reset, and re-using
    one across sequences carries the appearance it learned into the next run,
    which quietly flatters whichever sequence comes second.
    """
    if name not in SPECS:
        raise ConfigurationError(f"unknown tracker {name!r}")
    return SPECS[name].factory()


def init(tracker: Any, frame, box: Box) -> bool:
    """Start a tracker on a box, tolerating the two calling conventions.

    Older builds want a tuple of Python ints and return None from `init`;
    newer ones accept a sequence and return a bool. Normalising here keeps the
    difference out of the benchmark loop.
    """
    rounded = tuple(int(round(value)) for value in box)
    if rounded[2] <= 0 or rounded[3] <= 0:
        raise ConfigurationError(f"the initial box has no area: {box}")
    try:
        result = tracker.init(frame, rounded)
    except cv2.error as exc:
        raise ConfigurationError(f"tracker could not be initialised: {exc}") from exc
    return True if result is None else bool(result)


def update(tracker: Any, frame) -> tuple[bool, Box | None]:
    """Advance one frame, returning success and the new box.

    A tracker that throws is treated as a lost track rather than allowed to end
    the run: several of these will raise on a degenerate box instead of
    reporting failure, and a benchmark that stops at the first exception
    measures nothing.
    """
    try:
        ok, box = tracker.update(frame)
    except cv2.error:
        return False, None
    if not ok or box is None:
        return False, None
    values = tuple(float(value) for value in box)
    if len(values) != 4 or values[2] <= 0 or values[3] <= 0:
        return False, None
    return True, (values[0], values[1], values[2], values[3])


def describe(name: str) -> TrackerSpec:
    if name not in SPECS:
        raise ConfigurationError(f"unknown tracker {name!r}")
    return SPECS[name]
