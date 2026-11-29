"""Render tracking sequences with a ground-truth box on every frame.

Benchmarking trackers needs annotated video. The published sets -- OTB, VOT,
LaSOT -- are large downloads, and a tutorial that begins with a 20 GB fetch is
not reproducible on a laptop. Rendering the sequences instead gives an exact
box for every frame, and something the published sets cannot: **one variable at
a time**.

That is the real argument for synthetic sequences here. A clip of a person
walking behind a pillar changes occlusion, scale, lighting and pose all at
once, so when a tracker fails you cannot say which of them did it. Each
sequence below varies exactly one thing, so the result table reads as a cause.

**Motion is specified in pixels per frame, not as "cross the frame in N
frames".** The obvious way to animate is to interpolate from one side to the
other over the whole sequence, and that silently turns `--frames` into a
difficulty knob: halving the frame count doubles the displacement per frame, so
a 30-frame run loses trackers that a 60-frame run keeps. Fixing the speed makes
the length of a sequence independent of how hard it is, which is the only way
two runs can be compared.

The sequences:

- `smooth` -- steady motion, constant appearance. The baseline everything
  should pass.
- `fast` -- large jumps between frames, testing the search radius.
- `scale` -- the target doubles and halves, testing scale adaptation.
- `occlusion` -- the target passes behind a bar and reappears, testing recovery.
- `clutter` -- distractors that look like the target pass nearby.
- `illumination` -- the scene brightens and darkens.
- `rotation` -- the target spins in the image plane.
- `deformation` -- the target changes shape while keeping its identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .errors import ConfigurationError

Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class Sequence:
    """Rendered frames and the true box in each."""

    frames: tuple[np.ndarray, ...]
    boxes: tuple[Box, ...]
    visible: tuple[bool, ...]
    name: str = ""

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def size(self) -> tuple[int, int]:
        return self.frames[0].shape[1], self.frames[0].shape[0]

    @property
    def first_box(self) -> Box:
        return self.boxes[0]


def background(width: int, height: int, *, seed: int = 0) -> np.ndarray:
    """A textured scene, so a tracker cannot succeed by matching flat colour."""
    generator = np.random.default_rng(seed)
    base = generator.normal(0.0, 1.0, (height, width)).astype(np.float32)
    base = cv2.GaussianBlur(base, (9, 9), 0)
    spread = float(base.std())
    base = base / spread if spread > 1e-6 else base
    canvas = np.clip(96.0 + 26.0 * base, 0, 255).astype(np.uint8)
    image = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    for _ in range(int(0.0004 * width * height)):
        x = int(generator.integers(0, width))
        y = int(generator.integers(0, height))
        radius = int(generator.integers(4, 26))
        shade = tuple(int(v) for v in generator.integers(40, 150, 3))
        cv2.circle(image, (x, y), radius, shade, -1, cv2.LINE_AA)
    return image


def target_patch(size: int = 64, *, seed: int = 7, hue: int = 0) -> np.ndarray:
    """A distinctive object: bright, structured, and not symmetric.

    Asymmetry matters. A symmetric target lets a tracker sit half a box off and
    still correlate well, which flatters the drift numbers; an object with a
    clear top and left reports drift honestly.
    """
    generator = np.random.default_rng(seed)
    patch = np.full((size, size, 3), 30, dtype=np.uint8)
    base = np.array([(40, 90, 230), (230, 140, 40), (60, 200, 120)][hue % 3])
    cv2.rectangle(patch, (2, 2), (size - 3, size - 3), tuple(int(v) for v in base), -1)
    cv2.circle(patch, (int(size * 0.33), int(size * 0.33)), int(size * 0.18), (250, 250, 250), -1, cv2.LINE_AA)
    cv2.rectangle(
        patch,
        (int(size * 0.55), int(size * 0.55)),
        (int(size * 0.88), int(size * 0.8)),
        (20, 20, 20),
        -1,
    )
    for _ in range(6):
        x = int(generator.integers(4, size - 4))
        y = int(generator.integers(4, size - 4))
        cv2.circle(patch, (x, y), int(generator.integers(2, 5)), (245, 245, 120), -1, cv2.LINE_AA)
    cv2.rectangle(patch, (0, 0), (size - 1, size - 1), (15, 15, 15), 2)
    return patch


def _paste(canvas: np.ndarray, patch: np.ndarray, left: int, top: int) -> None:
    height, width = canvas.shape[:2]
    patch_height, patch_width = patch.shape[:2]
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(width, left + patch_width), min(height, top + patch_height)
    if x1 <= x0 or y1 <= y0:
        return
    canvas[y0:y1, x0:x1] = patch[y0 - top : y1 - top, x0 - left : x1 - left]


def _rotated(patch: np.ndarray, degrees: float) -> np.ndarray:
    size = patch.shape[0]
    matrix = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), degrees, 1.0)
    return cv2.warpAffine(
        patch, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )


@dataclass
class _Builder:
    """Accumulates frames and boxes while a sequence is drawn."""

    width: int
    height: int
    seed: int
    frames: list[np.ndarray] = field(default_factory=list)
    boxes: list[Box] = field(default_factory=list)
    visible: list[bool] = field(default_factory=list)
    _background: np.ndarray | None = field(default=None, repr=False)

    def scene(self) -> np.ndarray:
        """A fresh copy of the background to draw this frame's target on.

        The background is generated once and copied, not regenerated. It is
        deterministic in the seed, so every frame was producing an identical
        image at the cost of a Gaussian blur and a hundred filled circles --
        which, multiplied by a benchmark's few thousand frames, was most of the
        running time and none of the work.
        """
        if self._background is None:
            self._background = background(self.width, self.height, seed=self.seed)
        return self._background.copy()

    def add(self, frame: np.ndarray, box: Box, seen: bool = True) -> None:
        self.frames.append(frame)
        self.boxes.append(box)
        self.visible.append(seen)

    def done(self, name: str) -> Sequence:
        return Sequence(tuple(self.frames), tuple(self.boxes), tuple(self.visible), name)


def _path(
    frames: int,
    width: int,
    height: int,
    size: int,
    *,
    speed: float,
    sway: float = 90.0,
    sway_period: float = 110.0,
) -> list[tuple[float, float]]:
    """Positions at a constant speed, bouncing off the left and right margins.

    The vertical sway has a period in *frames* for the same reason the
    horizontal speed is per frame: anything expressed as a fraction of the
    sequence makes the sequence length a difficulty setting.
    """
    margin = 36.0
    left_limit = margin
    right_limit = max(margin + 1.0, width - size - margin)
    x = left_limit
    direction = 1.0
    positions = []
    for index in range(frames):
        y = height / 2.0 - size / 2.0 + sway * np.sin(2 * np.pi * index / sway_period)
        positions.append((x, float(np.clip(y, 8.0, height - size - 8.0))))
        x += direction * speed
        if x > right_limit:
            x = right_limit - (x - right_limit)
            direction = -1.0
        elif x < left_limit:
            x = left_limit + (left_limit - x)
            direction = 1.0
    return positions


def _check(frames: int, width: int, height: int) -> None:
    if frames < 2:
        raise ConfigurationError("a sequence needs at least two frames")
    if width < 64 or height < 64:
        raise ConfigurationError("frames must be at least 64x64")


def smooth_sequence(
    frames=120, width=640, height=480, *, seed=0, size=64, speed=4.0
) -> Sequence:
    """Steady motion along a gentle arc. Everything should manage this."""
    _check(frames, width, height)
    builder = _Builder(width, height, seed)
    patch = target_patch(size, seed=seed + 7)
    for x, y in _path(frames, width, height, size, speed=speed):
        frame = builder.scene()
        _paste(frame, patch, int(round(x)), int(round(y)))
        builder.add(frame, (x, y, float(size), float(size)))
    return builder.done("smooth")


def fast_sequence(frames=120, width=640, height=480, *, seed=0, size=56, jump=38.0) -> Sequence:
    """Large displacement between frames.

    Correlation-filter trackers search a window around the last position, so a
    target that moves further than that window in one frame is gone. This is
    the sequence that finds each tracker's search radius.
    """
    _check(frames, width, height)
    builder = _Builder(width, height, seed)
    patch = target_patch(size, seed=seed + 7)
    for x, y in _path(
        frames, width, height, size, speed=jump, sway=70.0, sway_period=9.0
    ):
        frame = builder.scene()
        _paste(frame, patch, int(round(x)), int(round(y)))
        builder.add(frame, (x, y, float(size), float(size)))
    return builder.done("fast")


def scale_sequence(
    frames=120, width=640, height=480, *, seed=0, base=48, speed=3.0, period=110.0
) -> Sequence:
    """The target grows to double and shrinks back.

    MOSSE and KCF hold a fixed box size by design, so this sequence separates
    the trackers that search over scale from the ones that do not -- and it does
    so through the overlap metric, since a correct centre with the wrong size
    still scores badly.
    """
    _check(frames, width, height)
    builder = _Builder(width, height, seed)
    patch = target_patch(128, seed=seed + 7)
    for index, (x, _) in enumerate(
        _path(frames, width, height, base * 2, speed=speed, sway=0.0)
    ):
        factor = 1.0 + 1.0 * (0.5 - 0.5 * np.cos(2 * np.pi * index / period))
        size = int(round(base * factor))
        scaled = cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)
        left = x + base - size / 2.0
        top = height / 2.0 - size / 2.0
        frame = builder.scene()
        _paste(frame, scaled, int(round(left)), int(round(top)))
        builder.add(frame, (left, top, float(size), float(size)))
    return builder.done("scale")


def occlusion_sequence(
    frames=140, width=640, height=480, *, seed=0, size=64, bar=120, speed=4.0
) -> Sequence:
    """The target passes behind a bar and comes out the other side.

    Frames where it is fully hidden are marked invisible, and the standard
    one-pass evaluation ignores them: nothing can track what is not there. What
    the sequence really measures is what happens **after** -- whether a tracker
    picks the target up again, or has latched onto the occluder and stays
    there.
    """
    _check(frames, width, height)
    builder = _Builder(width, height, seed)
    patch = target_patch(size, seed=seed + 7)
    bar_left = width // 2 - bar // 2
    for x, _ in _path(frames, width, height, size, speed=speed, sway=0.0):
        y = height / 2 - size / 2
        frame = builder.scene()
        _paste(frame, patch, int(round(x)), int(round(y)))
        cv2.rectangle(
            frame, (bar_left, 0), (bar_left + bar, height), (35, 35, 40), -1
        )
        # Dressing the occluder with texture stops a tracker "succeeding" by
        # locking onto a featureless rectangle.
        for offset in range(0, height, 40):
            cv2.line(
                frame, (bar_left, offset), (bar_left + bar, offset + 18), (70, 70, 78), 3
            )
        hidden = x + size * 0.55 > bar_left and x + size * 0.45 < bar_left + bar
        builder.add(frame, (x, y, float(size), float(size)), not hidden)
    return builder.done("occlusion")


def clutter_sequence(
    frames=120, width=640, height=480, *, seed=0, size=56, speed=4.0
) -> Sequence:
    """Look-alike objects drift past the target.

    The failure here is specific: a tracker does not lose the target so much as
    *swap* to a distractor, and then tracks it confidently for the rest of the
    sequence.
    """
    _check(frames, width, height)
    builder = _Builder(width, height, seed)
    patch = target_patch(size, seed=seed + 7)
    decoys = [target_patch(size, seed=seed + 7, hue=1), target_patch(size, seed=seed + 9)]
    positions = _path(frames, width, height, size, speed=speed, sway=0.0)
    # The decoys travel at a different speed so they overtake the target
    # repeatedly, giving several chances for a tracker to switch to one.
    decoy_paths = [
        _path(frames, width, height, size, speed=speed * 1.6, sway=0.0),
        _path(frames, width, height, size, speed=speed * 0.55, sway=0.0),
    ]
    for index, (x, y) in enumerate(positions):
        frame = builder.scene()
        for number, decoy in enumerate(decoys):
            decoy_x = decoy_paths[number][index][0]
            decoy_y = y + (62 if number == 0 else -62)
            _paste(frame, decoy, int(round(decoy_x)), int(round(decoy_y)))
        _paste(frame, patch, int(round(x)), int(round(y)))
        builder.add(frame, (x, y, float(size), float(size)))
    return builder.done("clutter")


def illumination_sequence(
    frames=120, width=640, height=480, *, seed=0, size=64, speed=4.0, period=80.0
) -> Sequence:
    """The whole scene brightens and darkens by a factor of three."""
    _check(frames, width, height)
    builder = _Builder(width, height, seed)
    patch = target_patch(size, seed=seed + 7)
    for index, (x, y) in enumerate(
        _path(frames, width, height, size, speed=speed, sway=0.0)
    ):
        frame = builder.scene()
        _paste(frame, patch, int(round(x)), int(round(y)))
        gain = 0.45 + 1.05 * (0.5 + 0.5 * np.sin(2 * np.pi * index / period))
        frame = np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        builder.add(frame, (x, y, float(size), float(size)))
    return builder.done("illumination")


def rotation_sequence(
    frames=120, width=640, height=480, *, seed=0, size=64, speed=4.0, period=100.0
) -> Sequence:
    """The target spins in the image plane while it travels.

    The ground-truth box stays axis-aligned and the same size, which is the
    convention every tracking benchmark uses and is worth knowing about: a
    rotating square genuinely does not fit an axis-aligned box, so even a
    perfect tracker cannot score 1.0 here.
    """
    _check(frames, width, height)
    builder = _Builder(width, height, seed)
    patch = target_patch(size, seed=seed + 7)
    for index, (x, y) in enumerate(
        _path(frames, width, height, size, speed=speed, sway=0.0)
    ):
        frame = builder.scene()
        angle = 360.0 * index / period
        _paste(frame, _rotated(patch, angle), int(round(x)), int(round(y)))
        builder.add(frame, (x, y, float(size), float(size)))
    return builder.done("rotation")


def deformation_sequence(
    frames=120, width=640, height=480, *, seed=0, size=64, speed=4.0, period=60.0
) -> Sequence:
    """The target stretches and squashes while keeping its markings."""
    _check(frames, width, height)
    builder = _Builder(width, height, seed)
    patch = target_patch(size, seed=seed + 7)
    for index, (x, _) in enumerate(
        _path(frames, width, height, size, speed=speed, sway=0.0)
    ):
        stretch = 1.0 + 0.5 * np.sin(2 * np.pi * index / period)
        patch_width = max(16, int(round(size * stretch)))
        patch_height = max(16, int(round(size / stretch)))
        shaped = cv2.resize(
            patch, (patch_width, patch_height), interpolation=cv2.INTER_LINEAR
        )
        y = height / 2 - patch_height / 2
        frame = builder.scene()
        _paste(frame, shaped, int(round(x)), int(round(y)))
        builder.add(frame, (x, y, float(patch_width), float(patch_height)))
    return builder.done("deformation")


SEQUENCES = {
    "smooth": smooth_sequence,
    "fast": fast_sequence,
    "scale": scale_sequence,
    "occlusion": occlusion_sequence,
    "clutter": clutter_sequence,
    "illumination": illumination_sequence,
    "rotation": rotation_sequence,
    "deformation": deformation_sequence,
}


def add_noise(sequence: Sequence, sigma: float, *, seed: int = 0) -> Sequence:
    if sigma <= 0.0:
        return sequence
    generator = np.random.default_rng(seed)
    frames = []
    for frame in sequence.frames:
        grain = generator.normal(0.0, sigma, frame.shape)
        frames.append(np.clip(frame.astype(np.float32) + grain, 0, 255).astype(np.uint8))
    return Sequence(tuple(frames), sequence.boxes, sequence.visible, sequence.name)


def build_sequence(
    kind: str = "smooth",
    *,
    frames: int = 120,
    width: int = 640,
    height: int = 480,
    seed: int = 0,
    noise: float = 0.0,
    **kwargs: float,
) -> Sequence:
    """Render a named sequence."""
    if kind not in SEQUENCES:
        raise ConfigurationError(f"sequence must be one of {sorted(SEQUENCES)}")
    sequence = SEQUENCES[kind](frames, width, height, seed=seed, **kwargs)  # type: ignore[operator]
    return add_noise(sequence, noise, seed=seed) if noise > 0.0 else sequence
