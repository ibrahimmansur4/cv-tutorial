"""Expected, user-facing stitching failures."""


class StitchError(Exception):
    """Base exception for expected application failures."""


class ConfigurationError(StitchError):
    """Raised for invalid options or missing local resources."""


class MediaError(StitchError):
    """Raised when image input or output fails."""


class MatchError(StitchError):
    """Raised when two images cannot be related to one another."""


class CompositionError(StitchError):
    """Raised when a set of images cannot be assembled into one canvas."""
