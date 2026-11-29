"""Expected, user-facing stereo-depth failures."""


class StereoError(Exception):
    """Base exception for expected application failures."""


class ConfigurationError(StereoError):
    """Raised for invalid options or missing local resources."""


class MediaError(StereoError):
    """Raised when image input or output fails."""


class RigError(StereoError):
    """Raised when the stereo geometry is missing or impossible."""


class MatchingError(StereoError):
    """Raised when a disparity map cannot be computed."""
