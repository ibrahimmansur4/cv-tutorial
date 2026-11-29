"""Expected, user-facing tracker-benchmark failures."""


class TrackerError(Exception):
    """Base exception for expected application failures."""


class ConfigurationError(TrackerError):
    """Raised for invalid options or missing local resources."""


class MediaError(TrackerError):
    """Raised when video input or output fails."""


class UnavailableTrackerError(TrackerError):
    """Raised when this OpenCV build does not ship a requested tracker."""


class EvaluationError(TrackerError):
    """Raised when results cannot be scored."""
