"""Expected, user-facing visual-odometry failures."""


class OdometryError(Exception):
    """Base exception for expected application failures."""


class ConfigurationError(OdometryError):
    """Raised for invalid options or missing local resources."""


class MediaError(OdometryError):
    """Raised when camera, video or image-sequence input fails."""


class CalibrationError(OdometryError):
    """Raised when camera intrinsics are missing or implausible."""


class TrackingError(OdometryError):
    """Raised when the pose of a frame cannot be recovered at all."""


class ExportError(OdometryError):
    """Raised when a trajectory or map cannot be written."""
