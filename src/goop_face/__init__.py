"""goop-face: Facial recognition privacy protection."""

__version__ = "0.1.0"

from goop_face.client import (
    AsyncGoopFaceClient,
    AuthenticationError,
    GoopFaceClient,
    GoopFaceError,
    ImageTooLargeError,
    InvalidModeError,
    ProtectionMode,
    RateLimitError,
    ServiceUnavailableError,
)
from goop_face.detector import FaceDetector
from goop_face.local_protect import LocalProtectionResult, LocalProtector
from goop_face.validator import QualityValidator

__all__ = [
    "AsyncGoopFaceClient",
    "AuthenticationError",
    "FaceDetector",
    "GoopFaceClient",
    "GoopFaceError",
    "ImageTooLargeError",
    "InvalidModeError",
    "LocalProtectionResult",
    "LocalProtector",
    "ProtectionMode",
    "QualityValidator",
    "RateLimitError",
    "ServiceUnavailableError",
]
