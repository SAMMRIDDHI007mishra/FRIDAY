"""Data models for FRIDAY's local, privacy-first computer vision subsystem."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class GestureType(str, Enum):
    """Supported hand gesture vocabulary."""

    OPEN_PALM = "open_palm"
    CLOSED_FIST = "closed_fist"
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    POINTING = "pointing"
    WAVE = "wave"
    TWO_FINGERS = "two_fingers"
    RAISED_HAND = "raised_hand"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Landmark3D:
    """Normalized 3D landmark coordinate."""

    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True)
class BoundingBox:
    """Pixel-space bounding box (x, y, width, height)."""

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class HeadOrientation:
    """Estimated head rotation in degrees."""

    yaw_deg: float
    pitch_deg: float
    roll_deg: float


@dataclass(frozen=True)
class FaceObservation:
    """Anonymous, local-only facial observation (never performs identity recognition)."""

    bbox: BoundingBox
    eye_count: int = 0
    head_orientation: HeadOrientation | None = None
    gaze_direction: str = "unknown"
    visible_expression_cue: str = "neutral_or_relaxed"
    disclaimer: str = (
        "Visible facial cue estimate only; does not determine internal emotion, "
        "medical state, or personal identity."
    )


@dataclass(frozen=True)
class HandObservation:
    """Detected hand with classified gesture and optional 21-point landmarks."""

    handedness: str
    gesture: GestureType
    confidence: float = 0.0
    landmarks: tuple[Landmark3D, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class DetectedObject:
    """Detected physical object from local vision model."""

    label: str
    confidence: float
    bbox: BoundingBox


@dataclass(frozen=True)
class VisionFrameResult:
    """Structured perception summary produced from one local camera frame."""

    timestamp: str
    camera_active: bool
    indicator_text: str
    faces: tuple[FaceObservation, ...] = field(default_factory=tuple)
    hands: tuple[HandObservation, ...] = field(default_factory=tuple)
    objects: tuple[DetectedObject, ...] = field(default_factory=tuple)
    pose_detected: bool = False
    triggered_action: str | None = None
    backend_notes: tuple[str, ...] = field(default_factory=tuple)
