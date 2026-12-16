"""Local, privacy-first Computer Vision subsystem ("Eyes of FRIDAY")."""

from friday.vision.gestures import (
    DEFAULT_GESTURE_MAPPINGS,
    PROHIBITED_GESTURE_ACTIONS,
    GestureActionMapper,
    WaveDetector,
    classify_hand_landmarks,
)
from friday.vision.head_pose import (
    classify_visible_expression_cue,
    estimate_gaze_from_orientation,
    estimate_head_orientation,
)
from friday.vision.models import (
    BoundingBox,
    DetectedObject,
    FaceObservation,
    GestureType,
    HandObservation,
    HeadOrientation,
    Landmark3D,
    VisionFrameResult,
)
from friday.vision.subsystem import VisionSubsystem, list_available_cameras

__all__ = [
    "BoundingBox",
    "DEFAULT_GESTURE_MAPPINGS",
    "DetectedObject",
    "FaceObservation",
    "GestureActionMapper",
    "GestureType",
    "HandObservation",
    "HeadOrientation",
    "Landmark3D",
    "PROHIBITED_GESTURE_ACTIONS",
    "VisionFrameResult",
    "VisionSubsystem",
    "WaveDetector",
    "classify_hand_landmarks",
    "classify_visible_expression_cue",
    "estimate_gaze_from_orientation",
    "estimate_head_orientation",
    "list_available_cameras",
]
