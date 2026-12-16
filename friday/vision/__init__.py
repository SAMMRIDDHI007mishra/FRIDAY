"""Computer vision subsystem ("Eyes of FRIDAY")."""

from friday.vision.gestures import (
    DEFAULT_GESTURE_MAPPINGS,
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
from friday.vision.subsystem import VisionSubsystem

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
    "VisionFrameResult",
    "VisionSubsystem",
    "WaveDetector",
    "classify_hand_landmarks",
    "classify_visible_expression_cue",
    "estimate_gaze_from_orientation",
    "estimate_head_orientation",
]
