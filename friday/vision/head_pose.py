"""Head orientation (yaw/pitch/roll), gaze direction, and conservative expression cues."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from friday.vision.models import HeadOrientation, Landmark3D

# Standard 3D anthropometric reference points (mm) matching MediaPipe 468/478 face landmarks:
# nose tip (1), chin (152), left eye outer (263), right eye outer (33),
# left mouth corner (287), right mouth corner (57)
_MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)
_LANDMARK_INDICES = (1, 152, 263, 33, 287, 57)


def estimate_head_orientation(
    landmarks: Sequence[Landmark3D],
    frame_width: int,
    frame_height: int,
) -> HeadOrientation | None:
    """Estimate head yaw/pitch/roll from facial landmarks using OpenCV solvePnP."""
    if len(landmarks) < 300 or frame_width <= 0 or frame_height <= 0:
        return None

    image_points = np.array(
        [
            (landmarks[idx].x * frame_width, landmarks[idx].y * frame_height)
            for idx in _LANDMARK_INDICES
        ],
        dtype=np.float64,
    )

    focal_length = float(frame_width)
    center = (frame_width / 2.0, frame_height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rot_vec, _trans_vec = cv2.solvePnP(
        _MODEL_POINTS_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None

    rot_mat, _ = cv2.Rodrigues(rot_vec)
    angles, *_ = cv2.RQDecomp3x3(rot_mat)
    pitch, yaw, roll = float(angles[0]), float(angles[1]), float(angles[2])
    return HeadOrientation(
        yaw_deg=round(yaw, 1),
        pitch_deg=round(pitch, 1),
        roll_deg=round(roll, 1),
    )


def estimate_gaze_from_orientation(orientation: HeadOrientation | None) -> str:
    """Coarse attention/gaze direction estimate from head orientation."""
    if orientation is None:
        return "unknown"
    if orientation.yaw_deg > 18:
        return "looking_right"
    if orientation.yaw_deg < -18:
        return "looking_left"
    if orientation.pitch_deg > 15:
        return "looking_down"
    if orientation.pitch_deg < -15:
        return "looking_up"
    return "facing_camera"


def classify_visible_expression_cue(blendshapes: Mapping[str, float] | None = None, smile_detected: bool = False) -> str:
    """Classify visible facial muscle cues conservatively (never infers internal emotion)."""
    if blendshapes:
        smile = max(blendshapes.get("mouthSmileLeft", 0.0), blendshapes.get("mouthSmileRight", 0.0))
        brow_down = max(blendshapes.get("browDownLeft", 0.0), blendshapes.get("browDownRight", 0.0))
        jaw_open = blendshapes.get("jawOpen", 0.0)
        if smile >= 0.45:
            return "visible_smile_cue"
        if brow_down >= 0.45:
            return "visible_brow_furrow_cue"
        if jaw_open >= 0.5:
            return "visible_mouth_open_cue"
    if smile_detected:
        return "visible_smile_cue"
    return "neutral_or_relaxed"
