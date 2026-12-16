"""Tests for FRIDAY's local Computer Vision subsystem, gestures, privacy guards, and head pose."""

from pathlib import Path

import numpy as np
import pytest

from friday.vision import (
    GestureActionMapper,
    GestureType,
    Landmark3D,
    VisionSubsystem,
    WaveDetector,
    classify_hand_landmarks,
    classify_visible_expression_cue,
)


def _base_hand() -> list[Landmark3D]:
    """Create 21 neutral hand landmarks centered around (0.5, 0.5)."""
    pts = [Landmark3D(0.5, 0.65) for _ in range(21)]
    # Set PIP joints (6, 10, 14, 18) and TIPs (8, 12, 16, 20) curled downward by default
    for pip, tip in ((6, 8), (10, 12), (14, 16), (18, 20)):
        pts[pip] = Landmark3D(0.5, 0.5)
        pts[tip] = Landmark3D(0.5, 0.6)
    pts[5] = Landmark3D(0.45, 0.52)
    pts[3] = Landmark3D(0.42, 0.55)
    pts[4] = Landmark3D(0.42, 0.55)
    return pts


def test_classify_hand_gestures() -> None:
    # Closed fist
    assert classify_hand_landmarks(_base_hand()) == GestureType.CLOSED_FIST

    # Open palm
    palm = _base_hand()
    for tip in (8, 12, 16, 20):
        palm[tip] = Landmark3D(0.5, 0.3)
    assert classify_hand_landmarks(palm) == GestureType.OPEN_PALM

    # Pointing
    point = _base_hand()
    point[8] = Landmark3D(0.5, 0.3)
    assert classify_hand_landmarks(point) == GestureType.POINTING

    # Two fingers
    two = _base_hand()
    two[8] = Landmark3D(0.48, 0.3)
    two[12] = Landmark3D(0.52, 0.3)
    assert classify_hand_landmarks(two) == GestureType.TWO_FINGERS

    # Thumbs up
    tup = _base_hand()
    tup[3] = Landmark3D(0.42, 0.50)
    tup[4] = Landmark3D(0.42, 0.38)
    assert classify_hand_landmarks(tup) == GestureType.THUMBS_UP

    # Thumbs down
    tdown = _base_hand()
    tdown[3] = Landmark3D(0.42, 0.52)
    tdown[4] = Landmark3D(0.42, 0.66)
    assert classify_hand_landmarks(tdown) == GestureType.THUMBS_DOWN


def test_wave_detector_and_safe_action_mapper() -> None:
    wave = WaveDetector()
    detected = False
    for x in (0.3, 0.5, 0.32, 0.52, 0.31, 0.54):
        detected = wave.update(x)
    assert detected is True

    mapper = GestureActionMapper(cooldown_seconds=1.0)
    assert mapper.resolve(GestureType.THUMBS_UP, now=10.0) == "confirm_proposed_action"
    # Debounced within cooldown
    assert mapper.resolve(GestureType.THUMBS_UP, now=10.2) is None
    assert mapper.resolve(GestureType.THUMBS_UP, now=11.5) == "confirm_proposed_action"

    with pytest.raises(ValueError, match="safety"):
        mapper.set_mapping(GestureType.OPEN_PALM, "run_shell")


def test_vision_subsystem_privacy_defaults_and_frame_analysis(tmp_path: Path) -> None:
    vision = VisionSubsystem(models_dir=tmp_path / "no_models")

    # Privacy invariant: camera MUST be off by default
    assert vision.camera_active is False
    assert vision.status()["continuous_recording"] is False
    assert vision.status()["cloud_upload"] is False
    assert vision.capture_and_analyze() is None

    # Synthetic blank BGR frame runs locally without crashing
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    result = vision.analyze_frame(blank)
    assert result.camera_active is False
    assert result.faces == ()
    assert "OpenCV local cascades active" in result.backend_notes[0]

    # Expression cues remain conservative
    assert classify_visible_expression_cue({"mouthSmileLeft": 0.8}) == "visible_smile_cue"
    assert classify_visible_expression_cue(None, smile_detected=False) == "neutral_or_relaxed"
