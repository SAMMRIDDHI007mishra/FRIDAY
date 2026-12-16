"""Geometric hand landmark gesture classification and safe gesture-to-action mapping."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Sequence

from friday.vision.models import GestureType, Landmark3D

# Safe default mappings; dangerous actions are explicitly disallowed from gesture triggers.
DEFAULT_GESTURE_MAPPINGS: dict[GestureType, str] = {
    GestureType.OPEN_PALM: "pause_interaction",
    GestureType.THUMBS_UP: "confirm_proposed_action",
    GestureType.THUMBS_DOWN: "reject_proposed_action",
    GestureType.WAVE: "wake_attention",
    GestureType.POINTING: "identify_pointing_region",
    GestureType.RAISED_HAND: "request_turn",
}

PROHIBITED_GESTURE_ACTIONS: frozenset[str] = frozenset(
    {
        "run_shell",
        "delete_file",
        "unlock_system",
        "activate_relay",
        "emergency_override",
    }
)


def classify_hand_landmarks(landmarks: Sequence[Landmark3D]) -> GestureType:
    """Classify a 21-point MediaPipe hand skeleton into FRIDAY's gesture vocabulary."""
    if len(landmarks) < 21:
        return GestureType.UNKNOWN

    wrist = landmarks[0]

    # Index(8/6), Middle(12/10), Ring(16/14), Pinky(20/18)
    # In image coordinates (y increases downward), finger tip y < pip y means extended upward.
    index_up = landmarks[8].y < landmarks[6].y
    middle_up = landmarks[12].y < landmarks[10].y
    ring_up = landmarks[16].y < landmarks[14].y
    pinky_up = landmarks[20].y < landmarks[18].y

    four_fingers_curled = not index_up and not middle_up and not ring_up and not pinky_up
    four_fingers_up = index_up and middle_up and ring_up and pinky_up

    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    index_mcp = landmarks[5]

    # Thumb vertical orientation for thumbs up / thumbs down when other fingers are curled
    if four_fingers_curled:
        thumb_vertical_delta = thumb_tip.y - thumb_ip.y
        if thumb_vertical_delta < -0.05 and thumb_tip.y < index_mcp.y:
            return GestureType.THUMBS_UP
        if thumb_vertical_delta > 0.05 and thumb_tip.y > index_mcp.y:
            return GestureType.THUMBS_DOWN
        return GestureType.CLOSED_FIST

    if index_up and not middle_up and not ring_up and not pinky_up:
        return GestureType.POINTING

    if index_up and middle_up and not ring_up and not pinky_up:
        return GestureType.TWO_FINGERS

    if four_fingers_up:
        # Raised hand vs open palm: wrist noticeably lower in frame (y > 0.65) with high fingertips
        if wrist.y > 0.7 and landmarks[12].y < 0.35:
            return GestureType.RAISED_HAND
        return GestureType.OPEN_PALM

    return GestureType.UNKNOWN


class WaveDetector:
    """Detects horizontal waving motion from consecutive wrist x-coordinates."""

    def __init__(self, window_size: int = 8, min_oscillation: float = 0.08) -> None:
        self._xs: deque[float] = deque(maxlen=window_size)
        self.min_oscillation = min_oscillation

    def update(self, wrist_x: float) -> bool:
        """Record wrist x position and return True if a wave pattern is observed."""
        self._xs.append(wrist_x)
        if len(self._xs) < 6:
            return False
        span = max(self._xs) - min(self._xs)
        if span < self.min_oscillation:
            return False

        # Count direction reversals across consecutive samples
        diffs = [self._xs[i + 1] - self._xs[i] for i in range(len(self._xs) - 1)]
        signs = [1 if d > 0.01 else (-1 if d < -0.01 else 0) for d in diffs]
        nonzero = [s for s in signs if s != 0]
        reversals = sum(1 for i in range(len(nonzero) - 1) if nonzero[i] != nonzero[i + 1])
        return reversals >= 2

    def reset(self) -> None:
        self._xs.clear()


class GestureActionMapper:
    """Maps recognized gestures to safe, debounced FRIDAY actions."""

    def __init__(
        self,
        mappings: dict[GestureType, str] | None = None,
        cooldown_seconds: float = 1.5,
    ) -> None:
        self.mappings: dict[GestureType, str] = {}
        for gesture, action in (mappings or DEFAULT_GESTURE_MAPPINGS).items():
            self.set_mapping(gesture, action)
        self.cooldown_seconds = cooldown_seconds
        self._last_triggered_at: dict[GestureType, float] = {}

    def set_mapping(self, gesture: GestureType, action: str) -> None:
        """Register or update a safe gesture-to-action mapping."""
        clean_action = action.strip()
        if clean_action in PROHIBITED_GESTURE_ACTIONS:
            raise ValueError(f"Action '{clean_action}' cannot be mapped to a gesture for safety.")
        self.mappings[gesture] = clean_action

    def resolve(self, gesture: GestureType, now: float | None = None) -> str | None:
        """Return mapped action if cooldown has elapsed, else None."""
        action = self.mappings.get(gesture)
        if action is None:
            return None
        current_time = time.monotonic() if now is None else now
        last = self._last_triggered_at.get(gesture, -1e9)
        if current_time - last < self.cooldown_seconds:
            return None
        self._last_triggered_at[gesture] = current_time
        return action
