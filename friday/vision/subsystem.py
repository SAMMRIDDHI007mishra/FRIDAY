"""Privacy-first local Computer Vision subsystem ("Eyes of FRIDAY")."""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from friday.vision.gestures import GestureActionMapper, WaveDetector, classify_hand_landmarks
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
    Landmark3D,
    VisionFrameResult,
)
from friday.vision.onnx_detectors import OnnxHandDetector, YoloXObjectDetector, YuNetFaceDetector

logger = logging.getLogger(__name__)

DEFAULT_VISION_MODELS_DIR = Path("models/vision")
_PREVIEW_INTERVAL_S = 0.1  # up to ~10 fps
_PREVIEW_IDLE_S = 3.0

_EXPRESSION_PHRASES: dict[str, str] = {
    "visible_smile_cue": "You appear to be smiling",
    "visible_brow_furrow_cue": "You appear to be slightly frowning or concentrating",
    "visible_mouth_open_cue": "Your mouth appears open",
    "neutral_or_relaxed": "Your expression looks neutral and relaxed",
}

_GAZE_PHRASES: dict[str, str] = {
    "facing_camera": "facing the camera",
    "looking_left": "looking to the left",
    "looking_right": "looking to the right",
    "looking_up": "looking upward",
    "looking_down": "looking downward",
}


def _dominant_color_name(frame_bgr: np.ndarray, bbox: BoundingBox) -> str:
    """Estimate a simple natural color descriptor for a cropped object region."""
    h, w = frame_bgr.shape[:2]
    x1, y1 = max(0, bbox.x), max(0, bbox.y)
    x2, y2 = min(w, bbox.x + bbox.width), min(h, bbox.y + bbox.height)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return ""
    # Focus on center 60% of the box to reduce background bleed
    dx, dy = int((x2 - x1) * 0.2), int((y2 - y1) * 0.2)
    crop = frame_bgr[y1 + dy : y2 - dy, x1 + dx : x2 - dx]
    if crop.size == 0:
        return ""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    med_h, med_s, med_v = np.median(hsv.reshape(-1, 3), axis=0)
    if med_v < 50:
        return "dark"
    if med_s < 40:
        return "white" if med_v > 185 else "gray"
    if med_h < 10 or med_h >= 170:
        return "red"
    if med_h < 24:
        return "orange"
    if med_h < 36:
        return "yellow"
    if med_h < 82:
        return "green"
    if med_h < 128:
        return "blue"
    return "purple"


def _hand_bbox_px(hand: HandObservation, width: int, height: int, pad: float = 0.09) -> tuple[float, float, float, float] | None:
    if not hand.landmarks:
        return None
    xs = [p.x * width for p in hand.landmarks]
    ys = [p.y * height for p in hand.landmarks]
    px_pad_x = width * pad
    px_pad_y = height * pad
    return (min(xs) - px_pad_x, min(ys) - px_pad_y, max(xs) + px_pad_x, max(ys) + px_pad_y)


def _boxes_overlap_or_close(a: tuple[float, float, float, float], b: BoundingBox) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = float(b.x), float(b.y), float(b.x + b.width), float(b.y + b.height)
    return not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1)


def _associate_held_objects(
    hands: tuple[HandObservation, ...] | list[HandObservation],
    objects: tuple[DetectedObject, ...] | list[DetectedObject],
    width: int,
    height: int,
) -> tuple[list[DetectedObject], list[DetectedObject]]:
    """Separate objects likely held in a visible hand from background objects."""
    if not objects:
        return [], []
    non_person = [o for o in objects if o.label.lower() != "person"]
    if not hands:
        return [], non_person

    hand_boxes = [hb for h in hands if (hb := _hand_bbox_px(h, width, height)) is not None]
    if not hand_boxes:
        return [], non_person

    held: list[DetectedObject] = []
    background: list[DetectedObject] = []
    for obj in non_person:
        if any(_boxes_overlap_or_close(hb, obj.bbox) for hb in hand_boxes):
            held.append(obj)
        else:
            background.append(obj)
    return held, background


def _format_natural_list(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _article(noun: str) -> str:
    return "an" if noun[:1].lower() in "aeiou" else "a"


def list_available_cameras(max_index: int = 4) -> list[int]:
    """Probe local camera indices quickly without keeping any capture device open."""
    available: list[int] = []
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    for idx in range(max(1, max_index)):
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            available.append(idx)
        cap.release()
    return available


class VisionSubsystem:
    """Opt-in webcam perception pipeline with strict privacy guarantees and immediate kill switch."""

    def __init__(
        self,
        models_dir: Path = DEFAULT_VISION_MODELS_DIR,
        gesture_mapper: GestureActionMapper | None = None,
        event_bus=None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.gesture_mapper = gesture_mapper or GestureActionMapper()
        self.wave_detector = WaveDetector()
        self.event_bus = event_bus

        # Privacy invariant: camera is ALWAYS disabled by default until user enables it.
        self._camera_active: bool = False
        self._camera_index: int = 0
        self._capture: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        # OpenCV/ONNX detector instances are not thread-safe: one analysis at a time.
        self._analyze_lock = threading.Lock()
        self._preview_stop = threading.Event()
        self._last_viewed_at: float = 0.0
        self._frame_seq: int = 0
        self._last_result: VisionFrameResult | None = None
        self._last_frame_shape: tuple[int, int] = (480, 640)
        self._last_object_labels: dict[int, str] = {}
        self._last_objects_cache: list[DetectedObject] = []
        self._last_objects_at: float = 0.0
        self._object_interval_s: float = 1.2
        self._last_held_descriptions: list[str] = []
        self._last_bg_descriptions: list[str] = []
        self._last_annotated_jpeg: bytes | None = None

        # Always-available built-in OpenCV Haar Cascades (100% local, zero downloads required)
        cascades = Path(cv2.data.haarcascades)
        self._face_cascade = cv2.CascadeClassifier(str(cascades / "haarcascade_frontalface_default.xml"))
        self._eye_cascade = cv2.CascadeClassifier(str(cascades / "haarcascade_eye.xml"))
        self._smile_cascade = cv2.CascadeClassifier(str(cascades / "haarcascade_smile.xml"))

        # Local OpenCV/ONNX detectors (safe under Windows App Control)
        self._yunet_face: YuNetFaceDetector | None = None
        self._onnx_hand: OnnxHandDetector | None = None
        self._yolox_obj: YoloXObjectDetector | None = None

        # Optional MediaPipe Tasks landmarkers (if .task bundles exist and OS allows DLL)
        self._mp_face_landmarker = None
        self._mp_hand_landmarker = None
        self._mp_pose_landmarker = None
        self._mp_object_detector = None
        self._backend_notes: list[str] = ["OpenCV local cascades active"]
        self._init_local_onnx_models()
        self._init_optional_mediapipe_tasks()

    def _init_local_onnx_models(self) -> None:
        yunet_path = self.models_dir / "face_detection_yunet_2023mar.onnx"
        palm_path = self.models_dir / "palm_detection_mediapipe_2023feb.onnx"
        hand_path = self.models_dir / "handpose_estimation_mediapipe_2023feb.onnx"
        yolox_path = self.models_dir / "object_detection_yolox_2022nov.onnx"

        if yunet_path.exists():
            try:
                self._yunet_face = YuNetFaceDetector(yunet_path)
                self._backend_notes.append("OpenCV YuNet face + landmarks active")
            except Exception as exc:  # noqa: BLE001
                logger.warning("YuNet init failed: %s", exc)

        if palm_path.exists() and hand_path.exists():
            try:
                self._onnx_hand = OnnxHandDetector(palm_path, hand_path)
                self._backend_notes.append("ONNX 21-point HandPose + gestures active")
            except Exception as exc:  # noqa: BLE001
                logger.warning("ONNX HandDetector init failed: %s", exc)

        if yolox_path.exists():
            try:
                self._yolox_obj = YoloXObjectDetector(yolox_path)
                self._backend_notes.append("ONNX YOLOX 80-class ObjectDetector active")
            except Exception as exc:  # noqa: BLE001
                logger.warning("ONNX YOLOX init failed: %s", exc)

    def _init_optional_mediapipe_tasks(self) -> None:
        face_task = self.models_dir / "face_landmarker.task"
        hand_task = self.models_dir / "hand_landmarker.task"
        pose_task = self.models_dir / "pose_landmarker.task"
        object_task = self.models_dir / "efficientdet_lite0.tflite"

        if not any(p.exists() for p in (face_task, hand_task, pose_task, object_task)):
            return

        try:
            from mediapipe.tasks.python import BaseOptions, vision

            if face_task.exists():
                self._mp_face_landmarker = vision.FaceLandmarker.create_from_options(
                    vision.FaceLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(face_task)),
                        output_face_blendshapes=True,
                        num_faces=2,
                    )
                )
                self._backend_notes.append("MediaPipe FaceLandmarker active")

            if hand_task.exists():
                self._mp_hand_landmarker = vision.HandLandmarker.create_from_options(
                    vision.HandLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(hand_task)),
                        num_hands=2,
                    )
                )
                self._backend_notes.append("MediaPipe HandLandmarker active")

            if pose_task.exists():
                self._mp_pose_landmarker = vision.PoseLandmarker.create_from_options(
                    vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(pose_task)))
                )
                self._backend_notes.append("MediaPipe PoseLandmarker active")

            if object_task.exists():
                self._mp_object_detector = vision.ObjectDetector.create_from_options(
                    vision.ObjectDetectorOptions(
                        base_options=BaseOptions(model_asset_path=str(object_task)),
                        score_threshold=0.45,
                        max_results=5,
                    )
                )
                self._backend_notes.append("MediaPipe ObjectDetector active")
        except Exception as exc:  # noqa: BLE001
            self._mp_face_landmarker = None
            self._mp_hand_landmarker = None
            self._mp_pose_landmarker = None
            self._mp_object_detector = None
            logger.info("MediaPipe Tasks skipped (%s); using OpenCV/ONNX local backends.", exc)
            self._backend_notes.append("MediaPipe C bindings unavailable; using OpenCV/ONNX")

    @property
    def camera_active(self) -> bool:
        return self._camera_active

    def status(self) -> dict[str, object]:
        """Return live camera privacy state and natural summary (plus dev fields kept off speech)."""
        last = self._last_result
        return {
            "camera_active": self._camera_active,
            "camera_index": self._camera_index,
            "indicator_text": "CAMERA LIVE" if self._camera_active else "CAMERA OFF",
            "continuous_recording": False,
            "cloud_upload": False,
            "backends": list(self._backend_notes),
            "last_faces": len(last.faces) if last else 0,
            "last_hands": len(last.hands) if last else 0,
            "last_objects": [o.label for o in last.objects] if last else [],
            "held_objects": list(self._last_held_descriptions) if self._camera_active else [],
            "background_objects": list(self._last_bg_descriptions) if self._camera_active else [],
            "last_gestures": [h.gesture.value for h in last.hands] if last else [],
            "last_summary": self.describe_scene("general") if last and self._camera_active else "Camera is off.",
        }

    def diagnostics(self) -> dict[str, object]:
        """Developer-only technical diagnostics (never injected into spoken answers)."""
        last = self._last_result
        return {
            "camera_active": self._camera_active,
            "backends": list(self._backend_notes),
            "object_interval_s": self._object_interval_s,
            "timestamp": last.timestamp if last else None,
            "faces_count": len(last.faces) if last else 0,
            "hands_count": len(last.hands) if last else 0,
            "objects_count": len(last.objects) if last else 0,
        }

    def start_camera(self, camera_index: int = 0) -> bool:
        """Explicitly open the local webcam after user authorization."""
        with self._lock:
            if self._camera_active and self._capture is not None and self._camera_index == camera_index:
                return True
            if self._capture is not None:
                try:
                    self._capture.release()
                except Exception:  # noqa: BLE001
                    pass
                self._capture = None

            cap = (
                cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
                if os.name == "nt"
                else cv2.VideoCapture(camera_index)
            )
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(camera_index)
            if not cap.isOpened():
                cap.release()
                self._camera_active = False
                return False
            self._capture = cap
            self._camera_index = camera_index
            self._camera_active = True
            self._preview_stop.set()
            self._preview_stop = threading.Event()
            threading.Thread(
                target=self._preview_loop, args=(self._preview_stop,), name="friday-camera", daemon=True
            ).start()
            return True

    def _preview_loop(self, stop: threading.Event) -> None:
        """Analyze frames in the background while someone is watching; otherwise stay idle."""
        while not stop.is_set():
            if time.monotonic() - self._last_viewed_at > _PREVIEW_IDLE_S:
                stop.wait(0.15)
                continue
            started = time.monotonic()
            try:
                if self.capture_and_analyze() is None:
                    stop.wait(0.5)
            except Exception:  # noqa: BLE001 - a bad frame must not end the preview
                logger.exception("Camera preview frame failed")
                stop.wait(1.0)
            stop.wait(max(0.0, _PREVIEW_INTERVAL_S - (time.monotonic() - started)))

    def view_frame(self) -> tuple[int, bytes | None]:
        """Return (sequence, latest preview JPEG) and keep the preview worker awake."""
        self._last_viewed_at = time.monotonic()
        return self._frame_seq, self.get_latest_annotated_jpeg()

    def stop_camera(self) -> None:
        """Immediately shut down the webcam and clear transient frame buffers."""
        self._preview_stop.set()
        with self._lock:
            self._camera_active = False
            if self._capture is not None:
                try:
                    self._capture.release()
                finally:
                    self._capture = None
            self._last_annotated_jpeg = None
            self._last_objects_cache = []
            self._last_held_descriptions = []
            self._last_bg_descriptions = []
            self._last_objects_at = 0.0
            self.wave_detector.reset()

    def capture_and_analyze(self, force_objects: bool = False) -> VisionFrameResult | None:
        """Grab one frame from the active camera, analyze locally, and discard raw video."""
        with self._lock:
            if not self._camera_active or self._capture is None:
                return None
            if time.monotonic() - self._last_viewed_at > _PREVIEW_IDLE_S:
                for _ in range(3):  # Drop frames buffered by the driver while nobody was watching.
                    self._capture.grab()
            ok, frame = self._capture.read()
        if not ok or frame is None:
            return None
        return self.analyze_frame(frame, force_objects=force_objects)

    def capture_raw_jpeg(self) -> bytes | None:
        """Return one fresh frame without overlays, or None while the camera is off."""
        with self._lock:
            if not self._camera_active or self._capture is None:
                return None
            for _ in range(3):
                self._capture.grab()
            ok, frame = self._capture.read()
        if not ok or frame is None:
            return None
        ok, encoded = cv2.imencode(".jpg", frame)
        return encoded.tobytes() if ok else None

    def get_latest_annotated_jpeg(self) -> bytes | None:
        """Return the latest clean annotated JPEG bytes (only while camera is active)."""
        if not self._camera_active:
            return None
        return self._last_annotated_jpeg

    def describe_scene(self, focus: str = "general") -> str:
        """Return a natural, concise visual description with zero raw technical stats."""
        res = self._last_result
        if res is None:
            return "I haven't looked at a frame yet."

        mode = focus.strip().lower()
        held = list(self._last_held_descriptions)
        bg = list(self._last_bg_descriptions)

        if mode == "expression":
            if not res.faces:
                return "I don't see a face clearly right now, so I can't describe an expression."
            f0 = res.faces[0]
            expr = _EXPRESSION_PHRASES.get(f0.visible_expression_cue, "Your expression looks neutral")
            gaze = _GAZE_PHRASES.get(f0.gaze_direction)
            if gaze:
                return f"{expr}, and you appear to be {gaze}. (Based only on visible cues.)"
            return f"{expr}. (Based only on visible cues.)"

        if mode == "held_object":
            if held:
                phrased = [f"{_article(item)} {item}" for item in held[:3]]
                return f"It looks like you're holding {_format_natural_list(phrased)}."
            if res.hands:
                if bg:
                    phrased = [f"{_article(item)} {item}" for item in bg[:3]]
                    return (
                        f"I can see your hand, though I can't clearly tell if you're holding an object. "
                        f"Nearby in view, I see {_format_natural_list(phrased)}."
                    )
                return "I can see your hand, but I don't clearly recognize an object being held."
            if bg:
                phrased = [f"{_article(item)} {item}" for item in bg[:3]]
                return f"I don't see a hand holding anything right now. In the background I see {_format_natural_list(phrased)}."
            return "I don't clearly see a hand or held object in view right now."

        # General natural scene description (no percentages, coordinates, or raw labels)
        sentences: list[str] = []
        if res.faces:
            expr = _EXPRESSION_PHRASES.get(res.faces[0].visible_expression_cue, "")
            gaze = _GAZE_PHRASES.get(res.faces[0].gaze_direction, "")
            if len(res.faces) == 1:
                if expr and gaze:
                    sentences.append(f"I can see you {gaze}; {expr[0].lower()}{expr[1:]}.")
                elif expr:
                    sentences.append(f"{expr}.")
                else:
                    sentences.append("I can see one person in view.")
            else:
                sentences.append(f"I can see {len(res.faces)} people in view.")

        if held:
            phrased = [f"{_article(item)} {item}" for item in held[:3]]
            sentences.append(f"You appear to be holding {_format_natural_list(phrased)}.")
        elif res.hands:
            gesture_map = {
                "open_palm": "showing an open palm",
                "closed_fist": "making a fist",
                "thumbs_up": "giving a thumbs up",
                "thumbs_down": "giving a thumbs down",
                "pointing": "pointing",
                "wave": "waving",
                "two_fingers": "holding up two fingers",
                "raised_hand": "raising a hand",
            }
            g_text = gesture_map.get(res.hands[0].gesture.value)
            if g_text:
                sentences.append(f"I can see your hand {g_text}.")

        if bg:
            phrased = [f"{_article(item)} {item}" for item in bg[:4]]
            sentences.append(f"In view nearby: {_format_natural_list(phrased)}.")

        if not sentences:
            return "The scene looks clear—I don't see any distinct person or familiar objects right now."
        return " ".join(sentences)

    def describe_latest_observation(self, focus: str = "general") -> str:
        """Natural user-facing description of the most recent analyzed frame (no raw stats)."""
        return self.describe_scene(focus=focus)

    def analyze_frame(self, frame_bgr: np.ndarray, force_objects: bool = False) -> VisionFrameResult:
        """Analyze one BGR image frame strictly in memory with throttled heavy object inference."""
        with self._analyze_lock:
            return self._analyze_frame(frame_bgr, force_objects)

    def _analyze_frame(self, frame_bgr: np.ndarray, force_objects: bool) -> VisionFrameResult:
        height, width = frame_bgr.shape[:2]
        self._last_frame_shape = (height, width)
        annotated = frame_bgr.copy()
        faces: list[FaceObservation] = []
        hands: list[HandObservation] = []
        objects: list[DetectedObject] = []
        pose_detected = False
        triggered_action: str | None = None

        # 1. Face detection: MediaPipe FaceLandmarker -> YuNet ONNX -> OpenCV Haar fallback
        if self._mp_face_landmarker is not None:
            import mediapipe as mp

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            mp_face_res = self._mp_face_landmarker.detect(mp_img)
            blendshapes_list = getattr(mp_face_res, "face_blendshapes", []) or []

            for idx, lm_list in enumerate(mp_face_res.face_landmarks or []):
                norm_lms = [Landmark3D(float(p.x), float(p.y), float(p.z)) for p in lm_list]
                xs = [int(p.x * width) for p in norm_lms]
                ys = [int(p.y * height) for p in norm_lms]
                bbox = BoundingBox(
                    x=max(0, min(xs)),
                    y=max(0, min(ys)),
                    width=max(1, max(xs) - min(xs)),
                    height=max(1, max(ys) - min(ys)),
                )
                orientation = estimate_head_orientation(norm_lms, width, height)
                gaze = estimate_gaze_from_orientation(orientation)
                bmap = (
                    {b.category_name: float(b.score) for b in blendshapes_list[idx]}
                    if idx < len(blendshapes_list)
                    else None
                )
                cue = classify_visible_expression_cue(blendshapes=bmap)
                faces.append(
                    FaceObservation(
                        bbox=bbox,
                        eye_count=2,
                        head_orientation=orientation,
                        gaze_direction=gaze,
                        visible_expression_cue=cue,
                    )
                )
        elif self._yunet_face is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            for bbox, orientation, gaze in self._yunet_face.detect(frame_bgr):
                y1, y2 = bbox.y, min(height, bbox.y + bbox.height)
                x1, x2 = bbox.x, min(width, bbox.x + bbox.width)
                roi_gray = gray[y1:y2, x1:x2]
                smiles = (
                    self._smile_cascade.detectMultiScale(roi_gray, scaleFactor=1.7, minNeighbors=20)
                    if roi_gray.size > 0
                    else ()
                )
                cue = classify_visible_expression_cue(smile_detected=len(smiles) > 0)
                faces.append(
                    FaceObservation(
                        bbox=bbox,
                        eye_count=2,
                        head_orientation=orientation,
                        gaze_direction=gaze,
                        visible_expression_cue=cue,
                    )
                )
        else:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            detected_faces = self._face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
            for (fx, fy, fw, fh) in detected_faces:
                roi_gray = gray[fy : fy + fh, fx : fx + fw]
                eyes = self._eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5)
                smiles = self._smile_cascade.detectMultiScale(roi_gray, scaleFactor=1.7, minNeighbors=20)
                cue = classify_visible_expression_cue(smile_detected=len(smiles) > 0)
                faces.append(
                    FaceObservation(
                        bbox=BoundingBox(int(fx), int(fy), int(fw), int(fh)),
                        eye_count=int(len(eyes)),
                        gaze_direction="facing_camera" if len(eyes) >= 2 else "unknown",
                        visible_expression_cue=cue,
                    )
                )

        # 2. Hand landmarks & gestures: MediaPipe -> ONNX Palm+HandPose
        if self._mp_hand_landmarker is not None:
            import mediapipe as mp

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            mp_hand_res = self._mp_hand_landmarker.detect(mp_img)
            handedness_list = mp_hand_res.handedness or []
            for idx, hand_lms in enumerate(mp_hand_res.hand_landmarks or []):
                norm_lms = tuple(Landmark3D(float(p.x), float(p.y), float(p.z)) for p in hand_lms)
                gesture = classify_hand_landmarks(norm_lms)
                if self.wave_detector.update(norm_lms[0].x):
                    gesture = GestureType.WAVE
                label = handedness_list[idx][0].category_name if idx < len(handedness_list) else "Unknown"
                score = float(handedness_list[idx][0].score) if idx < len(handedness_list) else 0.0
                hands.append(HandObservation(handedness=label, gesture=gesture, confidence=round(score, 3), landmarks=norm_lms))
                if triggered_action is None:
                    triggered_action = self.gesture_mapper.resolve(gesture)
        elif self._onnx_hand is not None:
            for label, score, norm_lms in self._onnx_hand.detect(frame_bgr):
                gesture = classify_hand_landmarks(norm_lms)
                if self.wave_detector.update(norm_lms[0].x):
                    gesture = GestureType.WAVE
                hands.append(HandObservation(handedness=label, gesture=gesture, confidence=score, landmarks=norm_lms))
                if triggered_action is None:
                    triggered_action = self.gesture_mapper.resolve(gesture)

        # 3. Pose & Object Detection
        if self._mp_pose_landmarker is not None:
            import mediapipe as mp

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pose_res = self._mp_pose_landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            pose_detected = bool(pose_res.pose_landmarks)

        now_mono = time.monotonic()
        should_run_objects = (
            force_objects
            or (now_mono - self._last_objects_at) >= self._object_interval_s
        )
        if should_run_objects:
            if self._mp_object_detector is not None:
                import mediapipe as mp

                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                obj_res = self._mp_object_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                for det in obj_res.detections or []:
                    cat = det.categories[0]
                    box = det.bounding_box
                    objects.append(
                        DetectedObject(
                            label=str(cat.category_name),
                            confidence=round(float(cat.score), 3),
                            bbox=BoundingBox(int(box.origin_x), int(box.origin_y), int(box.width), int(box.height)),
                        )
                    )
            elif self._yolox_obj is not None:
                objects.extend(self._yolox_obj.detect(frame_bgr))
            self._last_objects_cache = list(objects)
            self._last_objects_at = now_mono
        else:
            objects.extend(self._last_objects_cache)

        held_objs, bg_objs = _associate_held_objects(hands, objects, width, height)
        self._last_held_descriptions = [
            f"{_dominant_color_name(frame_bgr, o.bbox)} {o.label}".strip() for o in held_objs
        ]
        self._last_bg_descriptions = [o.label for o in bg_objs]
        held_ids = {id(o) for o in held_objs}

        # Clean, minimal preview overlay (no raw confidence percentages or snake_case cues)
        indicator = "LIVE • LOCAL" if self._camera_active else "ANALYZED"
        for face in faces:
            b = face.bbox
            cv2.rectangle(annotated, (b.x, b.y), (b.x + b.width, b.y + b.height), (56, 189, 248), 1)
        for hand in hands:
            for pt in hand.landmarks:
                cx, cy = int(pt.x * width), int(pt.y * height)
                cv2.circle(annotated, (cx, cy), 2, (125, 211, 252), -1)
        for obj in objects:
            if obj.label.lower() == "person":
                continue
            b = obj.bbox
            is_held = id(obj) in held_ids
            color = (56, 189, 248) if is_held else (100, 165, 130)
            tag = f"{obj.label} (held)" if is_held else obj.label
            cv2.rectangle(annotated, (b.x, b.y), (b.x + b.width, b.y + b.height), color, 2 if is_held else 1)
            cv2.putText(annotated, tag, (b.x, max(20, b.y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

        ok_jpg, encoded = cv2.imencode(".jpg", annotated)
        with self._lock:
            if ok_jpg and self._camera_active:
                self._last_annotated_jpeg = encoded.tobytes()
                self._frame_seq += 1

        result = VisionFrameResult(
            timestamp=datetime.now(timezone.utc).isoformat(),
            camera_active=self._camera_active,
            indicator_text=indicator,
            faces=tuple(faces),
            hands=tuple(hands),
            objects=tuple(objects),
            pose_detected=pose_detected,
            triggered_action=triggered_action,
            backend_notes=tuple(self._backend_notes),
        )
        self._last_result = result
        if self.event_bus is not None and (faces or hands or objects or triggered_action):
            self.event_bus.publish(
                "vision_event",
                "vision",
                {
                    "faces": len(faces),
                    "gestures": [h.gesture.value for h in hands],
                    "objects": [o.label for o in objects],
                    "triggered_action": triggered_action,
                },
            )
        return result
