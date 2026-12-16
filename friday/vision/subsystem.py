"""Privacy-first local Computer Vision subsystem ("Eyes of FRIDAY")."""

from __future__ import annotations

import logging
import threading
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

logger = logging.getLogger(__name__)

DEFAULT_VISION_MODELS_DIR = Path("models/vision")


class VisionSubsystem:
    """Opt-in webcam perception pipeline with strict privacy guarantees and immediate kill switch."""

    def __init__(
        self,
        models_dir: Path = DEFAULT_VISION_MODELS_DIR,
        gesture_mapper: GestureActionMapper | None = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.gesture_mapper = gesture_mapper or GestureActionMapper()
        self.wave_detector = WaveDetector()

        # Privacy invariant: camera is ALWAYS disabled by default until user enables it.
        self._camera_active: bool = False
        self._capture: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._last_result: VisionFrameResult | None = None
        self._last_annotated_jpeg: bytes | None = None

        # Always-available built-in OpenCV Haar Cascades (100% local, zero downloads required)
        cascades = Path(cv2.data.haarcascades)
        self._face_cascade = cv2.CascadeClassifier(str(cascades / "haarcascade_frontalface_default.xml"))
        self._eye_cascade = cv2.CascadeClassifier(str(cascades / "haarcascade_eye.xml"))
        self._smile_cascade = cv2.CascadeClassifier(str(cascades / "haarcascade_smile.xml"))

        # Optional MediaPipe Tasks landmarkers (activated automatically if .task bundles exist)
        self._mp_face_landmarker = None
        self._mp_hand_landmarker = None
        self._mp_pose_landmarker = None
        self._mp_object_detector = None
        self._backend_notes: list[str] = ["OpenCV local cascades active"]
        self._init_optional_mediapipe_tasks()

    def _init_optional_mediapipe_tasks(self) -> None:
        try:
            from mediapipe.tasks.python import BaseOptions, vision
        except Exception as exc:  # noqa: BLE001
            self._backend_notes.append(f"MediaPipe Tasks unavailable: {exc}")
            return

        face_task = self.models_dir / "face_landmarker.task"
        hand_task = self.models_dir / "hand_landmarker.task"
        pose_task = self.models_dir / "pose_landmarker.task"
        object_task = self.models_dir / "efficientdet_lite0.tflite"

        if face_task.exists():
            self._mp_face_landmarker = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(face_task)),
                    output_face_blendshapes=True,
                    num_faces=2,
                )
            )
            self._backend_notes.append("MediaPipe FaceLandmarker active")
        else:
            self._backend_notes.append("Optional face_landmarker.task not in models/vision (using OpenCV face/eye)")

        if hand_task.exists():
            self._mp_hand_landmarker = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(hand_task)),
                    num_hands=2,
                )
            )
            self._backend_notes.append("MediaPipe HandLandmarker active")
        else:
            self._backend_notes.append("Optional hand_landmarker.task not in models/vision")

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

    @property
    def camera_active(self) -> bool:
        return self._camera_active

    def status(self) -> dict[str, object]:
        """Return live camera privacy state and loaded vision capabilities."""
        return {
            "camera_active": self._camera_active,
            "indicator_text": "CAMERA LIVE (LOCAL ONLY)" if self._camera_active else "CAMERA OFF",
            "continuous_recording": False,
            "cloud_upload": False,
            "backends": list(self._backend_notes),
            "last_faces": len(self._last_result.faces) if self._last_result else 0,
            "last_hands": len(self._last_result.hands) if self._last_result else 0,
        }

    def start_camera(self, camera_index: int = 0) -> bool:
        """Explicitly open the local webcam after user authorization."""
        with self._lock:
            if self._camera_active and self._capture is not None:
                return True
            cap = cv2.VideoCapture(camera_index)
            if not cap.isOpened():
                cap.release()
                self._camera_active = False
                return False
            self._capture = cap
            self._camera_active = True
            return True

    def stop_camera(self) -> None:
        """Immediately shut down the webcam and clear transient frame buffers."""
        with self._lock:
            self._camera_active = False
            if self._capture is not None:
                try:
                    self._capture.release()
                finally:
                    self._capture = None
            self._last_annotated_jpeg = None
            self.wave_detector.reset()

    def capture_and_analyze(self) -> VisionFrameResult | None:
        """Grab one frame from the active camera, analyze locally, and discard raw video."""
        with self._lock:
            if not self._camera_active or self._capture is None:
                return None
            ok, frame = self._capture.read()
        if not ok or frame is None:
            return None
        return self.analyze_frame(frame)

    def get_latest_annotated_jpeg(self) -> bytes | None:
        """Return the latest HUD-annotated JPEG bytes (only while camera is active)."""
        if not self._camera_active:
            return None
        return self._last_annotated_jpeg

    def analyze_frame(self, frame_bgr: np.ndarray) -> VisionFrameResult:
        """Analyze one BGR image frame strictly in memory (never saves video to disk)."""
        height, width = frame_bgr.shape[:2]
        annotated = frame_bgr.copy()
        faces: list[FaceObservation] = []
        hands: list[HandObservation] = []
        objects: list[DetectedObject] = []
        pose_detected = False
        triggered_action: str | None = None

        # 1. MediaPipe FaceLandmarker (if bundle present) OR OpenCV Haar baseline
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

        # 2. MediaPipe HandLandmarker (if bundle present)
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
                hands.append(
                    HandObservation(
                        handedness=label,
                        gesture=gesture,
                        confidence=round(score, 3),
                        landmarks=norm_lms,
                    )
                )
                if triggered_action is None:
                    triggered_action = self.gesture_mapper.resolve(gesture)

        # 3. MediaPipe Pose & Object Detection (if bundles present)
        if self._mp_pose_landmarker is not None:
            import mediapipe as mp

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pose_res = self._mp_pose_landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            pose_detected = bool(pose_res.pose_landmarks)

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

        # Draw local HUD indicator and detections on annotated preview frame
        indicator = "CAMERA LIVE (LOCAL ONLY)" if self._camera_active else "FRAME ANALYSIS (LOCAL)"
        cv2.rectangle(annotated, (0, 0), (width, 32), (18, 28, 38), -1)
        cv2.circle(annotated, (16, 16), 6, (0, 220, 255) if self._camera_active else (140, 140, 140), -1)
        cv2.putText(annotated, indicator, (30, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1)
        for face in faces:
            b = face.bbox
            cv2.rectangle(annotated, (b.x, b.y), (b.x + b.width, b.y + b.height), (0, 220, 255), 2)
            cv2.putText(
                annotated,
                face.visible_expression_cue,
                (b.x, max(45, b.y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 220, 255),
                1,
            )

        ok_jpg, encoded = cv2.imencode(".jpg", annotated)
        if ok_jpg and self._camera_active:
            self._last_annotated_jpeg = encoded.tobytes()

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
        return result
