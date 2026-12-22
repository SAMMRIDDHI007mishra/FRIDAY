"""Privacy-first local Computer Vision subsystem ("Eyes of FRIDAY")."""

from __future__ import annotations

import logging
import os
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
from friday.vision.onnx_detectors import OnnxHandDetector, YoloXObjectDetector, YuNetFaceDetector

logger = logging.getLogger(__name__)

DEFAULT_VISION_MODELS_DIR = Path("models/vision")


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
        self._last_result: VisionFrameResult | None = None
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
        """Return live camera privacy state and loaded vision capabilities."""
        last = self._last_result
        return {
            "camera_active": self._camera_active,
            "camera_index": self._camera_index,
            "indicator_text": "CAMERA LIVE (LOCAL ONLY)" if self._camera_active else "CAMERA OFF",
            "continuous_recording": False,
            "cloud_upload": False,
            "backends": list(self._backend_notes),
            "last_faces": len(last.faces) if last else 0,
            "last_hands": len(last.hands) if last else 0,
            "last_objects": [o.label for o in last.objects] if last else [],
            "last_gestures": [h.gesture.value for h in last.hands] if last else [],
            "last_summary": self.describe_latest_observation() if last and self._camera_active else "Camera is off.",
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

    def describe_latest_observation(self) -> str:
        """Summarize the most recent analyzed frame in clear natural language."""
        res = self._last_result
        if res is None:
            return "No frame analyzed yet."
        parts: list[str] = []
        if res.faces:
            f0 = res.faces[0]
            pose = (
                f" (yaw {f0.head_orientation.yaw_deg}°, pitch {f0.head_orientation.pitch_deg}°)"
                if f0.head_orientation
                else ""
            )
            parts.append(
                f"{len(res.faces)} face(s) detected, gaze={f0.gaze_direction}{pose}, cue={f0.visible_expression_cue}"
            )
        else:
            parts.append("0 faces detected")

        if res.hands:
            hand_desc = ", ".join(f"{h.handedness} hand ({h.gesture.value})" for h in res.hands)
            parts.append(f"Hands: {hand_desc}")

        if res.objects:
            obj_desc = ", ".join(f"{o.label} ({int(o.confidence * 100)}%)" for o in res.objects)
            parts.append(f"Objects: {obj_desc}")

        if res.triggered_action:
            parts.append(f"Gesture action: {res.triggered_action}")

        return "; ".join(parts)

    def analyze_frame(self, frame_bgr: np.ndarray) -> VisionFrameResult:
        """Analyze one BGR image frame strictly in memory (never saves video to disk)."""
        height, width = frame_bgr.shape[:2]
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

        # Draw local HUD indicator and detections on annotated preview frame
        indicator = "CAMERA LIVE (LOCAL ONLY)" if self._camera_active else "FRAME ANALYSIS (LOCAL)"
        cv2.rectangle(annotated, (0, 0), (width, 32), (18, 28, 38), -1)
        cv2.circle(annotated, (16, 16), 6, (0, 220, 255) if self._camera_active else (140, 140, 140), -1)
        cv2.putText(annotated, indicator, (30, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 1)
        for face in faces:
            b = face.bbox
            cv2.rectangle(annotated, (b.x, b.y), (b.x + b.width, b.y + b.height), (0, 220, 255), 2)
            label = f"{face.gaze_direction} | {face.visible_expression_cue}"
            cv2.putText(annotated, label, (b.x, max(46, b.y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1)
        for hand in hands:
            for pt in hand.landmarks:
                cx, cy = int(pt.x * width), int(pt.y * height)
                cv2.circle(annotated, (cx, cy), 3, (56, 189, 248), -1)
            if hand.landmarks:
                wx, wy = int(hand.landmarks[0].x * width), int(hand.landmarks[0].y * height)
                cv2.putText(
                    annotated,
                    f"{hand.handedness}: {hand.gesture.value}",
                    (max(8, wx - 40), max(50, wy - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (125, 211, 252),
                    1,
                )
        for obj in objects:
            b = obj.bbox
            cv2.rectangle(annotated, (b.x, b.y), (b.x + b.width, b.y + b.height), (34, 197, 94), 2)
            cv2.putText(
                annotated,
                f"{obj.label} {int(obj.confidence * 100)}%",
                (b.x, max(46, b.y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (134, 239, 172),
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
