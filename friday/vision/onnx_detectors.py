"""OpenCV DNN / ONNX Runtime local vision detectors (no blocked C-extension bindings)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from friday.vision.models import (
    BoundingBox,
    DetectedObject,
    HeadOrientation,
    Landmark3D,
)

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


def _generate_palm_anchors() -> np.ndarray:
    """Generate the 2016 MediaPipe SSD palm anchors (24x24x2 + 12x12x6)."""
    anchors: list[list[float]] = []
    for grid_size, count in ((24, 2), (12, 6)):
        for y in range(grid_size):
            cy = (y + 0.5) / grid_size
            for x in range(grid_size):
                cx = (x + 0.5) / grid_size
                for _ in range(count):
                    anchors.append([cx, cy])
    return np.asarray(anchors, dtype=np.float64)


class YuNetFaceDetector:
    """OpenCV FaceDetectorYN wrapper returning face boxes and coarse head pose from 5 landmarks."""

    def __init__(self, model_path: Path, score_threshold: float = 0.65) -> None:
        self.model_path = str(model_path)
        self.score_threshold = score_threshold
        self._detector = cv2.FaceDetectorYN.create(
            self.model_path,
            "",
            (320, 320),
            score_threshold,
            0.3,
            5000,
        )

    def detect(self, frame_bgr: np.ndarray) -> list[tuple[BoundingBox, HeadOrientation, str]]:
        h, w = frame_bgr.shape[:2]
        self._detector.setInputSize((w, h))
        _ok, raw = self._detector.detect(frame_bgr)
        if raw is None or len(raw) == 0:
            return []

        results: list[tuple[BoundingBox, HeadOrientation, str]] = []
        for row in raw:
            x, y, bw, bh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            rx, ry = float(row[4]), float(row[5])
            lx, ly = float(row[6]), float(row[7])
            nx, ny = float(row[8]), float(row[9])
            eye_mid_x = (rx + lx) / 2.0
            eye_mid_y = (ry + ly) / 2.0
            eye_dist = max(1.0, float(np.hypot(lx - rx, ly - ry)))

            yaw = float(((nx - eye_mid_x) / eye_dist) * 45.0)
            pitch = float((((ny - eye_mid_y) / eye_dist) - 0.55) * 45.0)
            roll = float(np.degrees(np.arctan2(ly - ry, lx - rx)))
            orientation = HeadOrientation(
                yaw_deg=round(yaw, 1),
                pitch_deg=round(pitch, 1),
                roll_deg=round(roll, 1),
            )
            if yaw > 15:
                gaze = "looking_right"
            elif yaw < -15:
                gaze = "looking_left"
            elif pitch > 14:
                gaze = "looking_down"
            elif pitch < -14:
                gaze = "looking_up"
            else:
                gaze = "facing_camera"

            bbox = BoundingBox(
                x=max(0, x),
                y=max(0, y),
                width=max(1, bw),
                height=max(1, bh),
            )
            results.append((bbox, orientation, gaze))
        return results


class OnnxHandDetector:
    """Two-stage MediaPipe Palm + 21-point HandPose detector running via OpenCV DNN."""

    def __init__(self, palm_model_path: Path, hand_model_path: Path) -> None:
        self._palm_net = cv2.dnn.readNet(str(palm_model_path))
        self._hand_net = cv2.dnn.readNet(str(hand_model_path))
        self._anchors = _generate_palm_anchors()
        self._palm_size = np.array([192, 192])
        self._hand_size = np.array([224, 224])

    def _detect_palms(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        ratio = min(self._palm_size / np.array([h, w]))
        resized_hw = (np.array([h, w]) * ratio).astype(np.int32)
        resized = cv2.resize(frame_bgr, (int(resized_hw[1]), int(resized_hw[0])))
        pad_h = int(self._palm_size[0] - resized_hw[0])
        pad_w = int(self._palm_size[1] - resized_hw[1])
        left = pad_w // 2
        top = pad_h // 2
        padded = cv2.copyMakeBorder(
            resized, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = rgb[np.newaxis, :, :, :]
        pad_bias = (np.array([left, top], dtype=np.float64) / ratio).astype(np.int32)

        self._palm_net.setInput(blob)
        out = self._palm_net.forward(self._palm_net.getUnconnectedOutLayersNames())
        # Identify score tensor [1, 2016, 1] vs box tensor [1, 2016, 18]
        if out[0].shape[-1] == 1:
            scores_raw, boxes_raw = out[0][0, :, 0], out[1][0]
        else:
            boxes_raw, scores_raw = out[0][0], out[1][0, :, 0]

        scores = 1.0 / (1.0 + np.exp(-np.clip(scores_raw.astype(np.float64), -30.0, 30.0)))
        scale = float(max(w, h))
        cxy = boxes_raw[:, :2] / self._palm_size
        wh = boxes_raw[:, 2:4] / self._palm_size
        xy1 = (cxy - wh / 2.0 + self._anchors) * scale
        xy2 = (cxy + wh / 2.0 + self._anchors) * scale
        boxes = np.concatenate([xy1, xy2], axis=1) - [pad_bias[0], pad_bias[1], pad_bias[0], pad_bias[1]]

        keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.55, 0.3, top_k=5)
        if len(keep) == 0:
            return np.empty((0, 19), dtype=np.float64)
        keep_idx = np.asarray(keep).reshape(-1)
        sel_boxes = boxes[keep_idx]
        sel_scores = scores[keep_idx]
        sel_lms = (boxes_raw[keep_idx, 4:].reshape(-1, 7, 2) / self._palm_size)
        sel_lms = (sel_lms + self._anchors[keep_idx, np.newaxis, :]) * scale - pad_bias
        return np.c_[sel_boxes.reshape(-1, 4), sel_lms.reshape(-1, 14), sel_scores.reshape(-1, 1)]

    @staticmethod
    def _crop_and_pad(image: np.ndarray, palm_bbox: np.ndarray, for_rotation: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        wh = palm_bbox[1] - palm_bbox[0]
        shift = np.array([0.0, 0.0]) if for_rotation else np.array([0.0, -0.4])
        enlarge = 4.0 if for_rotation else 3.0
        shifted = palm_bbox + shift * wh
        center = np.sum(shifted, axis=0) / 2.0
        half = (shifted[1] - shifted[0]) * enlarge / 2.0
        box = np.array([center - half, center + half], dtype=np.int32)
        box[:, 0] = np.clip(box[:, 0], 0, image.shape[1])
        box[:, 1] = np.clip(box[:, 1], 0, image.shape[0])
        crop = image[box[0][1] : box[1][1], box[0][0] : box[1][0], :]
        if crop.size == 0:
            return np.zeros((32, 32, 3), dtype=image.dtype), box, box[0]
        side = max(1, int(np.linalg.norm(crop.shape[:2]) if for_rotation else max(crop.shape[:2])))
        pad_h = max(0, side - crop.shape[0])
        pad_w = max(0, side - crop.shape[1])
        left, top = pad_w // 2, pad_h // 2
        padded = cv2.copyMakeBorder(
            crop, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        bias = box[0] - np.array([left, top], dtype=np.int32)
        return padded, box, bias

    def detect(self, frame_bgr: np.ndarray) -> list[tuple[str, float, tuple[Landmark3D, ...]]]:
        h, w = frame_bgr.shape[:2]
        palms = self._detect_palms(frame_bgr)
        if len(palms) == 0:
            return []

        hands: list[tuple[str, float, tuple[Landmark3D, ...]]] = []
        for palm in palms[:2]:
            palm_bbox = palm[0:4].reshape(2, 2)
            cropped, _, pad_bias = self._crop_and_pad(frame_bgr, palm_bbox, for_rotation=True)
            if cropped.shape[0] < 8 or cropped.shape[1] < 8:
                continue
            rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
            palm_lms = palm[4:18].reshape(7, 2) - pad_bias
            p1, p2 = palm_lms[0], palm_lms[2]
            radians = np.pi / 2.0 - np.arctan2(-(p2[1] - p1[1]), p2[0] - p1[0])
            radians = radians - 2.0 * np.pi * np.floor((radians + np.pi) / (2.0 * np.pi))
            angle = float(np.rad2deg(radians))
            center_box = np.sum(palm_bbox - pad_bias, axis=0) / 2.0
            rot_mat = cv2.getRotationMatrix2D(tuple(center_box), angle, 1.0)
            rotated_img = cv2.warpAffine(rgb, rot_mat, (rgb.shape[1], rgb.shape[0]))
            homog = np.c_[palm_lms, np.ones(palm_lms.shape[0])]
            rot_lms = np.array([np.dot(homog, rot_mat[0]), np.dot(homog, rot_mat[1])])
            rot_box = np.array([np.amin(rot_lms, axis=1), np.amax(rot_lms, axis=1)])
            hand_crop, rot_box_adj, _ = self._crop_and_pad(rotated_img, rot_box, for_rotation=False)
            blob = cv2.resize(hand_crop, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

            self._hand_net.setInput(blob[np.newaxis, :, :, :])
            out = self._hand_net.forward(self._hand_net.getUnconnectedOutLayersNames())
            # Match outputs by shape: 63-dim screen landmarks, 1-dim conf, 1-dim handedness
            vec63 = [arr for arr in out if arr.size == 63]
            scal1 = [arr for arr in out if arr.size == 1]
            if not vec63 or len(scal1) < 2:
                continue
            lms_raw = vec63[0][0].reshape(21, 3).copy()
            conf = float(scal1[0].reshape(-1)[0])
            handed = float(scal1[1].reshape(-1)[0])
            if conf < 0.65:
                continue

            wh_rot = rot_box_adj[1] - rot_box_adj[0]
            scale_f = max(wh_rot / self._hand_size)
            lms_raw[:, :2] = (lms_raw[:, :2] - self._hand_size / 2.0) * scale_f
            lms_raw[:, 2] = lms_raw[:, 2] * scale_f
            c_rot = cv2.getRotationMatrix2D((0, 0), angle, 1.0)
            rot_back = np.dot(lms_raw[:, :2], c_rot[:, :2])
            rot_comp = np.array([[rot_mat[0][0], rot_mat[1][0]], [rot_mat[0][1], rot_mat[1][1]]])
            trans_comp = np.array([rot_mat[0][2], rot_mat[1][2]])
            inv_trans = np.array([-np.dot(rot_comp[0], trans_comp), -np.dot(rot_comp[1], trans_comp)])
            inv_mat = np.c_[rot_comp, inv_trans]
            center_pt = np.append(np.sum(rot_box_adj, axis=0) / 2.0, 1.0)
            orig_center = np.array([np.dot(center_pt, inv_mat[0]), np.dot(center_pt, inv_mat[1])])
            lms_raw[:, :2] = rot_back + orig_center + pad_bias

            norm_lms = tuple(
                Landmark3D(
                    x=float(np.clip(pt[0] / max(1, w), 0.0, 1.0)),
                    y=float(np.clip(pt[1] / max(1, h), 0.0, 1.0)),
                    z=float(pt[2] / max(1, w)),
                )
                for pt in lms_raw
            )
            label = "Right" if handed >= 0.5 else "Left"
            hands.append((label, round(conf, 3), norm_lms))
        return hands


class YoloXObjectDetector:
    """Local COCO 80-class object detector running object_detection_yolox_2022nov.onnx."""

    def __init__(self, model_path: Path, conf_threshold: float = 0.45, nms_threshold: float = 0.45) -> None:
        self._net = cv2.dnn.readNet(str(model_path))
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.input_size = (640, 640)
        grids = []
        strides_arr = []
        for stride in (8, 16, 32):
            hs, ws = 640 // stride, 640 // stride
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
            grids.append(grid)
            strides_arr.append(np.full((1, grid.shape[1], 1), stride))
        self._grids = np.concatenate(grids, 1)
        self._strides = np.concatenate(strides_arr, 1)

    def detect(self, frame_bgr: np.ndarray, max_results: int = 8) -> list[DetectedObject]:
        h, w = frame_bgr.shape[:2]
        ratio = min(640.0 / h, 640.0 / w)
        new_w, new_h = int(w * ratio), int(h * ratio)
        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded = np.full((640, 640, 3), 114.0, dtype=np.float32)
        padded[:new_h, :new_w] = resized.astype(np.float32)
        blob = np.transpose(padded, (2, 0, 1))[np.newaxis, :, :, :]

        self._net.setInput(blob)
        out = self._net.forward(self._net.getUnconnectedOutLayersNames())[0][0]
        dets = out.copy()
        dets[:, :2] = (dets[:, :2] + self._grids[0]) * self._strides[0]
        dets[:, 2:4] = np.exp(dets[:, 2:4]) * self._strides[0]

        boxes_xywh = np.empty_like(dets[:, :4])
        boxes_xywh[:, 0] = dets[:, 0] - dets[:, 2] / 2.0
        boxes_xywh[:, 1] = dets[:, 1] - dets[:, 3] / 2.0
        boxes_xywh[:, 2] = dets[:, 2]
        boxes_xywh[:, 3] = dets[:, 3]

        scores = dets[:, 4:5] * dets[:, 5:]
        max_scores = np.amax(scores, axis=1)
        class_ids = np.argmax(scores, axis=1)

        mask = max_scores >= self.conf_threshold
        if not np.any(mask):
            return []

        boxes_f = boxes_xywh[mask]
        scores_f = max_scores[mask]
        classes_f = class_ids[mask]
        keep = cv2.dnn.NMSBoxesBatched(
            boxes_f.tolist(),
            scores_f.tolist(),
            classes_f.tolist(),
            self.conf_threshold,
            self.nms_threshold,
        )
        if len(keep) == 0:
            return []

        objects: list[DetectedObject] = []
        for idx in np.asarray(keep).reshape(-1)[:max_results]:
            bx, by, bw, bh = boxes_f[idx] / ratio
            cid = int(classes_f[idx])
            label = COCO_CLASSES[cid] if 0 <= cid < len(COCO_CLASSES) else f"class_{cid}"
            objects.append(
                DetectedObject(
                    label=label,
                    confidence=round(float(scores_f[idx]), 3),
                    bbox=BoundingBox(
                        x=max(0, int(bx)),
                        y=max(0, int(by)),
                        width=max(1, int(bw)),
                        height=max(1, int(bh)),
                    ),
                )
            )
        return objects
