"""Download and verify local OpenCV/ONNX vision models (MIT / Apache-2.0)."""

from __future__ import annotations

from pathlib import Path

import httpx

VISION_MODELS: dict[str, str] = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "palm_detection_mediapipe_2023feb.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx"
    ),
    "handpose_estimation_mediapipe_2023feb.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx"
    ),
    "object_detection_yolox_2022nov.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "object_detection_yolox/object_detection_yolox_2022nov.onnx"
    ),
}


def ensure_vision_models(models_dir: Path = Path("models/vision")) -> dict[str, Path]:
    """Ensure local ONNX vision model files exist, downloading missing ones."""
    target_dir = Path(models_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded: dict[str, Path] = {}

    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        for filename, url in VISION_MODELS.items():
            dest = target_dir / filename
            if dest.exists() and dest.stat().st_size > 0:
                downloaded[filename] = dest
                continue
            response = client.get(url)
            response.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(response.content)
            tmp.replace(dest)
            downloaded[filename] = dest
    return downloaded


if __name__ == "__main__":
    paths = ensure_vision_models()
    for name, path in paths.items():
        print(f"{name}: {path} ({path.stat().st_size:,} bytes)")
