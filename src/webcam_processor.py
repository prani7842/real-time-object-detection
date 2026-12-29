"""Real-time local webcam object detection using OpenCV and YOLOv8.

Key design choices for beginners:
- Kept separate from video_processor.py so each input source is easy to read.
- Reuses an already-loaded ObjectDetector so YOLO weights stay in memory.
- Uses DirectShow (CAP_DSHOW) first on Windows for faster camera open/release,
  then falls back to OpenCV's default backend if needed.
- Always verifies a real test frame can be captured and releases the camera
  cleanly whenever stopped or when an error occurs.
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
import time

import cv2
import numpy as np

import config
from src.detector import ObjectDetector


@dataclass
class WebcamFrameResult:
    """Real detection output and timing metrics for a single webcam frame."""

    annotated_bgr: np.ndarray
    detection_count: int
    object_counts: dict[str, int]
    fps: float
    inference_time_ms: float


def _open_capture(camera_index: int) -> cv2.VideoCapture:
    """Try opening a local webcam cleanly across Windows and other platforms."""
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()

    # Fallback to OpenCV's default backend
    return cv2.VideoCapture(camera_index)


def check_camera_available(camera_index: int = config.DEFAULT_CAMERA_INDEX) -> tuple[bool, str]:
    """Quickly check whether a local camera index can be opened and read."""
    cap: cv2.VideoCapture | None = None
    try:
        cap = _open_capture(camera_index)
        if not cap.isOpened():
            return (
                False,
                f"No webcam could be opened at camera index {camera_index}. "
                "Make sure a camera is connected, not used by another app, "
                "and allowed in Windows Privacy Settings → Camera.",
            )
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            return (
                False,
                f"Camera index {camera_index} opened, but returned no video frame. "
                "Check camera permissions or try closing Zoom/Teams/Camera apps.",
            )
        return True, f"Camera {camera_index} is available ({frame.shape[1]}×{frame.shape[0]})."
    except Exception as exc:
        return False, f"Error checking camera {camera_index}: {exc}"
    finally:
        if cap is not None:
            cap.release()


class WebcamSession:
    """Manages one OpenCV webcam lifecycle safely with FPS tracking."""

    def __init__(
        self,
        camera_index: int = config.DEFAULT_CAMERA_INDEX,
        width: int = config.WEBCAM_WIDTH,
        height: int = config.WEBCAM_HEIGHT,
    ) -> None:
        if camera_index < 0:
            raise ValueError(f"Camera index must be 0 or higher, got {camera_index}.")
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.cap: cv2.VideoCapture | None = None
        self._last_frame_time: float | None = None
        self._smoothed_fps: float = 0.0

    @property
    def is_opened(self) -> bool:
        """Return True if the camera is currently open and ready."""
        return self.cap is not None and self.cap.isOpened()

    def open(self) -> None:
        """Open the webcam and verify a real frame can be read."""
        if self.is_opened:
            return

        cap = _open_capture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Could not access webcam at camera index {self.camera_index}. "
                "Please check that:\n"
                "1. A webcam is connected and turned on.\n"
                "2. No other app (Zoom, Teams, Camera, etc.) is using it.\n"
                "3. Camera access is enabled in Windows Settings → Privacy & security → Camera."
            )

        # Request a beginner-friendly resolution for smooth CPU performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        ok, test_frame = cap.read()
        if not ok or test_frame is None or test_frame.size == 0:
            cap.release()
            raise RuntimeError(
                f"Webcam {self.camera_index} opened, but could not capture a frame. "
                "This usually means camera permissions are blocked or the camera is busy."
            )

        self.cap = cap
        self._last_frame_time = time.perf_counter()
        self._smoothed_fps = 0.0

    def read_and_detect(
        self,
        detector: ObjectDetector,
        confidence: float = config.DEFAULT_CONFIDENCE,
        iou: float = config.DEFAULT_IOU,
        selected_classes: list[str] | None = None,
    ) -> WebcamFrameResult:
        """Capture one real frame from the webcam and run YOLOv8 detection on it."""
        if not self.is_opened or self.cap is None:
            raise RuntimeError("Webcam is not open. Call open() before reading frames.")

        ok, frame = self.cap.read()
        if not ok or frame is None or frame.size == 0:
            raise RuntimeError(
                "Lost connection to the webcam while capturing a frame. "
                "The camera may have been unplugged or taken over by another app."
            )

        result = detector.detect_image(
            image=frame,
            confidence=confidence,
            iou=iou,
            selected_classes=selected_classes,
            draw_boxes=True,
        )

        # Calculate smoothed real-time FPS (frames per second)
        now = time.perf_counter()
        if self._last_frame_time is not None:
            delta = max(1e-6, now - self._last_frame_time)
            instant_fps = 1.0 / delta
            if self._smoothed_fps == 0.0:
                self._smoothed_fps = instant_fps
            else:
                self._smoothed_fps = 0.8 * self._smoothed_fps + 0.2 * instant_fps
        self._last_frame_time = now

        # Draw a crisp, auto-sized FPS & object count overlay directly on the live frame
        annotated = result.annotated_image
        overlay_text = f"FPS: {self._smoothed_fps:.1f}  |  Objects: {len(result.detections)}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_w, text_h), baseline = cv2.getTextSize(overlay_text, font, 0.62, 2)
        cv2.rectangle(annotated, (8, 8), (24 + text_w, 20 + text_h + baseline), (15, 23, 42), -1)
        cv2.putText(
            annotated,
            overlay_text,
            (16, 14 + text_h),
            font,
            0.62,
            (56, 189, 248),
            2,
            cv2.LINE_AA,
        )

        return WebcamFrameResult(
            annotated_bgr=annotated,
            detection_count=len(result.detections),
            object_counts=result.object_counts,
            fps=round(self._smoothed_fps, 1),
            inference_time_ms=result.inference_time_ms,
        )

    def release(self) -> None:
        """Safely release the webcam device (safe to call multiple times)."""
        if self.cap is not None:
            try:
                self.cap.release()
            finally:
                self.cap = None
        self._last_frame_time = None
        self._smoothed_fps = 0.0

    def __enter__(self) -> WebcamSession:
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
