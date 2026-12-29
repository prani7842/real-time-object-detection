"""Optimized frame-by-frame video object detection using OpenCV and YOLOv8.

Key CPU optimizations (without hurting detection quality unnecessarily):
- Reuses a single pre-loaded ObjectDetector (never reloads YOLO weights).
- Optional frame skipping (every 1, 2, 3, or 5 frames):
    * YOLO runs only on analyzed frames.
    * Skipped frames KEEP their original video pixels and carry forward the
      most recent real bounding boxes so playback stays smooth at the original
      video FPS and duration (no choppy drops or speed-up!).
    * Detection statistics count ONLY real YOLO-analyzed frames (no double-counting).
- Optional pre-inference resizing (default max side 640 px, preserving aspect ratio)
  using fast cv2.INTER_AREA interpolation. Detected boxes are accurately scaled
  back onto the original video resolution before drawing.
- Reports honest, real-time measured FPS (both overall throughput FPS and YOLO
  inference-only FPS) and active device (CUDA GPU, Apple MPS, or CPU).
- Encodes browser-playable VP8 (.webm) first, falling back to mp4v (.mp4).
- Always releases VideoCapture and VideoWriter cleanly in a finally block.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable

import cv2
import numpy as np

import config
from src.detector import Detection, ObjectDetector


# ---------------------------------------------------------------------------
# Data structures for video info and processing summaries
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VideoMetadata:
    """Basic details read from an input video before processing starts."""

    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float


@dataclass
class VideoProcessingResult:
    """Real summary metrics and output file path after processing a video."""

    output_path: Path
    mime_type: str
    codec_used: str
    frames_processed: int          # Total frames written to the output video
    frames_analyzed: int           # Frames on which YOLO inference actually ran
    frames_skipped: int            # Frames reusing the most recent real detections
    total_frames: int              # Reported source frame count
    frame_stride: int              # Analyze every Nth frame (1, 2, 3, or 5)
    inference_size: int            # Target max side used before YOLO inference
    device_used: str               # e.g. 'CPU' or 'GPU (CUDA: ...)'
    input_fps: float
    output_fps: float
    avg_processing_fps: float      # Real wall-clock throughput (frames written / s)
    avg_inference_fps: float       # Real YOLO speed (frames analyzed / inference s)
    processing_time_s: float
    width: int                     # Output video width
    height: int                    # Output video height
    source_width: int              # Original input video width
    source_height: int             # Original input video height
    total_detections: int          # Summed across YOLO-analyzed frames only
    class_counts: dict[str, int]
    unique_classes: int
    max_objects_in_frame: int
    avg_confidence: float


# Callback: (frames_written, total_frames, annotated_bgr, frame_det_count, current_fps, frames_analyzed)
ProgressCallback = Callable[[int, int, np.ndarray, int, float, int], None]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def inspect_video(video_path: str | Path) -> VideoMetadata:
    """Open a video briefly to read its resolution, FPS, and frame count."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Video file not found: '{path}'. Please upload a valid MP4, AVI, or MOV file."
        )
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(
            f"Invalid video file: '{path.name}' is empty or not a regular file."
        )

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(
                f"OpenCV could not open '{path.name}'. "
                "The file may be corrupted or use an unsupported codec."
            )

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if width <= 0 or height <= 0:
            raise ValueError(
                f"Video '{path.name}' has invalid dimensions ({width}×{height}). "
                "Please upload a valid MP4, AVI, or MOV video."
            )

        safe_fps = fps if fps > 0 else 25.0
        duration = (total_frames / safe_fps) if total_frames > 0 else 0.0

        return VideoMetadata(
            width=width,
            height=height,
            fps=round(safe_fps, 2),
            total_frames=max(0, total_frames),
            duration_seconds=round(duration, 2),
        )
    finally:
        cap.release()


def resize_for_inference(
    frame: np.ndarray,
    max_size: int = config.DEFAULT_INFERENCE_SIZE,
) -> tuple[np.ndarray, float, float]:
    """Downscale a frame before YOLO inference while keeping its aspect ratio.

    If the frame already fits inside max_size, returns the original frame
    unchanged with scale factors (1.0, 1.0) so zero extra work is performed.
    """
    orig_h, orig_w = frame.shape[:2]
    longest_side = max(orig_h, orig_w)

    if longest_side <= max_size:
        return frame, 1.0, 1.0

    scale = max_size / float(longest_side)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    # INTER_AREA gives crisp downscaling and is very fast in OpenCV
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    scale_x = orig_w / float(new_w)
    scale_y = orig_h / float(new_h)
    return resized, scale_x, scale_y


def rescale_detections(
    detections: list[Detection],
    scale_x: float,
    scale_y: float,
    orig_w: int,
    orig_h: int,
) -> list[Detection]:
    """Map bounding boxes detected on a resized frame back to the original size."""
    if scale_x == 1.0 and scale_y == 1.0:
        return detections

    scaled: list[Detection] = []
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        sx1 = max(0, min(orig_w - 1, int(round(x1 * scale_x))))
        sy1 = max(0, min(orig_h - 1, int(round(y1 * scale_y))))
        sx2 = max(0, min(orig_w - 1, int(round(x2 * scale_x))))
        sy2 = max(0, min(orig_h - 1, int(round(y2 * scale_y))))

        scaled.append(
            Detection(
                class_id=det.class_id,
                class_name=det.class_name,
                confidence=det.confidence,
                bbox=(sx1, sy1, sx2, sy2),
            )
        )
    return scaled


def _open_video_writer(
    output_stem: Path,
    fps: float,
    width: int,
    height: int,
    preferred_format: str = config.DEFAULT_VIDEO_CODEC_MODE,
) -> tuple[cv2.VideoWriter, Path, str, str]:
    """Open an OpenCV VideoWriter in the chosen format with safe fallback.

    - 'webm' (VP80): plays natively inside Streamlit/Chrome/Edge/Firefox, slower on 4K CPU.
    - 'mp4' (mp4v): encodes ~5-10x faster on 4K CPU, best for Download + VLC/Windows Media Player.
    """
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    webm_option = ("VP80", ".webm", "video/webm")
    mp4_option = ("mp4v", ".mp4", "video/mp4")

    candidates = (
        [mp4_option, webm_option]
        if preferred_format == "mp4"
        else [webm_option, mp4_option]
    )

    for codec, ext, mime_type in candidates:
        candidate_path = output_stem.with_suffix(ext)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(candidate_path), fourcc, fps, (width, height))
        if writer.isOpened():
            return writer, candidate_path, mime_type, codec
        writer.release()

    raise RuntimeError(
        "Could not initialize a video encoder (tried VP80/WebM and mp4v/MP4). "
        "Check that OpenCV video support is installed properly and the output folder is writable."
    )


# ---------------------------------------------------------------------------
# Main optimized frame-by-frame video processing function
# ---------------------------------------------------------------------------


def process_video_file(
    video_path: str | Path,
    detector: ObjectDetector,
    output_dir: str | Path = config.OUTPUTS_DIR,
    output_name: str | None = None,
    confidence: float = config.DEFAULT_CONFIDENCE,
    iou: float = config.DEFAULT_IOU,
    selected_classes: list[str] | None = None,
    frame_stride: int = config.DEFAULT_VIDEO_FRAME_STRIDE,
    inference_size: int = config.DEFAULT_INFERENCE_SIZE,
    output_max_side: int | None = None,
    output_format: str = config.DEFAULT_VIDEO_CODEC_MODE,
    max_frames: int | None = None,
    progress_callback: ProgressCallback | None = None,
) -> VideoProcessingResult:
    """Process a video file efficiently using an existing ObjectDetector.

    When frame_stride > 1, YOLO analyzes every Nth frame while skipped frames
    keep their real image pixels and carry forward the latest real bounding boxes
    so the output video preserves the original FPS, duration, and smooth motion.

    Args:
        video_path: Path to the input MP4, AVI, or MOV file.
        detector: Pre-loaded ObjectDetector instance from src/detector.py.
        output_dir: Folder where the annotated output video will be saved.
        output_name: Optional filename stem (without extension) for the output file.
        confidence: Minimum detection confidence score (0.0 to 1.0).
        iou: IoU threshold for duplicate box suppression.
        selected_classes: Optional list of class names to keep.
        frame_stride: Run YOLO every Nth frame (1, 2, 3, or 5 recommended).
        inference_size: Maximum image side used before YOLO inference (480, 640, 960).
        output_max_side: Optional max side for the saved output video (None keeps the
            original resolution, e.g. 3840x2160; pass 1920 or 1280 for faster/smaller
            4K encoding while preserving aspect ratio).
        max_frames: Optional safety limit on total output frames processed.
        progress_callback: Optional callback invoked after each frame is written.

    Returns:
        VideoProcessingResult containing the saved video path and real metrics.
    """
    if frame_stride < 1:
        raise ValueError(f"frame_stride must be at least 1, got {frame_stride}.")
    if inference_size < 160:
        raise ValueError(f"inference_size must be at least 160 px, got {inference_size}.")
    if output_max_side is not None and output_max_side < 320:
        raise ValueError(f"output_max_side must be at least 320 px, got {output_max_side}.")
    if output_format not in ("webm", "mp4"):
        raise ValueError(
            f"Unsupported output_format '{output_format}'. Expected 'webm' or 'mp4'."
        )
    if max_frames is not None and max_frames < 1:
        raise ValueError(f"max_frames must be at least 1, got {max_frames}.")

    metadata = inspect_video(video_path)
    input_path = Path(video_path)

    # Keep original resolution by default (only downscale output if requested)
    out_w, out_h = metadata.width, metadata.height
    if output_max_side is not None and max(metadata.width, metadata.height) > output_max_side:
        out_scale = output_max_side / float(max(metadata.width, metadata.height))
        out_w = max(2, int(round(metadata.width * out_scale)) // 2 * 2)
        out_h = max(2, int(round(metadata.height * out_scale)) // 2 * 2)

    stem = output_name or f"{input_path.stem}_detected_{int(time.time())}"
    output_stem = Path(output_dir) / stem

    # Output keeps the original FPS & duration even when frame_stride > 1
    output_fps = max(1.0, metadata.fps)

    cap = cv2.VideoCapture(str(input_path))
    writer: cv2.VideoWriter | None = None
    output_path: Path | None = None

    class_counter: Counter[str] = Counter()
    total_detections = 0
    confidence_sum = 0.0
    max_objects_in_frame = 0
    frames_written = 0
    frames_analyzed = 0
    frames_skipped = 0
    total_inference_s = 0.0
    last_detections: list[Detection] = []

    start_wall = time.perf_counter()

    try:
        if not cap.isOpened():
            raise ValueError(
                f"OpenCV could not open '{input_path.name}'. "
                "Verify the file is a valid MP4, AVI, or MOV video."
            )

        writer, output_path, mime_type, codec_used = _open_video_writer(
            output_stem=output_stem,
            fps=output_fps,
            width=out_w,
            height=out_h,
            preferred_format=output_format,
        )

        # Store latest detections normalized to output frame dimensions
        out_detections: list[Detection] = []

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            frame_index = frames_written + 1
            should_analyze = (frame_index - 1) % frame_stride == 0

            # Resize output canvas only if a smaller export preset (720p/1080p) was chosen.
            # INTER_LINEAR is much faster than INTER_AREA when downscaling 4K->720p.
            if out_w != frame.shape[1] or out_h != frame.shape[0]:
                base_frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            else:
                base_frame = frame

            if should_analyze:
                # Resize before inference (keeping aspect ratio) to speed up CPU detection
                small_frame, scale_x, scale_y = resize_for_inference(
                    base_frame, max_size=inference_size
                )

                # Run YOLO once without drawing on the small image
                det_result = detector.detect_image(
                    image=small_frame,
                    confidence=confidence,
                    iou=iou,
                    selected_classes=selected_classes,
                    draw_boxes=False,
                    imgsz=inference_size,
                )
                total_inference_s += det_result.inference_time_ms / 1000.0
                frames_analyzed += 1

                # Scale real detections accurately back onto the output frame size
                target_h, target_w = base_frame.shape[:2]
                out_detections = rescale_detections(
                    det_result.detections, scale_x, scale_y, target_w, target_h
                )

                # Accumulate real statistics ONLY from YOLO-analyzed frames
                frame_det_count = len(out_detections)
                total_detections += frame_det_count
                if frame_det_count > max_objects_in_frame:
                    max_objects_in_frame = frame_det_count

                for det in out_detections:
                    class_counter[det.class_name] += 1
                    confidence_sum += det.confidence
            else:
                # Reuse the most recent real boxes on skipped frames for smooth playback
                frames_skipped += 1

            # Draw directly in-place on this fresh video frame (copy=False avoids
            # allocating & copying ~25 MB per 4K frame!).
            annotated = (
                detector.draw_detections(base_frame, out_detections, copy=False)
                if out_detections
                else base_frame
            )

            writer.write(annotated)
            frames_written += 1

            if progress_callback is not None:
                elapsed_now = max(1e-6, time.perf_counter() - start_wall)
                current_fps = frames_written / elapsed_now
                progress_callback(
                    frames_written,
                    max(frames_written, metadata.total_frames),
                    annotated,
                    len(out_detections),
                    current_fps,
                    frames_analyzed,
                )

            if max_frames is not None and frames_written >= max_frames:
                break

        if frames_written == 0:
            raise ValueError(
                f"No readable video frames were found in '{input_path.name}'. "
                "Please check that the video file is not corrupted or empty."
            )

    finally:
        # Always release both handles so output bytes flush cleanly and files aren't locked
        cap.release()
        if writer is not None:
            writer.release()

    elapsed_s = max(0.001, time.perf_counter() - start_wall)
    avg_processing_fps = frames_written / elapsed_s
    avg_inference_fps = (
        frames_analyzed / total_inference_s if total_inference_s > 0 else 0.0
    )
    avg_confidence = (
        (confidence_sum / total_detections) * 100.0 if total_detections > 0 else 0.0
    )

    if output_path is None or not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(
            "Video processing finished, but the output video file was not written properly."
        )

    return VideoProcessingResult(
        output_path=output_path,
        mime_type=mime_type,
        codec_used=codec_used,
        frames_processed=frames_written,
        frames_analyzed=frames_analyzed,
        frames_skipped=frames_skipped,
        total_frames=metadata.total_frames,
        frame_stride=frame_stride,
        inference_size=inference_size,
        device_used=detector.device_label,
        input_fps=metadata.fps,
        output_fps=output_fps,
        avg_processing_fps=round(avg_processing_fps, 2),
        avg_inference_fps=round(avg_inference_fps, 2),
        processing_time_s=round(elapsed_s, 2),
        width=out_w,
        height=out_h,
        source_width=metadata.width,
        source_height=metadata.height,
        total_detections=total_detections,
        class_counts=dict(class_counter),
        unique_classes=len(class_counter),
        max_objects_in_frame=max_objects_in_frame,
        avg_confidence=round(avg_confidence, 1),
    )
