"""YOLOv8 object detection engine for images.

This module wraps Ultralytics YOLO and OpenCV into a clean, reusable class
so the rest of the project can run real object detection without worrying
about low-level model or drawing details.

Important beginner notes:
- OpenCV stores images in BGR color order (Blue, Green, Red).
- A bounding box is defined by four pixel numbers: (x1, y1, x2, y2), where
  (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner.
- Confidence is a score from 0.0 to 1.0 (0% to 100%) showing how sure the
  model is about a prediction.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import config


# ---------------------------------------------------------------------------
# Data structures for clean, predictable detection results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Detection:
    """Represents one single object detected inside an image."""

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels

    def to_dict(self) -> dict[str, int | float | str]:
        """Convert this detection into a simple dictionary (handy for tables/CSV)."""
        x1, y1, x2, y2 = self.bbox
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
        }


@dataclass
class DetectionResult:
    """Bundles everything returned after running detection on one image."""

    annotated_image: np.ndarray
    detections: list[Detection]
    inference_time_ms: float
    image_width: int
    image_height: int

    @property
    def object_counts(self) -> dict[str, int]:
        """Count how many times each object class was detected."""
        return dict(Counter(det.class_name for det in self.detections))


# ---------------------------------------------------------------------------
# Color palette helper (BGR format for OpenCV)
# ---------------------------------------------------------------------------

_COLOR_PALETTE: list[tuple[int, int, int]] = [
    (56, 56, 255),
    (151, 157, 255),
    (31, 112, 255),
    (29, 178, 255),
    (49, 210, 207),
    (10, 249, 72),
    (23, 204, 146),
    (134, 219, 61),
    (52, 147, 26),
    (187, 212, 0),
    (168, 153, 44),
    (255, 194, 0),
    (147, 69, 52),
    (255, 115, 100),
    (236, 24, 0),
    (255, 56, 132),
    (133, 0, 82),
    (255, 56, 203),
    (200, 149, 255),
    (199, 55, 255),
]


def _get_class_color(class_id: int) -> tuple[int, int, int]:
    """Return a consistent BGR color for a given COCO class ID."""
    return _COLOR_PALETTE[class_id % len(_COLOR_PALETTE)]


# ---------------------------------------------------------------------------
# Main ObjectDetector class
# ---------------------------------------------------------------------------


class ObjectDetector:
    """Loads a pretrained YOLOv8 model and runs object detection on images."""

    def __init__(
        self,
        model_name: str = config.DEFAULT_MODEL_NAME,
        models_dir: Path | str = config.MODELS_DIR,
        device: str | None = None,
    ) -> None:
        """Initialize the detector and load the YOLO model weights.

        Args:
            model_name: Weight filename (for example, 'yolov8n.pt').
            models_dir: Folder where model weights are stored/downloaded.
            device: Compute device ('cpu' or 'cuda'). If None, auto-detects.
        """
        if not model_name or not str(model_name).strip():
            raise ValueError(
                "Model name cannot be empty. Please pass a valid filename such as 'yolov8n.pt'."
            )

        self.model_name = str(model_name).strip()
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.models_dir / self.model_name

        # Automatically pick the fastest compatible compute device:
        # 1) NVIDIA GPU (cuda), 2) Apple Silicon GPU (mps), 3) CPU fallback.
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        # Load the pretrained YOLO model (downloads automatically if missing).
        self.model = self._load_model()

        # Mapping like {0: 'person', 1: 'bicycle', 2: 'car', ...}
        self.class_names: dict[int, str] = {
            int(k): str(v) for k, v in self.model.names.items()
        }

    @property
    def device_label(self) -> str:
        """Human-readable label describing the active compute device."""
        if self.device.startswith("cuda"):
            try:
                gpu_name = torch.cuda.get_device_name(0)
                return f"GPU (CUDA: {gpu_name})"
            except Exception:
                return "GPU (CUDA)"
        if self.device == "mps":
            return "GPU (Apple MPS)"
        return "CPU"

    def _load_model(self) -> YOLO:
        """Load YOLO weights from self.model_path with beginner-friendly errors."""
        try:
            # Passing the full path inside models/ tells Ultralytics to look there
            # and download the official pretrained weights there if not present.
            model = YOLO(str(self.model_path))
            return model
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Could not find or save the model file at '{self.model_path}'. "
                "Check that the folder exists and you have permission to write to it."
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                f"Failed to read or download model '{self.model_name}'. "
                "If downloading for the first time, check your internet connection "
                f"and verify '{self.model_name}' is a valid YOLOv8 model name."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Unexpected error while loading YOLO model '{self.model_path}': {exc}"
            ) from exc

    def get_class_names(self) -> list[str]:
        """Return a sorted list of all object names this model can detect."""
        return sorted(self.class_names.values())

    @staticmethod
    def _validate_image(image: np.ndarray) -> None:
        """Make sure the input image is a valid, non-empty OpenCV/NumPy array."""
        if not isinstance(image, np.ndarray):
            raise ValueError(
                "Invalid image input: expected a NumPy array (OpenCV image), "
                f"but got {type(image).__name__}."
            )
        if image.size == 0:
            raise ValueError("Invalid image input: the image array is empty.")
        if image.ndim not in (2, 3):
            raise ValueError(
                "Invalid image input: expected a 2D grayscale or 3D color image, "
                f"but got an array with {image.ndim} dimensions."
            )

    @staticmethod
    def _validate_thresholds(confidence: float, iou: float) -> None:
        """Check that confidence and IoU thresholds are valid numbers."""
        if not (0.0 <= confidence <= 1.0):
            raise ValueError(
                f"Confidence threshold must be between 0.0 and 1.0, got {confidence}."
            )
        if not (0.0 < iou <= 1.0):
            raise ValueError(
                f"IoU threshold must be greater than 0.0 and at most 1.0, got {iou}."
            )

    def _resolve_class_filter(self, selected_classes: list[str] | None) -> list[int] | None:
        """Convert human-readable class names (like ['person']) to numeric IDs."""
        if selected_classes is None:
            return None
        if len(selected_classes) == 0:
            # Caller explicitly passed an empty list -> detect nothing.
            return []

        name_to_id = {name.lower(): cid for cid, name in self.class_names.items()}
        class_ids: list[int] = []
        unknown_classes: list[str] = []

        for cls_name in selected_classes:
            normalized = cls_name.strip().lower()
            if normalized in name_to_id:
                class_ids.append(name_to_id[normalized])
            else:
                unknown_classes.append(cls_name)

        if unknown_classes:
            raise ValueError(
                f"Unknown class name(s): {', '.join(unknown_classes)}. "
                "Call get_class_names() to see the list of supported objects."
            )

        return class_ids

    @staticmethod
    def draw_detections(
        image: np.ndarray,
        detections: list[Detection],
        copy: bool = True,
    ) -> np.ndarray:
        """Draw bounding boxes, class names, and confidence scores on an image.

        Args:
            image: OpenCV BGR image array.
            detections: List of Detection objects to render.
            copy: If True (default), draws on a copy so the caller's original image
                is never modified. Video loops pass copy=False to avoid copying large
                4K frames (~25 MB each) on every frame.
        """
        annotated = image.copy() if copy else image
        img_h, img_w = annotated.shape[:2]

        # Scale box thickness, text size, and label padding based on resolution
        # so annotations stay readable on everything from 640px up to 4K (3840px).
        scale_base = max(img_h, img_w)
        box_thickness = max(2, int(round(scale_base / 400)))
        font_scale = max(0.5, min(2.5, scale_base / 1200))
        font_thickness = max(1, int(round(font_scale * 2)))
        pad = max(4, int(round(font_scale * 5)))
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Pass 1: Draw all bounding box rectangles first so labels never get hidden by lines
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = _get_class_color(det.class_id)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, box_thickness)

        # Pass 2: Draw labels from lowest to highest confidence so the strongest
        # detections' labels stay cleanly on top when tags sit near each other
        for det in sorted(detections, key=lambda d: d.confidence):
            x1, y1, x2, y2 = det.bbox
            color = _get_class_color(det.class_id)
            label = f"{det.class_name} {det.confidence:.0%}"

            # Measure the label text so we can draw a neat background tag
            (text_w, text_h), baseline = cv2.getTextSize(
                label, font, font_scale, font_thickness
            )
            tag_w = text_w + pad * 2
            tag_h = text_h + baseline + pad * 2

            # Place the label just above the box when there is room;
            # otherwise place it inside the top of the box so it doesn't clip.
            if y1 - tag_h >= 0:
                tag_y1 = y1 - tag_h
                tag_y2 = y1
            else:
                tag_y1 = y1
                tag_y2 = min(img_h - 1, y1 + tag_h)

            # Shift the label left if it would extend past the right edge of the image
            tag_x1 = max(0, min(x1, img_w - tag_w - 1))
            tag_x2 = min(img_w - 1, tag_x1 + tag_w)

            # Draw the filled label background
            cv2.rectangle(annotated, (tag_x1, tag_y1), (tag_x2, tag_y2), color, -1)

            # Pick black or white text automatically for best readability
            bgr_brightness = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
            text_color = (0, 0, 0) if bgr_brightness > 150 else (255, 255, 255)

            text_origin = (tag_x1 + pad, tag_y2 - baseline - pad)
            cv2.putText(
                annotated,
                label,
                text_origin,
                font,
                font_scale,
                text_color,
                font_thickness,
                cv2.LINE_AA,
            )

        return annotated

    def detect_image(
        self,
        image: np.ndarray,
        confidence: float = config.DEFAULT_CONFIDENCE,
        iou: float = config.DEFAULT_IOU,
        selected_classes: list[str] | None = None,
        draw_boxes: bool = True,
        imgsz: int | None = None,
    ) -> DetectionResult:
        """Run real YOLOv8 object detection on an OpenCV image array (BGR).

        Args:
            image: Input image as a NumPy array in BGR color order.
            confidence: Minimum confidence score (0.0 to 1.0) to keep a box.
            iou: Intersection-over-Union threshold used to remove duplicate boxes.
            selected_classes: Optional list of object names to keep (e.g. ['person']).
            draw_boxes: If True, draw bounding boxes and labels on the returned image.
            imgsz: Optional YOLO inference size (e.g. 320, 480, 640). Uses Ultralytics
                default (640) when None.

        Returns:
            DetectionResult containing the annotated image, structured list of
            detections, inference time in milliseconds, and image dimensions.
        """
        self._validate_image(image)
        self._validate_thresholds(confidence, iou)
        if imgsz is not None and imgsz < 32:
            raise ValueError(f"Inference image size must be at least 32, got {imgsz}.")
        class_ids = self._resolve_class_filter(selected_classes)

        img_h, img_w = image.shape[:2]

        # If caller asked to keep zero classes, return early with no boxes.
        if class_ids == []:
            return DetectionResult(
                annotated_image=image.copy(),
                detections=[],
                inference_time_ms=0.0,
                image_width=img_w,
                image_height=img_h,
            )

        try:
            predict_kwargs = {
                "source": image,
                "conf": confidence,
                "iou": iou,
                "classes": class_ids,
                "device": self.device,
                "verbose": False,
            }
            if imgsz is not None:
                predict_kwargs["imgsz"] = int(imgsz)

            start_time = time.perf_counter()
            with torch.inference_mode():
                results = self.model.predict(**predict_kwargs)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        except Exception as exc:
            raise RuntimeError(
                f"Object detection failed during model prediction: {exc}"
            ) from exc

        detections: list[Detection] = []

        # Extract every real bounding box produced by YOLOv8
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy_list = boxes.xyxy.cpu().tolist()
            conf_list = boxes.conf.cpu().tolist()
            cls_list = boxes.cls.cpu().tolist()

            for coords, conf, cls_id_raw in zip(xyxy_list, conf_list, cls_list):
                class_id = int(cls_id_raw)
                class_name = self.class_names.get(class_id, f"class_{class_id}")

                # Clamp pixel coordinates safely within the image boundaries
                x1 = max(0, min(img_w - 1, int(round(coords[0]))))
                y1 = max(0, min(img_h - 1, int(round(coords[1]))))
                x2 = max(0, min(img_w - 1, int(round(coords[2]))))
                y2 = max(0, min(img_h - 1, int(round(coords[3]))))

                detections.append(
                    Detection(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=round(float(conf), 4),
                        bbox=(x1, y1, x2, y2),
                    )
                )

        # Sort highest confidence first so results are easy to inspect
        detections.sort(key=lambda d: d.confidence, reverse=True)

        # Avoid copying the raw frame when the caller only wants structured detections
        annotated_image = (
            self.draw_detections(image, detections, copy=True) if draw_boxes else image
        )

        return DetectionResult(
            annotated_image=annotated_image,
            detections=detections,
            inference_time_ms=round(elapsed_ms, 2),
            image_width=img_w,
            image_height=img_h,
        )

    def detect_image_file(
        self,
        image_path: str | Path,
        confidence: float = config.DEFAULT_CONFIDENCE,
        iou: float = config.DEFAULT_IOU,
        selected_classes: list[str] | None = None,
        draw_boxes: bool = True,
    ) -> DetectionResult:
        """Load an image file from disk and run object detection on it."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Image file not found: '{path}'. "
                "Check the filename and make sure the file is inside the right folder."
            )
        if not path.is_file():
            raise ValueError(f"Expected a file path, but '{path}' is a directory.")

        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(
                f"OpenCV could not read '{path}'. "
                "Make sure it is a valid, uncorrupted image (JPG, PNG, BMP, or WEBP)."
            )

        return self.detect_image(
            image=image,
            confidence=confidence,
            iou=iou,
            selected_classes=selected_classes,
            draw_boxes=draw_boxes,
        )

    @staticmethod
    def save_annotated_image(
        annotated_image: np.ndarray,
        output_path: str | Path,
    ) -> Path:
        """Save an annotated OpenCV image to disk and return the saved path."""
        ObjectDetector._validate_image(annotated_image)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        saved_ok = cv2.imwrite(str(path), annotated_image)
        if not saved_ok:
            raise RuntimeError(
                f"Failed to save the annotated image to '{path}'. "
                "Check that the file extension is valid (like .jpg or .png) "
                "and that the folder is writable."
            )
        return path
