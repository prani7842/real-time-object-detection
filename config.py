"""Central configuration for the Real-Time Object Detection System.

Keeping paths, model options, and default settings in one place makes the
project easy to read, maintain, and update as it grows.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project Directories (automatically resolved relative to this file)
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
MODELS_DIR: Path = BASE_DIR / "models"
ASSETS_DIR: Path = BASE_DIR / "assets"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"

# Ensure key folders exist whenever the app imports config
for _directory in (MODELS_DIR, ASSETS_DIR, OUTPUTS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Application Metadata
# ---------------------------------------------------------------------------
APP_TITLE: str = "Real-Time Object Detection System"
APP_SUBTITLE: str = "Powered by YOLOv8, OpenCV, and Streamlit"

# ---------------------------------------------------------------------------
# Model Settings
# ---------------------------------------------------------------------------
DEFAULT_MODEL_NAME: str = "yolov8n.pt"
AVAILABLE_MODELS: dict[str, str] = {
    "YOLOv8n (Nano - Fastest, best for CPU)": "yolov8n.pt",
    "YOLOv8s (Small - Balanced speed & accuracy)": "yolov8s.pt",
    "YOLOv8m (Medium - Higher accuracy, slower on CPU)": "yolov8m.pt",
}
DEFAULT_MODEL_PATH: Path = MODELS_DIR / DEFAULT_MODEL_NAME

# ---------------------------------------------------------------------------
# Detection Defaults
# ---------------------------------------------------------------------------
DEFAULT_CONFIDENCE: float = 0.25
MIN_CONFIDENCE: float = 0.05
MAX_CONFIDENCE: float = 0.95
DEFAULT_IOU: float = 0.45

# ---------------------------------------------------------------------------
# Supported Media Formats
# ---------------------------------------------------------------------------
SUPPORTED_IMAGE_TYPES: list[str] = ["jpg", "jpeg", "png", "bmp", "webp"]
SUPPORTED_VIDEO_TYPES: list[str] = ["mp4", "avi", "mov", "mkv"]

# ---------------------------------------------------------------------------
# Video Optimization Defaults (CPU-friendly without sacrificing accuracy)
# ---------------------------------------------------------------------------
DEFAULT_VIDEO_FRAME_STRIDE: int = 3
VIDEO_FRAME_STRIDE_OPTIONS: list[int] = [1, 3, 5]
DEFAULT_INFERENCE_SIZE: int = 640
INFERENCE_SIZE_OPTIONS: list[int] = [480, 640, 960]
# Output resolution cap options: 720p (1280), 1080p (1920), or Original (None)
OUTPUT_MAX_SIDE_OPTIONS: list[int | None] = [1280, 1920, None]
DEFAULT_OUTPUT_MAX_SIDE: int | None = 1280
# Codec modes: "webm" previews inline in browsers; "mp4" encodes ~5-10x faster on 4K
VIDEO_CODEC_MODES: dict[str, str] = {
    "webm": "WebM VP8 (Browser preview + download)",
    "mp4": "MP4 mp4v (Fastest 4K export — download to play)",
}
DEFAULT_VIDEO_CODEC_MODE: str = "webm"
LIVE_PREVIEW_MAX_WIDTH: int = 640
PREVIEW_UPDATE_INTERVAL_S: float = 0.25

# ---------------------------------------------------------------------------
# Webcam Settings (OpenCV local camera capture)
# ---------------------------------------------------------------------------
DEFAULT_CAMERA_INDEX: int = 0
WEBCAM_WIDTH: int = 640
WEBCAM_HEIGHT: int = 480
