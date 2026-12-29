# Real-Time Object Detection System

A modular, CPU-optimized **Real-Time Object Detection System** built with **Python**, **YOLOv8**, **OpenCV**, and **Streamlit**. Detect objects across images, uploaded videos (including 4K), and live local webcam feeds from a modern dark-themed web dashboard — with zero paid APIs and zero hardcoded/fake results.

---

## Features

- **Three Detection Modes**
  - **Image Detection** — Upload `JPG`, `JPEG`, `PNG`, `BMP`, or `WEBP` (or test instantly with the included `assets/bus.jpg`). Side-by-side original vs. detected view, KPI cards, Plotly bar chart, count summary, detailed detection table with confidence bars, and PNG download.
  - **Video Detection** — Upload `MP4`, `AVI`, or `MOV` for frame-by-frame detection with live progress bar, throttled live preview, playback (WebM), downloadable annotated video (WebM or MP4), and full summary analytics.
  - **Live Webcam Detection** — Local camera capture via OpenCV (`CAP_DSHOW` on Windows with fallback), **Start / Stop** controls, real-time smoothed FPS & object count overlay, friendly camera-permission error handling, and automatic camera release on stop/switch.
- **CPU & 4K Video Optimizations**
  - Lightweight **`yolov8n.pt`** default model, loaded once and reused via `@st.cache_resource` (with automatic cache refresh if `src/detector.py` changes).
  - Auto-detects **NVIDIA GPU (CUDA)**, **Apple Silicon (MPS)**, or **CPU**.
  - Aspect-ratio-preserving pre-inference resizing (`480`, `640` default, or `960 px`) with accurate bounding box rescaling back to output dimensions.
  - Frame skipping (`Every frame`, `Every 3 frames`, `Every 5 frames`): skipped frames retain their real video pixels and carry forward the latest real bounding boxes so output preserves the original FPS and duration. Object counts strictly aggregate YOLO-analyzed frames only.
  - Zero-copy in-place box drawing (`copy=False`) for throwaway video frames, avoiding ~25 MB memory copies per 4K frame (while keeping `copy=True` for Image Detection so originals are never mutated).
  - Export resolution presets: **720p (1280 px max)**, **1080p (1920 px max)**, or **Original resolution**.
  - Export format choices: **WebM VP8** (inline browser preview + download) and **MP4 `mp4v`** (fastest 4K export — download to play in VLC / Windows Media Player).
  - Separate reporting of **Source Video FPS**, **YOLO Inference FPS**, **Processing Speed (FPS)**, and **Total Time (s)**.
- **Shared Controls Across All Modes**
  - Model picker (`YOLOv8n`, `YOLOv8s`, `YOLOv8m`), **Confidence Threshold** slider, **IoU Threshold** slider, and optional **Class Filter** (80 COCO classes).
- **Beginner-Friendly & Reliable**
  - Clear, readable comments across all modules and plain-English error messages for missing/corrupt files, invalid thresholds, unknown classes, offline model downloads, and unavailable webcams.

---

## Project Architecture

```text
REAL-TIME OBJECT DETECTION SYSTEM/
├── app.py                   # Dark-themed Streamlit dashboard (Image, Video, Webcam UI)
├── config.py                # Central paths, model options, defaults & optimization presets
├── requirements.txt         # Pinned dependencies (incl. starlette==1.2.1 for Streamlit 1.58)
├── .gitignore               # Ignores .venv, model weights, temp outputs, secrets
├── .streamlit/
│   └── config.toml          # Native Streamlit dark theme configuration
├── src/
│   ├── __init__.py          # Package marker
│   ├── detector.py          # Core YOLOv8 ObjectDetector (GPU/CPU, imgsz, box drawing)
│   ├── video_processor.py   # Frame-by-frame video pipeline (resize, rescale, skip, encode)
│   └── webcam_processor.py  # Local OpenCV webcam session manager with live FPS tracking
├── test_detector.py         # Standalone verification & error-handling test script
├── models/                  # Pretrained YOLO weights (yolov8n.pt downloaded here)
├── assets/                  # Sample media (bus.jpg, sample_test.mp4)
└── outputs/                 # Saved annotated images and exported videos
```

### Data Flow
```text
Input (Image / Video / Webcam)
        │
        ▼
  config.py settings (model, conf, IoU, classes, frame skip, imgsz, export preset)
        │
        ▼
  src/detector.py  ──  Single cached ObjectDetector (YOLOv8n on CUDA / MPS / CPU)
        │
        ▼
  Annotated output + real structured detections + real timing/FPS metrics
        │
        ▼
  app.py (Streamlit dark UI: previews, KPIs, Plotly chart, tables, downloads)
```

---

## Installation & Setup (Windows PowerShell)

1. **Create and activate a virtual environment** (Python 3.13.3 verified):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies strictly inside `.venv`:**
   ```powershell
   python -m pip install -r requirements.txt
   ```
   > **Note on CPU-only PyTorch:** If you don't have an NVIDIA GPU, install the CPU wheels first:
   > ```powershell
   > pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
   > ```
   > **Note on Starlette:** `starlette==1.2.1` is pinned in `requirements.txt` for compatibility with `streamlit==1.58.0`'s `GZipMiddleware` (newer Starlette `1.11+` causes blank media/image previews with `RuntimeError: Expected ASGI message 'http.response.start'`).
3. **Model weights:** `models/yolov8n.pt` (~6.25 MB) is automatically downloaded from the official Ultralytics release on first run (requires internet).

---

## Running the Application

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Your browser will open automatically (default: `http://localhost:8501`).

### Quick Mode Guide
- **Image Detection:** Upload any photo or switch to **Use Sample Image (`assets/bus.jpg`)**. Try raising **Confidence Threshold** to `0.50` to filter low-confidence guesses.
- **Video Detection:** Upload an `MP4`, `AVI`, or `MOV` file (or try `assets/sample_test.mp4`), choose **Frame Skipping**, **Inference Size**, **Export Resolution**, and **Export Format**, then click **Run Video Detection**.
- **Live Webcam Detection:** Close other camera apps (Zoom/Teams/Camera), ensure **Windows Settings → Privacy & security → Camera** allows desktop apps, keep Camera Index `0`, and click **Start Webcam** / **Stop Webcam**.

---

## Testing & Verification Results

### 1. Core Detector Script (`python test_detector.py`)
- Loaded `models/yolov8n.pt` (`6.25 MB`, `CPU`, `80` COCO classes).
- Real detections on `assets/bus.jpg` (`810×1080`, `conf=0.25`): **`6` objects** (`{'bus': 1, 'person': 4, 'stop sign': 1}`), `197.65 ms` (repeat run; initial run `125.93 ms`).
- Error-handling checks passed: missing image (`FileNotFoundError`), invalid confidence `1.5` (`ValueError`), unknown class `"dragon"` (`ValueError`).

### 2. Dashboard Regression Tests (`streamlit.testing.v1.AppTest`)
- **Image Detection:** Passed — `6` real detection rows, `2` rendered images, original image confirmed unmutated.
- **Video Detection:** Passed — all optimization and export controls loaded cleanly.
- **Live Webcam Detection:** Passed — `Start Webcam` and `Stop Webcam` controls loaded; unavailable camera index handled gracefully with idempotent `release()`.
- **Live server check:** `HEALTH: 200 ok`, `INDEX: 200`, zero ASGI errors.
- **Syntax check (`py_compile`):** Passed across `app.py`, `config.py`, `src/detector.py`, `src/video_processor.py`, `src/webcam_processor.py`, and `test_detector.py`.

### 3. 4K Resize & Bounding Box Accuracy Verification
Tested on a clean `3840×2160` (16:9) frame built from `assets/bus.jpg` (`conf=0.50`, CPU):

| Setting | Resized Shape | Scale Factor | Inference Time | Bus Confidence | IoU vs. Direct Full-4K |
|---|---|---|---|---|---|
| Direct 4K (`imgsz=640`) | `3840×2160` | `1.0×` | `262.4 ms` | `0.8007` | `1.0000` (baseline) |
| `480 px` | `480×270` | `8.0×` | `104.5 ms` | `0.8248` | **`0.9592`** |
| `640 px` (default) | `640×360` | `6.0×` | **`101.3 ms`** | **`0.8852`** | **`0.9462`** |
| `960 px` | `960×540` | `4.0×` | `206.6 ms` | `0.8748` | **`0.9601`** |

---

## Measured Moving 4K Video Performance Benchmark

**Test environment:** CPU-only (`torch 2.9.1+cpu`), `YOLOv8n`, `640 px` inference size, moving **4K `3840×2160`** clip (`15 frames`, `30.0 FPS` source). All values are **actual measured results** (no estimates).

### Per-Stage Bottleneck Profile (Moving 4K, Skip `3`, WebM `VP80`)
- Read 4K frames: `0.51 s` (`4.7%`)
- Resize for YOLO: `0.06 s` (`0.5%`)
- YOLOv8n inference (`5` frames): `0.39 s` (`3.6%`)
- Draw boxes & labels (in-place): `0.09 s` (`0.8%`)
- **WebM `VP80` software video encoding: `9.81 s` (`90.0%`)**
- *(By comparison, `MP4 mp4v` encoding of the same 15 moving 4K frames took only **`0.94 s`** — **90.4% faster**.)*

### End-to-End Export Comparison (WebM vs. MP4)

| Configuration | Resolution | Codec | Output / Analyzed | Total Time | Processing FPS | YOLO Inference FPS | Size | Time Reduction vs. Baseline |
|---|---|---|---|---|---|---|---|---|
| **Original Baseline** (every frame) | `3840×2160` | WebM (`VP80`) | `15 / 15` | `24.39 s` | `0.62 FPS` | `4.06 FPS` | `4.08 MB` | — |
| Full 4K, skip `3` | `3840×2160` | WebM (`VP80`) | `15 / 5` | `18.47 s` | `0.81 FPS` | `3.28 FPS` | `4.29 MB` | `24.3%` faster (`1.3×`) |
| 1080p, skip `3` (browser preview) | `1920×1080` | WebM (`VP80`) | `15 / 5` | `4.45 s` | `3.37 FPS` | `12.23 FPS` | `1.77 MB` | **`81.8%` faster (`5.5×`)** |
| 720p, skip `3` (browser preview) | `1280×720` | WebM (`VP80`) | `15 / 5` | `3.11 s` | `4.82 FPS` | `12.17 FPS` | `1.31 MB` | **`87.2%` faster (`7.8×`)** |
| Full 4K, skip `3` (fast export) | `3840×2160` | MP4 (`mp4v`) | `15 / 5` | `3.06 s` | `4.90 FPS` | `8.39 FPS` | `3.31 MB` | **`87.5%` faster (`8.0×`)** |
| 1080p, skip `3` (fast export) | `1920×1080` | MP4 (`mp4v`) | `15 / 5` | `2.03 s` | `7.40 FPS` | `8.57 FPS` | `1.70 MB` | **`91.7%` faster (`12.0×`)** |
| **720p, skip `3` (fast export)** | `1280×720` | MP4 (`mp4v`) | `15 / 5` | **`1.36 s`** | **`11.01 FPS`** | `11.38 FPS` | **`1.19 MB`** | **`94.4%` faster (`17.9×`)** |
| **720p, skip `5` (fast export)** | `1280×720` | MP4 (`mp4v`) | `15 / 3` | **`1.36 s`** | **`11.03 FPS`** | `8.06 FPS` | **`1.10 MB`** | **`94.4%` faster (`17.9×`)** |

*(All `skip=3` outputs produced identical real detections: **`24`** across `5` analyzed frames — `{'bus': 5, 'person': 19}` — and every output played back cleanly via OpenCV at `15 / 15` frames and `30.0 FPS`. Repeat standalone MP4 playback verification measured `1.41 s`, `10.6 FPS`, valid ISO MP4 header `ftypisom`, FourCC `'FMP4'`, `1.19 MB`.)*

---

## Troubleshooting

- **Blank image previews in Streamlit:** Make sure you installed `starlette==1.2.1` from `requirements.txt` and restarted Streamlit (`Ctrl + C`, then `streamlit run app.py`).
- **Webcam not opening:** Close Zoom/Teams/Camera, check Windows Camera privacy settings, or try Camera Index `1`.
- **MP4 video doesn't preview inside the browser:** Some browsers don't play `mp4v` inline — click **Download** to play in VLC/Windows Media Player, or select **WebM VP8** for inline preview.
# real-time-object-detection
