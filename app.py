"""Streamlit web dashboard for the Real-Time Object Detection System.

Modes supported:
1. Image Detection       — Upload JPG/JPEG/PNG/BMP/WEBP or test assets/bus.jpg
2. Video Detection       — Upload MP4/AVI/MOV and process frame by frame
3. Live Webcam Detection — Real-time local camera detection via OpenCV

All three modes reuse the single YOLOv8 engine inside src/detector.py.
Zero YOLO detection logic is duplicated here, and every metric reflects
actual measured application data (no fake or hardcoded numbers).

Run locally from the project root (with .venv activated):
    streamlit run app.py
"""

from __future__ import annotations

import html
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from src.detector import DetectionResult, ObjectDetector
from src.video_processor import (
    VideoProcessingResult,
    inspect_video,
    process_video_file,
)
from src.webcam_processor import WebcamSession


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODE_IMAGE = "Image Detection"
MODE_VIDEO = "Video Detection"
MODE_WEBCAM = "Live Webcam Detection"
VIDEO_UPLOAD_TYPES = ["mp4", "avi", "mov"]


# ---------------------------------------------------------------------------
# Page setup (must be the first Streamlit command in the script)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Custom CSS — cohesive dark UI, crisp typography, responsive layout
# ---------------------------------------------------------------------------
def inject_custom_styles() -> None:
    """Apply polished dark-mode styling on top of .streamlit/config.toml."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2.75rem;
                max-width: 1360px;
            }
            /* Sidebar refinement */
            section[data-testid="stSidebar"] {
                border-right: 1px solid #1E293B;
            }
            section[data-testid="stSidebar"] .block-container {
                padding-top: 1.4rem;
            }
            /* Hero banner */
            .hero-header {
                display: flex;
                align-items: center;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 0.9rem;
                background: linear-gradient(135deg, #0F172A 0%, #172554 55%, #0F172A 100%);
                border: 1px solid #26354D;
                border-radius: 16px;
                padding: 1.35rem 1.75rem;
                margin-bottom: 1.15rem;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.28);
            }
            .hero-title {
                font-size: 1.9rem;
                font-weight: 700;
                color: #F8FAFC;
                margin: 0 0 0.22rem 0;
                letter-spacing: -0.025em;
                line-height: 1.2;
            }
            .hero-subtitle {
                font-size: 0.95rem;
                color: #94A3B8;
                margin: 0;
            }
            .hero-badges {
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem;
                align-items: center;
            }
            .status-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.42rem;
                font-size: 0.8rem;
                font-weight: 600;
                color: #E2E8F0;
                background: rgba(15, 23, 42, 0.78);
                border: 1px solid #334155;
                border-radius: 999px;
                padding: 0.34rem 0.78rem;
                white-space: nowrap;
            }
            .dot-live {
                width: 8px;
                height: 8px;
                border-radius: 50%;
                background: #10B981;
                box-shadow: 0 0 8px rgba(16, 185, 129, 0.85);
            }
            .dot-idle {
                width: 8px;
                height: 8px;
                border-radius: 50%;
                background: #64748B;
            }
            .dot-accent {
                width: 8px;
                height: 8px;
                border-radius: 50%;
                background: #38BDF8;
            }
            /* KPI cards */
            .metric-card {
                background: linear-gradient(180deg, #131C2E 0%, #0F172A 100%);
                border: 1px solid #1E293B;
                border-top: 3px solid var(--card-accent, #38BDF8);
                border-radius: 13px;
                padding: 1.05rem 1.2rem;
                transition: border-color 0.18s ease, transform 0.18s ease;
                height: 100%;
            }
            .metric-card:hover {
                border-color: #334155;
                transform: translateY(-1px);
            }
            .metric-label {
                font-size: 0.76rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: #94A3B8;
                margin-bottom: 0.3rem;
            }
            .metric-value {
                font-size: 1.65rem;
                font-weight: 700;
                color: #F8FAFC;
                font-variant-numeric: tabular-nums;
                line-height: 1.18;
            }
            .metric-sub {
                font-size: 0.78rem;
                color: #64748B;
                margin-top: 0.3rem;
                min-height: 1rem;
            }
            /* Panel headers for side-by-side images & videos */
            .panel-header {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 0.5rem;
                background: #111827;
                border: 1px solid #1E293B;
                border-bottom: none;
                border-radius: 12px 12px 0 0;
                padding: 0.62rem 0.95rem;
                margin-bottom: 0;
            }
            .panel-title {
                font-size: 0.9rem;
                font-weight: 600;
                color: #E2E8F0;
                overflow: hidden;
                text-overflow: ellipsis;
                white-space: nowrap;
            }
            .panel-meta {
                font-size: 0.76rem;
                color: #94A3B8;
                font-variant-numeric: tabular-nums;
                white-space: nowrap;
            }
            /* Secondary metadata strip */
            .info-strip {
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem 1.25rem;
                background: #0F172A;
                border: 1px solid #1E293B;
                border-radius: 10px;
                padding: 0.65rem 1rem;
                margin: 0.65rem 0 1rem 0;
                font-size: 0.84rem;
                color: #CBD5E1;
            }
            .info-strip b {
                color: #F8FAFC;
                font-weight: 600;
            }
            /* Mode bar */
            div[role="radiogroup"][aria-orientation="horizontal"] {
                gap: 0.55rem;
                background: #111827;
                border: 1px solid #1E293B;
                border-radius: 12px;
                padding: 0.45rem 0.8rem;
                margin-bottom: 1.05rem;
            }
            /* Subtle buttons polish */
            .stButton > button, .stDownloadButton > button {
                border-radius: 9px;
                font-weight: 600;
                padding: 0.5rem 1.05rem;
                transition: transform 0.12s ease, box-shadow 0.15s ease;
            }
            .stButton > button:hover, .stDownloadButton > button:hover {
                transform: translateY(-1px);
            }
            /* Live object chips */
            .chip-row {
                display: flex;
                flex-wrap: wrap;
                gap: 0.45rem;
                margin-top: 0.55rem;
            }
            .count-chip {
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                background: #111827;
                border: 1px solid #26354D;
                border-radius: 999px;
                padding: 0.28rem 0.72rem;
                font-size: 0.82rem;
                color: #E2E8F0;
            }
            .count-chip span {
                color: #38BDF8;
                font-weight: 700;
                font-variant-numeric: tabular-nums;
            }
            /* Responsive tightening on smaller viewports */
            @media (max-width: 768px) {
                .hero-title { font-size: 1.45rem; }
                .hero-header { padding: 1rem 1.15rem; }
                .metric-value { font-size: 1.35rem; }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Shared helpers (caching, state reset, image conversions, KPI cards, charts)
# ---------------------------------------------------------------------------
def _detector_code_mtime() -> float:
    """Return src/detector.py modification time so Streamlit refreshes cache after edits."""
    detector_file = Path(__file__).resolve().parent / "src" / "detector.py"
    return detector_file.stat().st_mtime if detector_file.exists() else 0.0


@st.cache_resource(show_spinner=False)
def load_detector(model_name: str, code_mtime: float) -> ObjectDetector:
    """Load and cache the YOLOv8 ObjectDetector (reloads if detector.py is updated)."""
    return ObjectDetector(model_name=model_name, models_dir=config.MODELS_DIR)


def format_model_short_name(model_filename: str) -> str:
    """Format 'yolov8n.pt' cleanly as 'YOLOv8n' for KPI cards."""
    stem = Path(model_filename).stem
    if stem.lower().startswith("yolov"):
        return "YOLO" + stem[4:]
    return stem.upper()


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys once."""
    defaults = {
        "webcam_running": False,
        "uploader_nonce": 0,
        "reset_notice": False,
        "last_video_key": None,
        "last_video_result": None,
        "last_video_name": None,
        "last_overview": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_dashboard_results() -> None:
    """Clear uploaded files, cached video results, and stop any active webcam."""
    st.session_state["webcam_running"] = False
    st.session_state["last_video_key"] = None
    st.session_state["last_video_result"] = None
    st.session_state["last_video_name"] = None
    st.session_state["last_overview"] = None
    st.session_state["uploader_nonce"] += 1
    st.session_state["reset_notice"] = True


def decode_uploaded_image(file_bytes: bytes) -> np.ndarray:
    """Decode raw uploaded file bytes into an OpenCV BGR image array."""
    if not file_bytes:
        raise ValueError("The uploaded file appears to be empty.")

    np_buffer = np.frombuffer(file_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)

    if image_bgr is None:
        raise ValueError(
            "Could not decode this file as a valid image. "
            "Please upload an uncorrupted JPG, JPEG, PNG, BMP, or WEBP file."
        )
    return image_bgr


def load_sample_image(sample_path: Path) -> np.ndarray:
    """Load the included sample image from disk as an OpenCV BGR array."""
    if not sample_path.exists():
        raise FileNotFoundError(
            f"Sample image not found at '{sample_path}'. "
            "Please upload your own image or restore assets/bus.jpg."
        )

    image_bgr = cv2.imread(str(sample_path))
    if image_bgr is None:
        raise ValueError(
            f"OpenCV could not read the sample image '{sample_path}'. "
            "The file may be corrupted or unsupported."
        )
    return image_bgr


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert an OpenCV image (BGR, BGRA, or grayscale) to contiguous uint8 RGB."""
    if image_bgr.ndim == 2:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
    elif image_bgr.shape[2] == 4:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if rgb.dtype == np.uint8 and rgb.flags["C_CONTIGUOUS"]:
        return rgb
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def encode_image_to_png_bytes(image_bgr: np.ndarray) -> bytes:
    """Encode an OpenCV BGR image into PNG bytes for the download button."""
    ok, buffer = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Failed to encode the annotated image for download.")
    return buffer.tobytes()


def build_detections_dataframe(result: DetectionResult) -> pd.DataFrame:
    """Convert DetectionResult objects into a clean, readable Pandas DataFrame."""
    counts = result.object_counts
    rows = []
    for index, det in enumerate(result.detections, start=1):
        row = det.to_dict()
        box_w = max(0, int(row["x2"]) - int(row["x1"]))
        box_h = max(0, int(row["y2"]) - int(row["y1"]))
        rows.append(
            {
                "#": index,
                "Class Name": row["class_name"],
                "Class Count": counts.get(row["class_name"], 1),
                "Confidence (%)": round(float(row["confidence"]) * 100, 1),
                "Class ID": row["class_id"],
                "X1": row["x1"],
                "Y1": row["y1"],
                "X2": row["x2"],
                "Y2": row["y2"],
                "Box Size (px)": f"{box_w} × {box_h}",
            }
        )
    return pd.DataFrame(rows)


def _record_overview_metrics(
    mode_label: str,
    total_objects: int,
    processing_time: str,
    fps_value: str,
) -> None:
    """Store actual latest run metrics so the top Dashboard Overview stays live."""
    st.session_state["last_overview"] = {
        "mode": mode_label,
        "total_objects": str(total_objects),
        "processing_time": processing_time,
        "fps": fps_value,
    }


def render_dashboard_overview(
    overview_slot: object,
    model_short: str,
    device_label: str,
) -> None:
    """Render the top 4-card Dashboard Overview using real latest run data."""
    latest = st.session_state.get("last_overview")
    if isinstance(latest, dict):
        total_val = latest["total_objects"]
        total_sub = f"Last run: {latest['mode']}"
        time_val = latest["processing_time"]
        time_sub = f"Device: {device_label}"
        fps_val = latest["fps"]
        fps_sub = "Measured speed"
    else:
        total_val = "—"
        total_sub = "Run any mode to populate"
        time_val = "—"
        time_sub = f"Device: {device_label}"
        fps_val = "—"
        fps_sub = "Awaiting real run"

    with overview_slot.container():
        c1, c2, c3, c4 = st.columns(4, gap="medium")
        with c1:
            render_metric_card("Total Detected Objects", total_val, total_sub, accent="#38BDF8")
        with c2:
            render_metric_card("Processing Time", time_val, time_sub, accent="#A78BFA")
        with c3:
            render_metric_card("FPS", fps_val, fps_sub, accent="#10B981")
        with c4:
            render_metric_card("Selected YOLO Model", model_short, "Pretrained COCO weights", accent="#F59E0B")


def render_about_section(model_short: str, device_label: str, num_classes: int) -> None:
    """Render a concise, beginner-friendly About Project section."""
    with st.expander("ℹ️ About This Project", expanded=False):
        a1, a2 = st.columns(2, gap="large")
        with a1:
            st.markdown(
                """
                **Objective**  
                Provide a fast, accurate, and beginner-friendly computer vision workspace for
                real-time object detection across **images**, **uploaded videos (up to 4K)**,
                and **live local webcams** — with zero paid APIs and real measured metrics.

                **Core Technologies**
                - **Python** — Modular backend & configuration
                - **YOLOv8 (Ultralytics)** — Single-stage real-time object detector
                - **OpenCV** — Image/video I/O, resizing, box rendering & webcam capture
                - **Streamlit** — Interactive dark-themed web dashboard
                - **PyTorch, Pandas & Plotly** — Inference backend, tables & visual analytics
                """
            )
        with a2:
            st.markdown(
                f"""
                **Active Model Details**
                - **Model:** `{model_short}` (trained on the COCO dataset)
                - **Detectable Classes:** `{num_classes}` everyday object categories
                - **Compute Device:** `{device_label}` (auto-detects CUDA GPU / MPS / CPU)

                **Real-World Applications**
                - Traffic & pedestrian counting on street footage
                - Retail foot-traffic and shelf monitoring
                - Workplace safety & PPE/zone awareness
                - Smart surveillance and parking-lot occupancy
                - Assistive vision & educational computer vision demos
                """
            )


def render_metric_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent: str = "#38BDF8",
) -> None:
    """Render one styled dark KPI card with tabular numerals."""
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_sub = html.escape(subtitle)
    safe_accent = html.escape(accent)
    sub_html = f'<div class="metric-sub">{safe_sub}</div>' if safe_sub else '<div class="metric-sub">&nbsp;</div>'
    st.markdown(
        f"""
        <div class="metric-card" style="--card-accent: {safe_accent};">
            <div class="metric-label">{safe_label}</div>
            <div class="metric-value">{safe_value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_panel_header(title: str, meta: str = "") -> None:
    """Render a sleek card header directly above an image or video preview."""
    safe_title = html.escape(title)
    safe_meta = html.escape(meta)
    meta_html = f'<span class="panel-meta">{safe_meta}</span>' if safe_meta else ""
    st.markdown(
        f'<div class="panel-header"><span class="panel-title">{safe_title}</span>{meta_html}</div>',
        unsafe_allow_html=True,
    )


def render_info_strip(items: list[tuple[str, str]]) -> None:
    """Render a compact horizontal metadata strip of real key-value pairs."""
    parts = [
        f"<span>{html.escape(k)}: <b>{html.escape(v)}</b></span>"
        for k, v in items
    ]
    st.markdown(f'<div class="info-strip">{"".join(parts)}</div>', unsafe_allow_html=True)


def render_class_counts_section(
    class_counts: dict[str, int],
    chart_title: str = "Object Counts by Class",
    count_col_label: str = "Count",
) -> None:
    """Render the dark Plotly bar chart and summary count table side by side."""
    counts_df = (
        pd.DataFrame(
            [
                {"Class Name": cls_name, count_col_label: count}
                for cls_name, count in class_counts.items()
            ]
        )
        .sort_values(by=[count_col_label, "Class Name"], ascending=[False, True])
        .reset_index(drop=True)
    )

    left_col, right_col = st.columns([1.25, 1.0], gap="medium")
    with left_col:
        st.subheader(chart_title)
        fig = px.bar(
            counts_df,
            x="Class Name",
            y=count_col_label,
            text=count_col_label,
            color="Class Name",
            template="plotly_dark",
            color_discrete_sequence=[
                "#38BDF8",
                "#10B981",
                "#A78BFA",
                "#F59E0B",
                "#F43F5E",
                "#2DD4BF",
            ],
        )
        fig.update_layout(
            showlegend=False,
            paper_bgcolor="#0F172A",
            plot_bgcolor="#0F172A",
            margin=dict(l=16, r=16, t=24, b=16),
            height=305,
            yaxis=dict(dtick=1, title=count_col_label, gridcolor="#1E293B"),
            xaxis=dict(title="Object Class"),
            font=dict(color="#E2E8F0"),
        )
        fig.update_traces(textposition="outside", marker_line_width=0)
        st.plotly_chart(fig, width="stretch")

    with right_col:
        st.subheader("Count Summary")
        st.dataframe(counts_df, width="stretch", hide_index=True)


def render_live_count_chips(object_counts: dict[str, int]) -> str:
    """Build clean HTML pill chips for live webcam object counts."""
    chips = [
        f'<span class="count-chip">{html.escape(name)} <span>{count}</span></span>'
        for name, count in sorted(
            object_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]
    return f'<div class="chip-row">{"".join(chips)}</div>'


# ---------------------------------------------------------------------------
# Mode 1: Image Detection
# ---------------------------------------------------------------------------
def render_results_section(
    original_bgr: np.ndarray,
    result: DetectionResult,
    source_name: str,
    model_short: str,
    device_label: str,
) -> None:
    """Show KPI cards, side-by-side images, downloads, chart, and full detection table."""
    total_objects = len(result.detections)
    unique_classes = len(result.object_counts)
    avg_confidence = (
        sum(det.confidence for det in result.detections) / total_objects * 100
        if total_objects > 0
        else 0.0
    )
    equiv_fps = (
        1000.0 / result.inference_time_ms if result.inference_time_ms > 0 else 0.0
    )

    # --- Top KPI cards (real data only) ---
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        render_metric_card(
            "Objects Detected",
            str(total_objects),
            f"{unique_classes} unique class(es)",
            accent="#38BDF8",
        )
    with m2:
        render_metric_card(
            "Inference Time",
            f"{result.inference_time_ms:.1f} ms",
            f"Device: {device_label}",
            accent="#A78BFA",
        )
    with m3:
        render_metric_card(
            "Equivalent FPS",
            f"{equiv_fps:.1f}",
            "1000 / inference ms",
            accent="#10B981",
        )
    with m4:
        render_metric_card(
            "Selected Model",
            model_short,
            f"Avg conf: {avg_confidence:.1f}%" if total_objects > 0 else "No detections",
            accent="#F59E0B",
        )

    st.write("")

    # --- Side-by-side image comparison ---
    res_label = f"{result.image_width} × {result.image_height} px"
    col_orig, col_det = st.columns(2, gap="medium")
    with col_orig:
        render_panel_header(f"Original Image — {source_name}", res_label)
        st.image(
            bgr_to_rgb(original_bgr),
            channels="RGB",
            output_format="PNG",
            width="stretch",
        )
    with col_det:
        render_panel_header("YOLOv8 Detected Output", f"{total_objects} object(s)")
        st.image(
            bgr_to_rgb(result.annotated_image),
            channels="RGB",
            output_format="PNG",
            width="stretch",
        )

    # --- Download buttons (annotated PNG + structured CSV) ---
    details_df = build_detections_dataframe(result)
    stem = Path(source_name).stem or "image"
    dl1, dl2, _spacer = st.columns([1.2, 1.1, 2.0], gap="small")
    with dl1:
        try:
            png_bytes = encode_image_to_png_bytes(result.annotated_image)
            st.download_button(
                label="⬇️ Download Annotated Image (PNG)",
                data=png_bytes,
                file_name=f"{stem}_detected.png",
                mime="image/png",
                width="stretch",
            )
        except RuntimeError as exc:
            st.error(str(exc))
    with dl2:
        if total_objects > 0:
            csv_bytes = details_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📄 Download Results (CSV)",
                data=csv_bytes,
                file_name=f"{stem}_detections.csv",
                mime="text/csv",
                width="stretch",
            )

    if total_objects == 0:
        st.info(
            "No objects were detected at the current settings. "
            "Try lowering the **Confidence Threshold** slider or clearing the **Class Filter**."
        )
        return

    st.success(
        f"Detection complete — found **{total_objects}** object(s) across "
        f"**{unique_classes}** class(es) in **{result.inference_time_ms:.1f} ms**."
    )

    render_class_counts_section(result.object_counts)

    # --- Detailed detection table ---
    st.subheader("Detailed Detection Results")
    st.dataframe(
        details_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Confidence (%)": st.column_config.ProgressColumn(
                "Confidence (%)",
                min_value=0.0,
                max_value=100.0,
                format="%.1f%%",
            )
        },
    )


def render_image_mode(
    detector: ObjectDetector,
    confidence: float,
    iou: float,
    class_filter: list[str] | None,
) -> None:
    """Render the Image Detection mode."""
    uploader_key = f"image_uploader_{st.session_state['uploader_nonce']}"
    source_key = f"image_source_{st.session_state['uploader_nonce']}"

    source_mode = st.radio(
        "Image Source",
        options=["Upload an Image", "Use Sample Image (assets/bus.jpg)"],
        index=0,
        horizontal=True,
        key=source_key,
    )

    original_bgr: np.ndarray | None = None
    source_name: str = ""

    if source_mode == "Upload an Image":
        uploaded_file = st.file_uploader(
            "Upload an image for real YOLOv8 object detection",
            type=config.SUPPORTED_IMAGE_TYPES,
            help="Supported formats: JPG, JPEG, PNG, BMP, and WEBP.",
            key=uploader_key,
        )
        if uploaded_file is not None:
            source_name = uploaded_file.name
            try:
                original_bgr = decode_uploaded_image(uploaded_file.getvalue())
            except ValueError as exc:
                st.error(f"Invalid image file: {exc}")
                return
        else:
            st.info(
                "Upload an image above (**JPG, JPEG, PNG, BMP, or WEBP**), or switch to "
                "**Use Sample Image (assets/bus.jpg)** to run a live test immediately."
            )
            return
    else:
        sample_path = config.ASSETS_DIR / "bus.jpg"
        source_name = sample_path.name
        try:
            original_bgr = load_sample_image(sample_path)
        except (FileNotFoundError, ValueError) as exc:
            st.error(str(exc))
            return

    try:
        with st.spinner("Running real YOLOv8 object detection..."):
            result = detector.detect_image(
                image=original_bgr,
                confidence=confidence,
                iou=iou,
                selected_classes=class_filter,
                draw_boxes=True,
            )
    except (ValueError, RuntimeError) as exc:
        st.error(f"Detection error: {exc}")
        return
    except Exception as exc:
        st.error(f"An unexpected error occurred during detection: {exc}")
        return

    equiv_fps = (
        1000.0 / result.inference_time_ms if result.inference_time_ms > 0 else 0.0
    )
    _record_overview_metrics(
        mode_label="Image Detection",
        total_objects=len(result.detections),
        processing_time=f"{result.inference_time_ms:.1f} ms",
        fps_value=f"{equiv_fps:.1f}",
    )

    render_info_strip(
        [
            ("Source", source_name),
            ("Resolution", f"{result.image_width} × {result.image_height} px"),
            ("Confidence", f"{confidence:.2f}"),
            ("IoU", f"{iou:.2f}"),
            ("Class Filter", ", ".join(class_filter) if class_filter else "All 80 classes"),
        ]
    )
    render_results_section(
        original_bgr=original_bgr,
        result=result,
        source_name=source_name,
        model_short=format_model_short_name(detector.model_name),
        device_label=detector.device_label,
    )


# ---------------------------------------------------------------------------
# Mode 2: Video File Detection
# ---------------------------------------------------------------------------
def _render_video_summary(
    video_result: VideoProcessingResult,
    source_name: str,
    model_short: str,
) -> None:
    """Display KPI cards, playable processed video, download button, and analytics."""
    if not video_result.output_path.exists():
        st.warning("Processed video file is no longer available. Please run detection again.")
        return

    video_bytes = video_result.output_path.read_bytes()
    out_ext = video_result.output_path.suffix or ".webm"
    stem = Path(source_name).stem or "video"

    # --- Update top Overview & render detailed video analytics ---
    _record_overview_metrics(
        mode_label="Video Detection",
        total_objects=video_result.total_detections,
        processing_time=f"{video_result.processing_time_s:.2f} s",
        fps_value=f"{video_result.avg_processing_fps:.2f}",
    )

    # --- Top KPI cards (real data only) ---
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        render_metric_card(
            "Objects Detected",
            str(video_result.total_detections),
            f"{video_result.unique_classes} unique class(es) analyzed",
            accent="#38BDF8",
        )
    with m2:
        render_metric_card(
            "Processing Speed",
            f"{video_result.avg_processing_fps:.2f} FPS",
            f"YOLO: {video_result.avg_inference_fps:.1f} FPS | Src: {video_result.input_fps:.1f} FPS",
            accent="#10B981",
        )
    with m3:
        render_metric_card(
            "Total Time",
            f"{video_result.processing_time_s:.2f} s",
            f"{video_result.frames_processed} out / {video_result.frames_analyzed} analyzed",
            accent="#A78BFA",
        )
    with m4:
        render_metric_card(
            "Export Status",
            "Ready",
            f"{video_result.codec_used} • {len(video_bytes) / (1024 * 1024):.2f} MB",
            accent="#F59E0B",
        )

    res_note = (
        f"{video_result.width} × {video_result.height} px (original)"
        if (
            video_result.width == video_result.source_width
            and video_result.height == video_result.source_height
        )
        else f"{video_result.width} × {video_result.height} px (from {video_result.source_width} × {video_result.source_height})"
    )

    render_info_strip(
        [
            ("Output Resolution", res_note),
            ("Frame Skip", f"Every {video_result.frame_stride} frame(s)"),
            ("Reused Frames", str(video_result.frames_skipped)),
            ("Peak Objects/Frame", str(video_result.max_objects_in_frame)),
            ("Avg. Confidence", f"{video_result.avg_confidence:.1f}%"),
            ("Codec", video_result.codec_used),
            ("File Size", f"{len(video_bytes) / (1024 * 1024):.2f} MB"),
        ]
    )

    st.success(
        f"Video processing complete — **{video_result.frames_processed}** frames exported "
        f"in **{video_result.processing_time_s:.2f} s** (**{video_result.avg_processing_fps:.2f} FPS**)."
    )

    render_panel_header(f"Processed Video Output — {source_name}", f"{res_note} • {video_result.codec_used}")
    if video_result.codec_used == "VP80":
        st.video(video_bytes, format=video_result.mime_type)
    else:
        st.info(
            "Fast **MP4 (`mp4v`)** export complete! Some browsers cannot preview `mp4v` "
            "inline — click **Download Processed Video** below to play it in VLC or Windows Media Player. "
            "Choose **WebM VP8** if you want inline browser preview."
        )

    st.download_button(
        label=f"⬇️ Download Processed Video ({out_ext.lstrip('.').upper()})",
        data=video_bytes,
        file_name=f"{stem}_detected{out_ext}",
        mime=video_result.mime_type,
        width="content",
    )

    if video_result.total_detections == 0:
        st.info(
            "No objects were detected across the analyzed frames. "
            "Try lowering the **Confidence Threshold** slider or clearing the **Class Filter**."
        )
        return

    st.divider()
    render_class_counts_section(
        video_result.class_counts,
        chart_title="Detected Objects Across Analyzed Frames",
        count_col_label="Detections",
    )


def render_video_mode(
    detector: ObjectDetector,
    confidence: float,
    iou: float,
    class_filter: list[str] | None,
) -> None:
    """Render the Video File Detection mode."""
    uploader_key = f"video_uploader_{st.session_state['uploader_nonce']}"
    uploaded_video = st.file_uploader(
        "Upload a video for frame-by-frame YOLOv8 object detection",
        type=VIDEO_UPLOAD_TYPES,
        help="Supported formats: MP4, AVI, and MOV.",
        key=uploader_key,
    )

    if uploaded_video is None:
        st.info(
            "Upload an **MP4**, **AVI**, or **MOV** video above to run optimized "
            "frame-by-frame detection using your selected YOLOv8 model."
        )
        return

    file_bytes = uploaded_video.getvalue()
    if not file_bytes:
        st.error("The uploaded video file is empty. Please choose a valid video.")
        return

    suffix = Path(uploaded_video.name).suffix.lower() or ".mp4"
    file_signature = (
        uploaded_video.name,
        len(file_bytes),
        detector.model_name,
        round(confidence, 2),
        round(iou, 2),
        tuple(class_filter) if class_filter else None,
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_video_path = Path(tmp_dir) / f"input_upload{suffix}"
        temp_video_path.write_bytes(file_bytes)

        try:
            meta = inspect_video(temp_video_path)
        except (FileNotFoundError, ValueError) as exc:
            st.error(f"Invalid video file: {exc}")
            return

        frames_label = str(meta.total_frames) if meta.total_frames > 0 else "Unknown"
        render_info_strip(
            [
                ("File", uploaded_video.name),
                ("Source Resolution", f"{meta.width} × {meta.height} px"),
                ("Source FPS", f"{meta.fps:.1f}"),
                ("Frames", frames_label),
                ("Duration", f"{meta.duration_seconds:.1f} s"),
                ("Device", detector.device_label),
            ]
        )

        col_stride, col_imgsz, col_out, col_fmt = st.columns(4, gap="medium")
        with col_stride:
            frame_stride = st.selectbox(
                "Frame Skipping",
                options=config.VIDEO_FRAME_STRIDE_OPTIONS,
                index=config.VIDEO_FRAME_STRIDE_OPTIONS.index(
                    config.DEFAULT_VIDEO_FRAME_STRIDE
                ),
                format_func=lambda n: (
                    "Every frame"
                    if n == 1
                    else f"Every {n} frames" + (" (recommended)" if n == 3 else " (fastest)")
                ),
                help=(
                    "YOLO runs on every Nth frame while skipped frames keep their "
                    "real video pixels and latest boxes for smooth playback."
                ),
            )
        with col_imgsz:
            inference_size = st.selectbox(
                "Inference Size (px)",
                options=config.INFERENCE_SIZE_OPTIONS,
                index=config.INFERENCE_SIZE_OPTIONS.index(
                    config.DEFAULT_INFERENCE_SIZE
                ),
                format_func=lambda s: f"{s} px" + (" (default)" if s == 640 else ""),
                help=(
                    "Frames larger than this are resized before YOLO runs "
                    "(preserving aspect ratio). Boxes are scaled back accurately."
                ),
            )
        with col_out:
            default_out = (
                config.DEFAULT_OUTPUT_MAX_SIDE
                if max(meta.width, meta.height) > 1920
                else None
            )
            default_out_idx = config.OUTPUT_MAX_SIDE_OPTIONS.index(default_out)
            output_choice = st.selectbox(
                "Export Resolution",
                options=config.OUTPUT_MAX_SIDE_OPTIONS,
                index=default_out_idx,
                format_func=lambda v: (
                    "720p (1280 px max — fastest)"
                    if v == 1280
                    else "1080p (1920 px max — balanced)"
                    if v == 1920
                    else "Original resolution"
                ),
                help=(
                    "720p and 1080p drastically speed up CPU video encoding on 4K files "
                    "while keeping the original aspect ratio."
                ),
            )
        with col_fmt:
            output_format = st.selectbox(
                "Export Format",
                options=list(config.VIDEO_CODEC_MODES.keys()),
                index=list(config.VIDEO_CODEC_MODES.keys()).index(
                    config.DEFAULT_VIDEO_CODEC_MODE
                ),
                format_func=lambda k: "WebM VP8 (Preview)" if k == "webm" else "MP4 mp4v (Fastest 4K)",
                help=(
                    "WebM VP8 previews directly inside Streamlit. MP4 (mp4v) encodes "
                    "~5–10× faster on 4K CPU videos — download to play in VLC / Windows Media Player."
                ),
            )

        if max(meta.width, meta.height) >= 3840 and output_format == "webm" and output_choice is None:
            st.warning(
                "Encoding full **3840×2160** in **WebM VP8** on CPU is very slow. "
                "Try **720p / 1080p** or **MP4 mp4v** for much faster processing."
            )

        run_key = (*file_signature, frame_stride, inference_size, output_choice, output_format)
        run_clicked = st.button("▶️ Run Video Detection", type="primary")

        if run_clicked:
            p1, p2, p3, p4 = st.columns(4, gap="medium")
            prog_frames_slot = p1.empty()
            prog_pct_slot = p2.empty()
            prog_fps_slot = p3.empty()
            prog_status_slot = p4.empty()
            progress_bar = st.progress(0.0, text="Starting optimized video processing...")
            live_status = st.empty()
            live_preview = st.empty()
            ui_state = {"last_preview_time": 0.0, "last_status_time": 0.0}

            with prog_status_slot.container():
                render_metric_card("Export Status", "Starting...", f"Target: {output_format.upper()}", accent="#F59E0B")

            def on_progress(
                frames_done: int,
                est_total: int,
                annotated_bgr: np.ndarray,
                frame_det_count: int,
                current_fps: float,
                frames_analyzed: int,
            ) -> None:
                now = time.perf_counter()
                is_first_or_last = frames_done == 1 or frames_done >= est_total

                if is_first_or_last or (now - ui_state["last_status_time"]) >= 0.10:
                    ui_state["last_status_time"] = now
                    ratio = min(1.0, frames_done / max(1, est_total))
                    pct = ratio * 100.0
                    with prog_frames_slot.container():
                        render_metric_card("Frames Processed", f"{frames_done} / {est_total}", f"Analyzed: {frames_analyzed}", accent="#38BDF8")
                    with prog_pct_slot.container():
                        render_metric_card("Progress", f"{pct:.0f}%", "Real-time completion", accent="#A78BFA")
                    with prog_fps_slot.container():
                        render_metric_card("Processing FPS", f"{current_fps:.1f}", "Live throughput", accent="#10B981")
                    with prog_status_slot.container():
                        render_metric_card("Export Status", "Encoding...", f"Format: {output_format.upper()}", accent="#F59E0B")
                    progress_bar.progress(
                        ratio,
                        text=(
                            f"Frame {frames_done} / {est_total} ({pct:.0f}%) "
                            f"— {current_fps:.1f} FPS"
                        ),
                    )
                    live_status.caption(
                        f"Analyzed by YOLO: **{frames_analyzed}** &nbsp;|&nbsp; "
                        f"Objects in current frame: **{frame_det_count}** &nbsp;|&nbsp; "
                        f"Live speed: **{current_fps:.1f} FPS**"
                    )

                if (
                    is_first_or_last
                    or (now - ui_state["last_preview_time"]) >= config.PREVIEW_UPDATE_INTERVAL_S
                ):
                    ui_state["last_preview_time"] = now
                    ph, pw = annotated_bgr.shape[:2]
                    if pw > config.LIVE_PREVIEW_MAX_WIDTH:
                        pscale = config.LIVE_PREVIEW_MAX_WIDTH / float(pw)
                        preview_bgr = cv2.resize(
                            annotated_bgr,
                            (config.LIVE_PREVIEW_MAX_WIDTH, max(1, int(round(ph * pscale)))),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    else:
                        preview_bgr = annotated_bgr
                    live_preview.image(
                        bgr_to_rgb(preview_bgr),
                        channels="RGB",
                        output_format="JPEG",
                        width="stretch",
                    )

            try:
                with st.spinner("Processing video frames..."):
                    video_result = process_video_file(
                        video_path=temp_video_path,
                        detector=detector,
                        output_dir=config.OUTPUTS_DIR,
                        confidence=confidence,
                        iou=iou,
                        selected_classes=class_filter,
                        frame_stride=frame_stride,
                        inference_size=inference_size,
                        output_max_side=output_choice,
                        output_format=output_format,
                        progress_callback=on_progress,
                    )
                progress_bar.empty()
                live_preview.empty()
                live_status.empty()
                prog_frames_slot.empty()
                prog_pct_slot.empty()
                prog_fps_slot.empty()
                prog_status_slot.empty()

                st.session_state["last_video_key"] = run_key
                st.session_state["last_video_result"] = video_result
                st.session_state["last_video_name"] = uploaded_video.name
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                progress_bar.empty()
                live_preview.empty()
                live_status.empty()
                prog_frames_slot.empty()
                prog_pct_slot.empty()
                prog_fps_slot.empty()
                prog_status_slot.empty()
                st.error(f"Video processing error: {exc}")
                return
            except Exception as exc:
                progress_bar.empty()
                live_preview.empty()
                live_status.empty()
                prog_frames_slot.empty()
                prog_pct_slot.empty()
                prog_fps_slot.empty()
                prog_status_slot.empty()
                st.error(f"Unexpected error while processing video: {exc}")
                return

    cached_result = st.session_state.get("last_video_result")
    if (
        isinstance(cached_result, VideoProcessingResult)
        and st.session_state.get("last_video_key") == run_key
    ):
        _render_video_summary(
            cached_result,
            st.session_state.get("last_video_name", uploaded_video.name),
            format_model_short_name(detector.model_name),
        )
    else:
        st.caption("Adjust settings if desired, then click **Run Video Detection** to begin.")


# ---------------------------------------------------------------------------
# Mode 3: Live OpenCV Webcam Detection
# ---------------------------------------------------------------------------
def render_webcam_mode(
    detector: ObjectDetector,
    confidence: float,
    iou: float,
    class_filter: list[str] | None,
) -> None:
    """Render the Live Webcam Detection mode using OpenCV."""
    model_short = format_model_short_name(detector.model_name)
    is_live = bool(st.session_state.get("webcam_running", False))
    status_pill = (
        '<span class="status-pill"><span class="dot-live"></span>Camera Live</span>'
        if is_live
        else '<span class="status-pill"><span class="dot-idle"></span>Camera Stopped</span>'
    )
    st.markdown(
        f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.5rem;">'
        f'<span style="color:#94A3B8;font-size:0.9rem;">Uses your local camera via OpenCV. Close Zoom, Teams, or Camera app before starting.</span>'
        f'{status_pill}</div>',
        unsafe_allow_html=True,
    )

    c_idx, c_start, c_stop = st.columns([1.0, 1.0, 1.0], gap="medium")
    with c_idx:
        camera_index = int(
            st.number_input(
                "Camera Index",
                min_value=0,
                max_value=5,
                value=config.DEFAULT_CAMERA_INDEX,
                step=1,
                help="0 is usually your built-in webcam; try 1 for an external USB camera.",
            )
        )
    with c_start:
        st.write("")
        st.write("")
        if st.button("▶️ Start Camera", type="primary", width="stretch"):
            st.session_state["webcam_running"] = True
            st.rerun()
    with c_stop:
        st.write("")
        st.write("")
        if st.button("⏹️ Stop Camera", width="stretch"):
            st.session_state["webcam_running"] = False
            st.rerun()

    # Always show real KPI placeholders so the layout stays crisp before & during streaming
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    metric_objects = m1.empty()
    metric_inf = m2.empty()
    metric_fps = m3.empty()
    metric_model = m4.empty()

    with metric_model.container():
        render_metric_card("Selected Model", model_short, f"Device: {detector.device_label}", accent="#F59E0B")

    if not st.session_state.get("webcam_running", False):
        with metric_objects.container():
            render_metric_card("Objects Detected", "—", "Start camera for live count", accent="#38BDF8")
        with metric_inf.container():
            render_metric_card("Inference Time", "—", "Waiting for stream", accent="#A78BFA")
        with metric_fps.container():
            render_metric_card("Live FPS", "—", "Waiting for stream", accent="#10B981")
        st.info("Click **Start Camera** above to begin real-time YOLOv8 webcam detection.")
        return

    render_panel_header(f"Live Camera Feed (Index {camera_index})", f"{config.WEBCAM_WIDTH} × {config.WEBCAM_HEIGHT} target")
    frame_placeholder = st.empty()
    counts_placeholder = st.empty()

    session = WebcamSession(
        camera_index=camera_index,
        width=config.WEBCAM_WIDTH,
        height=config.WEBCAM_HEIGHT,
    )

    try:
        with st.spinner(f"Opening camera index {camera_index}..."):
            session.open()

        while st.session_state.get("webcam_running", False):
            frame_result = session.read_and_detect(
                detector=detector,
                confidence=confidence,
                iou=iou,
                selected_classes=class_filter,
            )

            frame_placeholder.image(
                bgr_to_rgb(frame_result.annotated_bgr),
                channels="RGB",
                output_format="JPEG",
                width="stretch",
            )

            _record_overview_metrics(
                mode_label="Live Webcam",
                total_objects=frame_result.detection_count,
                processing_time=f"{frame_result.inference_time_ms:.1f} ms",
                fps_value=f"{frame_result.fps:.1f}",
            )
            with metric_objects.container():
                render_metric_card(
                    "Objects Detected",
                    str(frame_result.detection_count),
                    f"{len(frame_result.object_counts)} unique class(es)",
                    accent="#38BDF8",
                )
            with metric_inf.container():
                render_metric_card(
                    "Inference Time",
                    f"{frame_result.inference_time_ms:.1f} ms",
                    f"Device: {detector.device_label}",
                    accent="#A78BFA",
                )
            with metric_fps.container():
                render_metric_card(
                    "Live FPS",
                    f"{frame_result.fps:.1f}",
                    "Smoothed real-time FPS",
                    accent="#10B981",
                )

            if frame_result.object_counts:
                counts_placeholder.markdown(
                    render_live_count_chips(frame_result.object_counts),
                    unsafe_allow_html=True,
                )
            else:
                counts_placeholder.caption("No objects detected in the current frame.")

            time.sleep(0.01)

    except (ValueError, RuntimeError) as exc:
        st.session_state["webcam_running"] = False
        st.error(f"Webcam error: {exc}")
    except Exception as exc:
        st.session_state["webcam_running"] = False
        st.error(f"Unexpected webcam error: {exc}")
    finally:
        session.release()


# ---------------------------------------------------------------------------
# Main application layout
# ---------------------------------------------------------------------------
def main() -> None:
    _init_session_state()
    inject_custom_styles()

    # --- Sidebar controls (connected to ALL three modes) ---
    with st.sidebar:
        st.header("⚙️ Detection Settings")

        model_label = st.selectbox(
            "YOLO Model",
            options=list(config.AVAILABLE_MODELS.keys()),
            index=0,
            help="YOLOv8n is downloaded locally in models/ and runs fastest on CPU.",
        )
        selected_model_name = config.AVAILABLE_MODELS[model_label]

        try:
            detector_mtime = _detector_code_mtime()
            with st.spinner(f"Loading {selected_model_name}..."):
                detector = load_detector(selected_model_name, detector_mtime)
                if not isinstance(detector, ObjectDetector) or not hasattr(detector, "device_label"):
                    load_detector.clear()
                    detector = load_detector(selected_model_name, detector_mtime)
        except Exception as exc:
            st.error(f"Could not load model '{selected_model_name}': {exc}")
            st.stop()

        model_short = format_model_short_name(detector.model_name)
        st.caption(
            f"Model: **{model_short}** &nbsp;|&nbsp; "
            f"Device: **{detector.device_label}** &nbsp;|&nbsp; "
            f"Classes: **{len(detector.get_class_names())}**"
        )

        st.divider()

        confidence = st.slider(
            "Confidence Threshold",
            min_value=config.MIN_CONFIDENCE,
            max_value=config.MAX_CONFIDENCE,
            value=config.DEFAULT_CONFIDENCE,
            step=0.05,
            help="Higher values keep only detections the model is more sure about.",
        )

        iou = st.slider(
            "IoU Threshold",
            min_value=0.10,
            max_value=0.95,
            value=config.DEFAULT_IOU,
            step=0.05,
            help="Controls how strictly overlapping duplicate boxes are merged.",
        )

        selected_classes = st.multiselect(
            "Filter Classes (optional)",
            options=detector.get_class_names(),
            default=[],
            placeholder="All 80 classes",
            help="Leave empty to detect all supported objects, or pick specific ones.",
        )
        class_filter = selected_classes if selected_classes else None

        st.divider()

        if st.button("🔄 Reset / Clear Results", width="stretch"):
            reset_dashboard_results()
            st.rerun()

        st.caption(
            "Tip: Try raising **Confidence** to `0.50` on `bus.jpg` to filter out "
            "low-confidence guesses. For faster CPU video speed, use **YOLOv8n** + **720p**."
        )

    # --- Hero header banner ---
    st.markdown(
        f"""
        <div class="hero-header">
            <div>
                <div class="hero-title">🎯 {html.escape(config.APP_TITLE)}</div>
                <div class="hero-subtitle">{html.escape(config.APP_SUBTITLE)} &nbsp;•&nbsp; Image, Video &amp; Live Webcam Workspace</div>
            </div>
            <div class="hero-badges">
                <span class="status-pill"><span class="dot-accent"></span>{html.escape(model_short)}</span>
                <span class="status-pill"><span class="dot-live"></span>{html.escape(detector.device_label)}</span>
                <span class="status-pill">{len(detector.get_class_names())} Classes</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Dashboard Overview (live summary across runs; zero fake values) ---
    st.markdown("##### Dashboard Overview")
    overview_slot = st.empty()
    render_dashboard_overview(overview_slot, model_short, detector.device_label)
    st.write("")

    if st.session_state.get("reset_notice", False):
        st.session_state["reset_notice"] = False
        st.success("Dashboard cleared — uploaded files, cached video results, and camera state were reset.")

    # --- Mode switcher (renders only the active mode) ---
    mode = st.radio(
        "Detection Mode",
        options=[MODE_IMAGE, MODE_VIDEO, MODE_WEBCAM],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
    )

    if mode != MODE_WEBCAM and st.session_state.get("webcam_running", False):
        st.session_state["webcam_running"] = False

    if mode == MODE_IMAGE:
        render_image_mode(detector, confidence, iou, class_filter)
    elif mode == MODE_VIDEO:
        render_video_mode(detector, confidence, iou, class_filter)
    else:
        render_webcam_mode(detector, confidence, iou, class_filter)

    # Refresh overview strip immediately after Image/Video runs so top KPIs stay in sync
    render_dashboard_overview(overview_slot, model_short, detector.device_label)

    st.divider()
    render_about_section(model_short, detector.device_label, len(detector.get_class_names()))


if __name__ == "__main__":
    main()
