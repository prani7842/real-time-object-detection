"""Quick verification test for src/detector.py using a real sample image.

Run from the project root with your virtual environment active:
    python test_detector.py
"""

from pathlib import Path
import json

import config
from src.detector import ObjectDetector


def main() -> None:
    sample_image = config.ASSETS_DIR / "bus.jpg"
    output_image = config.OUTPUTS_DIR / "bus_detected.jpg"

    print("=== Step 2: YOLOv8n Object Detector Verification ===")
    print(f"Loading model: {config.DEFAULT_MODEL_PATH}")

    detector = ObjectDetector()
    print(f"Model loaded successfully! Device: {detector.device}")
    print(f"Total supported classes: {len(detector.get_class_names())}")
    print(f"Model file exists in models/: {detector.model_path.exists()}")
    if detector.model_path.exists():
        size_mb = detector.model_path.stat().st_size / (1024 * 1024)
        print(f"Model file size: {size_mb:.2f} MB")

    print(f"\nRunning real detection on: {sample_image}")
    result = detector.detect_image_file(sample_image, confidence=config.DEFAULT_CONFIDENCE)

    saved_path = detector.save_annotated_image(result.annotated_image, output_image)

    print(f"Image size: {result.image_width} x {result.image_height} px")
    print(f"Inference time: {result.inference_time_ms:.2f} ms")
    print(f"Objects detected: {len(result.detections)}")
    print(f"Object counts: {result.object_counts}")
    print(f"Annotated image saved to: {saved_path}")

    print("\nStructured detection results:")
    structured = [det.to_dict() for det in result.detections]
    print(json.dumps(structured, indent=2))

    # Verify friendly error handling works as expected
    print("\n=== Error Handling Checks ===")
    try:
        detector.detect_image_file(config.ASSETS_DIR / "does_not_exist.jpg")
    except FileNotFoundError as exc:
        print(f"[PASS] Missing file handled: {exc}")

    try:
        detector.detect_image_file(sample_image, confidence=1.5)
    except ValueError as exc:
        print(f"[PASS] Invalid confidence handled: {exc}")

    try:
        detector.detect_image_file(sample_image, selected_classes=["dragon"])
    except ValueError as exc:
        print(f"[PASS] Unknown class handled: {exc}")

    print("\nAll checks finished.")


if __name__ == "__main__":
    main()
