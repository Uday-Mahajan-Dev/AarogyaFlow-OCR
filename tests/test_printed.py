import sys
from pathlib import Path

# Add project root to Python module search path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import cv2
from ocr_pipeline.quality_check import check_image_quality
from ocr_pipeline.ocr_printed import extract_printed_text

def run_test():
    print("--- 1. Creating Synthetic Test Image ---")
    img = np.full((200, 700, 3), 255, dtype=np.uint8)
    cv2.putText(
        img,
        "Dr. Sharma Clinic - Tab Crocin 500mg",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2
    )

    print("--- 2. Testing Quality Check ---")
    passed, reason, metrics = check_image_quality(img)
    print(f"Quality Passed: {passed}")
    print(f"Metrics: {metrics}")

    print("\n--- 3. Running PaddleOCR ---")
    print("(Downloading model weights if running for the first time...)")
    res = extract_printed_text(img, lang="en")

    print("\n✅ OCR Extracted Text:")
    print(res["text"])
    print(f"Average Confidence: {res['confidence']:.2f}")
    print(f"Lines Detected: {res['line_count']}")

if __name__ == "__main__":
    run_test()