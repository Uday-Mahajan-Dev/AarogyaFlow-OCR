import sys
from pathlib import Path
import cv2
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ocr_pipeline import process_document
import json

def test_full_pipeline():
    print("==========================================================")
    print("  AarogyaFlow — Standalone OCR Pipeline End-to-End Test   ")
    print("==========================================================")

    # 1. Create a simulated prescription image
    img = np.full((350, 850, 3), 255, dtype=np.uint8)
    
    # Header
    cv2.putText(img, "APOLLO HOSPITALS OPD PRESCRIPTION", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 150), 2)
    cv2.putText(img, "Patient: Rajesh Verma | Date: 12-08-2025", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)
    cv2.line(img, (50, 110), (800, 110), (200, 200, 200), 2)
    
    # Medicines
    cv2.putText(img, "1. Tab Dolo 650mg - 1-0-1 after food x 5 days", (50, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(img, "2. Cap Augmentin 625mg - 1-0-1 after food x 5 days", (50, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(img, "3. Tab Pan-40 - 1-0-0 before food x 7 days", (50, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    # Encode to PNG bytes (as if uploaded by a user)
    _, img_bytes = cv2.imencode(".png", img)
    file_bytes = img_bytes.tobytes()

    print("\n--- Running process_document() ---")
    result = process_document(
        file_bytes=file_bytes,
        filename="apollo_prescription.png",
        doc_type="prescription"
    )

    print("\n✅ PIPELINE RESULT:")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    test_full_pipeline()