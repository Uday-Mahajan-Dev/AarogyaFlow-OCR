import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import cv2
import ollama
from ocr_pipeline.ocr_handwritten import extract_handwritten_text
from ocr_pipeline.config import OLLAMA_HOST, OLLAMA_VISION_MODEL

def test_handwritten():
    print("--- 1. Checking Ollama Connection & Available Models ---")
    try:
        client = ollama.Client(host=OLLAMA_HOST)
        models = client.list()
        print(f"Connected to Ollama at {OLLAMA_HOST}")
        available = [m.get("model", m.get("name")) for m in models.get("models", [])]
        print(f"Available Models: {available}")
        print(f"Target Vision Model: {OLLAMA_VISION_MODEL}")
    except Exception as e:
        print(f"❌ Failed to connect to Ollama: {e}")
        return

    print("\n--- 2. Creating Simulated Handwritten Prescription ---")
    img = np.full((300, 800, 3), 250, dtype=np.uint8)
    cv2.putText(img, "Rx: Tab Dolo 650mg 1-0-1 x 5 days", (30, 80), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 1.1, (20, 20, 150), 2)
    cv2.putText(img, "Cap Amoxil 500mg TDS after food", (30, 160), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 1.0, (20, 20, 150), 2)

    print("\n--- 3. Running Vision LLM ---")
    result = extract_handwritten_text(img, lang="en")
    
    print("\n✅ Result Details:")
    print("Text:\n", result.get("text"))
    print("Confidence:", result.get("confidence"))
    if "error" in result:
        print(f"❌ Caught Error: {result.get('error')}")

if __name__ == "__main__":
    test_handwritten()