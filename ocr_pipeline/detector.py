import numpy as np
from typing import Tuple, Literal
from .ocr_printed import extract_printed_text

TextMode = Literal["printed", "handwritten", "auto"]

def detect_text_type(img_rgb: np.ndarray, declared_mode: TextMode = "auto") -> Tuple[str, float]:
    """
    Determines whether a document contains printed text or doctor handwriting.
    
    Heuristic:
    - Runs a lightweight PaddleOCR pass.
    - If PaddleOCR finds text with high average confidence (> 0.65) across lines -> 'printed'.
    - If confidence is low (< 0.65) or no structured lines detected -> 'handwritten'.
    
    Returns: (detected_type: 'printed' | 'handwritten', confidence_score)
    """
    if declared_mode in ["printed", "handwritten"]:
        return declared_mode, 1.0

    # Fast probe with PaddleOCR
    ocr_result = extract_printed_text(img_rgb, lang="en")
    
    # If no lines found at all, likely handwriting or noisy image
    if ocr_result["line_count"] == 0:
        return "handwritten", 0.50
        
    avg_conf = ocr_result["confidence"]
    
    # Printed text typically scores > 0.80 in PaddleOCR. Doctor handwriting scores < 0.60
    if avg_conf >= 0.65 and ocr_result["line_count"] >= 1:
        return "printed", avg_conf
    else:
        return "handwritten", 1.0 - avg_conf