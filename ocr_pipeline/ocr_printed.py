import numpy as np
from paddleocr import PaddleOCR
from typing import Dict, Any, List

class PrintedOCREngine:
    _instances = {}

    @classmethod
    def get_instance(cls, lang: str = "en") -> PaddleOCR:
        if lang not in cls._instances:
            # FAST CPU SETTINGS: Angle classification OFF + 960px detection limit
            cls._instances[lang] = PaddleOCR(
                use_angle_cls=False,
                det_limit_side_len=960,
                lang=lang,
                show_log=False
            )
        return cls._instances[lang]

def extract_printed_text(img_rgb: np.ndarray, lang: str = "en") -> Dict[str, Any]:
    ocr = PrintedOCREngine.get_instance(lang=lang)
    result = ocr.ocr(img_rgb, cls=False)

    lines: List[str] = []
    confidences: List[float] = []
    line_details: List[Dict[str, Any]] = []

    if result and len(result) > 0 and result[0]:
        for item in result[0]:
            if item and len(item) >= 2:
                bbox = item[0]
                text = item[1][0]
                confidence = float(item[1][1])

                lines.append(str(text))
                confidences.append(confidence)
                line_details.append({
                    "text": str(text),
                    "confidence": confidence,
                    "bbox": bbox
                })

    full_text = "\n".join(lines)
    avg_confidence = float(sum(confidences) / len(confidences)) if confidences else 0.0

    return {
        "text": full_text,
        "confidence": avg_confidence,
        "lines": line_details,
        "line_count": len(lines)
    }