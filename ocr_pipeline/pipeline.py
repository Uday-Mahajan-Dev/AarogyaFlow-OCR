import time
from typing import Dict, Any, List, Literal

from .config import GEMINI_API_KEY
from .quality_check import convert_bytes_to_images, check_image_quality, extract_digital_pdf_text
from .ocr_printed import extract_printed_text
from .ocr_handwritten import extract_handwritten_text
from .entity_extractor import extract_entities
from .lab_parser import correct_llm_lab_results
from .normalizer import normalize_medication_list
from .lab_flagger import flag_lab_results

DeclaredDocType = Literal["prescription", "lab_report", "discharge_summary", "other", "auto"]
DeclaredTextMode = Literal["printed", "handwritten", "auto"]


def process_document(
    file_bytes: bytes,
    filename: str = "document.png",
    doc_type: DeclaredDocType = "auto",
    text_mode: DeclaredTextMode = "auto",
    lang: str = "en",
) -> Dict[str, Any]:
    if not file_bytes:
        return {"status": "error", "message": "Empty file provided.", "ocr_text": "", "confidence": 0.0}

    is_pdf = filename.lower().endswith(".pdf") or file_bytes.startswith(b"%PDF")

    # ── PATH 1: Digital PDF (instant) ──
    if is_pdf:
        is_digital, digital_text, page_count = extract_digital_pdf_text(file_bytes)
        if is_digital:
            print(f"⚡ Digital PDF ({page_count} pages) — PyMuPDF fast path")
            effective_doc_type = "lab_report" if doc_type == "auto" else doc_type
            extracted_data = extract_entities(digital_text, declared_doc_type=effective_doc_type)

            normalized_meds = normalize_medication_list(extracted_data.get("medications") or [])
            raw_labs = extracted_data.get("lab_results") or []
            corrected_labs = correct_llm_lab_results(raw_labs, digital_text)
            flagged_labs = flag_lab_results(corrected_labs)

            safety_flags = [
                f"ABNORMAL_LAB: {lab.get('test_name')} is {lab.get('flag')} ({lab.get('value')})"
                for lab in flagged_labs
                if isinstance(lab, dict) and lab.get("is_abnormal") is True
            ]
            unmatched_meds = any(
                isinstance(m, dict) and m.get("needs_human_verification") for m in normalized_meds
            )

            return {
                "status": "success",
                "extraction_method": "digital_native_pdf",
                "document_type": extracted_data.get("document_type", effective_doc_type),
                "text_type": "digital",
                "page_count": page_count,
                "overall_confidence": 1.0,
                "ocr_text": digital_text,
                "patient_name": extracted_data.get("patient_name"),
                "date": extracted_data.get("date"),
                "diagnoses": extracted_data.get("diagnoses") or [],
                "medications": normalized_meds,
                "lab_results": flagged_labs,
                "clinical_notes": extracted_data.get("clinical_notes"),
                "safety_flags": safety_flags,
                "requires_human_confirmation": len(safety_flags) > 0 or unmatched_meds,
            }

    # ── PATH 2: Images / scans ──
    try:
        page_images = convert_bytes_to_images(file_bytes, filename=filename, dpi=150)
    except Exception as e:
        return {"status": "error", "message": f"Failed to parse image: {e}", "ocr_text": "", "confidence": 0.0}

    all_page_texts: List[str] = []
    page_confidences: List[float] = []
    detected_modes: List[str] = []
    total_pages = len(page_images)

    print(f"📄 Processing scanned document ({total_pages} page(s))...")

    for i, img_rgb in enumerate(page_images):
        t0 = time.time()

        is_ok, reject_reason, metrics = check_image_quality(img_rgb)
        if not is_ok:
            return {
                "status": "rejected",
                "rejection_reason": reject_reason,
                "failed_page": i + 1,
                "ocr_text": "",
                "confidence": 0.0,
            }

        # 1) Always try fast PaddleOCR first (local, reliable)
        printed_res = extract_printed_text(img_rgb, lang=lang)
        printed_text = (printed_res.get("text") or "").strip()
        printed_conf = float(printed_res.get("confidence") or 0.0)

        # 2) Use vision only if needed OR user forced handwritten
        need_vision = (
            text_mode == "handwritten"
            or printed_conf < 0.55
            or len(printed_text) < 15
        )

        if need_vision:
            hw_res = extract_handwritten_text(img_rgb, lang=lang)
            hw_text = (hw_res.get("text") or "").strip()
            if hw_text:
                res = hw_res
                mode = str(hw_res.get("engine") or "vision")
            else:
                # Vision failed (Gemini 404 / Ollama timeout) → keep Paddle text
                print("  ⚠️ Vision empty/failed — using PaddleOCR fallback")
                res = printed_res
                mode = "printed_fallback"
        else:
            res = printed_res
            mode = "printed"

        elapsed = time.time() - t0
        conf = float(res.get("confidence") or 0.0)
        print(f"  ⚡ [Page {i+1}/{total_pages}] {mode.upper()} in {elapsed:.2f}s (conf={conf:.2f})")

        all_page_texts.append(res.get("text") or "")
        page_confidences.append(conf if conf > 0 else printed_conf)
        detected_modes.append(mode)

    combined_text = "\n\n".join(all_page_texts).strip()
    avg_confidence = (
        float(sum(page_confidences) / len(page_confidences)) if page_confidences else 0.0
    )
    overall_mode = "mixed" if len(set(detected_modes)) > 1 else (detected_modes[0] if detected_modes else "printed")

    print("🧠 Extracting structured medical entities...")
    effective_doc_type = "prescription" if doc_type == "auto" else doc_type
    extracted_data = extract_entities(combined_text, declared_doc_type=effective_doc_type)

    normalized_meds = normalize_medication_list(extracted_data.get("medications") or [])
    raw_labs = extracted_data.get("lab_results") or []
    corrected_labs = correct_llm_lab_results(raw_labs, combined_text)
    flagged_labs = flag_lab_results(corrected_labs)

    safety_flags = [
        f"ABNORMAL_LAB: {lab.get('test_name')} is {lab.get('flag')} ({lab.get('value')})"
        for lab in flagged_labs
        if isinstance(lab, dict) and lab.get("is_abnormal") is True
    ]
    unmatched_meds = any(
        isinstance(m, dict) and m.get("needs_human_verification") for m in normalized_meds
    )

    method = "hybrid_local"
    if any("gemini" in m.lower() for m in detected_modes):
        method = "hybrid_gemini_paddle"
    elif overall_mode.startswith("printed"):
        method = "local_paddle_ocr"

    return {
        "status": "success",
        "extraction_method": method,
        "document_type": extracted_data.get("document_type", effective_doc_type),
        "text_type": overall_mode,
        "page_count": total_pages,
        "overall_confidence": round(avg_confidence, 2),
        "ocr_text": combined_text,
        "patient_name": extracted_data.get("patient_name"),
        "date": extracted_data.get("date"),
        "diagnoses": extracted_data.get("diagnoses") or [],
        "medications": normalized_meds,
        "lab_results": flagged_labs,
        "clinical_notes": extracted_data.get("clinical_notes"),
        "safety_flags": safety_flags,
        "requires_human_confirmation": (
            avg_confidence < 0.80
            or "handwritten" in overall_mode
            or len(safety_flags) > 0
            or unmatched_meds
            or not combined_text
        ),
    }