import json
import re
import ollama
from typing import Dict, Any, List
from .config import GEMINI_API_KEY, OLLAMA_HOST, OLLAMA_TEXT_MODEL
from .lab_parser import parse_lab_values_from_raw_text

SYSTEM_PROMPT = """You are an expert clinical data extraction engine.
Parse the provided medical text into a strict, clean JSON format.

Output MUST match this schema:
{
  "document_type": "prescription" | "lab_report" | "discharge_summary" | "other",
  "patient_name": string or null,
  "date": string or null,
  "diagnoses": [string],
  "medications": [
    {
      "raw_name": string,
      "dose": string or null,
      "frequency": string or null,
      "timing": string or null,
      "food_relation": "before_food" | "after_food" | "with_food" | null,
      "duration": string or null,
      "confidence": float
    }
  ],
  "lab_results": [
    {
      "test_name": string,
      "value": string,
      "unit": string or null,
      "reference_range": string or null
    }
  ],
  "clinical_notes": string or null
}

Strict Rules:
1. patient_name: Extract ONLY the person's full name (e.g. 'ASHVIKA', 'RAJAN SHARMA'). NEVER return 'Name', 'Patient', 'General', 'Client Name', or field labels.
2. medications: Extract brand/generic drug names cleanly into raw_name (e.g. 'Calpol', 'Delcon'). Separate doses (e.g. '250mg/5mL') and frequencies (e.g. 'Q6H'). DO NOT put lab test orders in medications!
3. Return ONLY the raw JSON object. No markdown code blocks, no explanations.
"""

def clean_patient_name(name: str) -> str:
    if not name or not isinstance(name, str):
        return ""
    cleaned = re.sub(r"^(?i)(patient\s*name|client\s*name|name)\s*[:\-\=]?\s*", "", name.strip()).strip()
    blacklisted = ["poor", "good", "diabetic", "control", "patient", "client", "information", "location", "sex", "name", "general", "biopsy", "client name"]
    if cleaned.lower() in blacklisted or len(cleaned) < 2:
        return ""
    return cleaned

def classify_document_type(text: str) -> str:
    text_lower = text.lower()
    lab_keywords = ["lab report", "biological ref", "reference interval", "pathology", "test report", "serum", "urine exam", "biopsy"]
    rx_keywords = ["rx", "prescription", "twice daily", "before food", "after food", "tab ", "cap ", "inj "]
    lab_score = sum(1 for kw in lab_keywords if kw in text_lower)
    rx_score = sum(1 for kw in rx_keywords if kw in text_lower)
    return "lab_report" if lab_score > rx_score else "prescription"

def fallback_regex_metadata(first_page_text: str) -> Dict[str, Any]:
    metadata = {"patient_name": None, "date": None}
    try:
        m_sterling = re.search(r"(?i):\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\s*\n\s*Name\b", first_page_text)
        if m_sterling:
            cand = m_sterling.group(1).strip()
            if "client" not in cand.lower() and "sterling" not in cand.lower():
                metadata["patient_name"] = cand

        if not metadata["patient_name"]:
            name_match = re.search(r"(?i)(?:patient\s+name|name)\s*[:\-\=]\s*([A-Z][A-Za-z\s\.]{2,30})", first_page_text)
            if name_match:
                cand = clean_patient_name(name_match.group(1).strip().split("\n")[0])
                if cand and "client" not in cand.lower():
                    metadata["patient_name"] = cand

        if not metadata["patient_name"]:
            name_match2 = re.search(r"(?i)(?:patient\s+name|name)\s+([A-Z][A-Za-z\s\.]{2,30})", first_page_text)
            if name_match2:
                cand = clean_patient_name(name_match2.group(1).strip().split("\n")[0])
                if cand and "client" not in cand.lower():
                    metadata["patient_name"] = cand

        for p in [
            r"(?i)registration\s+on\s*[:\-]?\s*(\d{1,2}[-/\s][A-Za-z0-9]{2,4}[-/\s]\d{2,4})",
            r"(?i)collected\s+on\s*[:\-]?\s*(\d{1,2}[-/\s][A-Za-z0-9]{2,4}[-/\s]\d{2,4})",
            r"(?i)(?:rep\.?\s*date|regn?\s*date|date)\s*[:\-]?\s*(\d{1,2}[-/\s][A-Za-z0-9]{2,4}[-/\s]\d{2,4})",
            r"\b(\d{1,2}[-/\s][A-Za-z]{3}[-/\s]?\d{4})\b",
            r"\b(\d{1,2}/\d{1,2}/\d{4})\b"
        ]:
            m = re.search(p, first_page_text)
            if m:
                metadata["date"] = m.group(1).strip()
                break
    except Exception:
        pass
    return metadata

def clean_json_response(raw_resp: str) -> str:
    cleaned = raw_resp.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()

def safe_parse_json(text_content: str) -> Dict[str, Any]:
    try:
        cleaned = clean_json_response(text_content)
        return json.loads(cleaned)
    except Exception:
        match = re.search(r"\{.*\}", text_content, re.DOTALL)
        if match:
            try: return json.loads(match.group(0))
            except Exception: pass
    return {}

from .ocr_handwritten import get_active_gemini_model

def extract_single_chunk(text_chunk: str, doc_type: str) -> Dict[str, Any]:
    import concurrent.futures
    from .ocr_handwritten import GEMINI_MODEL_CANDIDATES, _CACHED_WORKING_MODEL

    if GEMINI_API_KEY:
        try:
            from google import genai
            from ocr_pipeline import ocr_handwritten as oh
            client = genai.Client(api_key=GEMINI_API_KEY)
            prompt_content = f"{SYSTEM_PROMPT}\n\nDocument Type: {doc_type}\nText:\n{text_chunk}"

            models = []
            if oh._CACHED_WORKING_MODEL:
                models.append(oh._CACHED_WORKING_MODEL)
            for m in oh.GEMINI_MODEL_CANDIDATES:
                if m not in models:
                    models.append(m)

            for model_id in models:
                try:
                    def _call(mid=model_id):
                        r = client.models.generate_content(model=mid, contents=prompt_content)
                        return r.text.strip() if r and r.text else ""

                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                        raw = ex.submit(_call).result(timeout=12)
                    parsed = safe_parse_json(raw) if raw else {}
                    if parsed:
                        oh._CACHED_WORKING_MODEL = model_id
                        print(f"⚡ Gemini text OK via {model_id}")
                        return parsed
                except concurrent.futures.TimeoutError:
                    print(f"⏱️ Gemini text timeout on {model_id}")
                except Exception as e:
                    print(f"⚠️ Gemini text failed on {model_id}: {e}")
        except Exception as e:
            print(f"❌ Gemini text client failed: {e}")

    # Local Ollama text — 12s max
    def _run_ollama_text():
        import ollama
        client = ollama.Client(host=OLLAMA_HOST, timeout=12)
        response = client.chat(
            model=OLLAMA_TEXT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Document Type: {doc_type}\nText:\n{text_chunk}"},
            ],
            options={"temperature": 0.0, "num_predict": 300, "num_ctx": 1024},
        )
        return response["message"]["content"].strip()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            raw_text = ex.submit(_run_ollama_text).result(timeout=12)
        parsed = safe_parse_json(raw_text)
        if parsed:
            return parsed
    except concurrent.futures.TimeoutError:
        print("⏱️ Ollama text timed out (12s)")
    except Exception as e:
        print(f"❌ Ollama text failed: {e}")

    return {}

def extract_entities(ocr_text: str, declared_doc_type: str = "auto") -> Dict[str, Any]:
    if not ocr_text or not ocr_text.strip():
        return {"document_type": "other", "medications": [], "lab_results": []}

    doc_type = classify_document_type(ocr_text) if declared_doc_type == "auto" else declared_doc_type
    
    # 1. Instant Regex Metadata
    pages = ocr_text.split("\n\n")
    first_page = pages[0] if pages else ocr_text
    meta = fallback_regex_metadata(first_page)

    # 2. Instant Regex Lab Result Extraction (<0.02s for all pages!)
    regex_labs = parse_lab_values_from_raw_text(ocr_text)
    parsed_lab_results = []
    for k, v in regex_labs.items():
        parsed_lab_results.append({
            "test_name": v["test_name"],
            "value": v["value"],
            "unit": v.get("unit"),
            "reference_range": v.get("reference_range")
        })

    # FAST-PATH FOR LAB REPORTS: If regex captured 5+ lab tests, skip LLM calls entirely!
    if len(parsed_lab_results) >= 5 and doc_type == "lab_report":
        print(f"⚡ Fast-Path: Regex extracted {len(parsed_lab_results)} lab tests instantly — skipping LLM (<0.5s total)!")
        return {
            "document_type": doc_type,
            "patient_name": meta["patient_name"],
            "date": meta["date"],
            "diagnoses": [],
            "medications": [],
            "lab_results": parsed_lab_results,
            "clinical_notes": ""
        }

    # 3. Fast Single-Pass Extraction for Prescriptions
    lines = ocr_text.split("\n")
    condensed_lines = [
        line for line in lines 
        if not any(bad in line.lower() for bad in ["disclaimer", "authenticated", "address", "page ", "website:", "email:", "phone:", "referred test", "mc-2202", "scan qr"])
    ]
    condensed_text = "\n".join(condensed_lines[:60]) # Keep prompt compact for high speed
    
    print("🧠 Extracting structured medical entities...")
    llm_data = extract_single_chunk(condensed_text, doc_type)

    patient_name = meta["patient_name"] or clean_patient_name(str(llm_data.get("patient_name") or ""))
    date = meta["date"] or llm_data.get("date")
    medications = llm_data.get("medications") or []
    diagnoses = llm_data.get("diagnoses") or []
    notes = llm_data.get("clinical_notes") or ""

    llm_labs = llm_data.get("lab_results") or []
    existing_lab_names = {l["test_name"].lower() for l in parsed_lab_results}
    for l in llm_labs:
        if isinstance(l, dict) and "test_name" in l:
            if l["test_name"].lower() not in existing_lab_names:
                parsed_lab_results.append(l)

    return {
        "document_type": doc_type,
        "patient_name": patient_name if patient_name else None,
        "date": date if date else None,
        "diagnoses": list(set([d for d in diagnoses if isinstance(d, str)])),
        "medications": medications,
        "lab_results": parsed_lab_results,
        "clinical_notes": notes.strip()
    }