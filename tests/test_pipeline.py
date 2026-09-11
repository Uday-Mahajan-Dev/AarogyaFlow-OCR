import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ocr_pipeline.entity_extractor import extract_entities
from ocr_pipeline.normalizer import normalize_medication_list
from ocr_pipeline.lab_flagger import flag_lab_results
import json

def test_intelligence_layer():
    print("=== TEST 1: Handwritten Prescription Text -> Normalized Meds ===")
    sample_rx = """
    Rx:
    1. Tal Dolo 650mg 1-0-1 after food x 5 days
    2. Cap Amocil 500mg TDS x 3 days
    3. Tab Pan-40 1-0-0 before food
    """
    print("Raw OCR Input:\n", sample_rx)
    
    # 1. Extract
    extracted = extract_entities(sample_rx, declared_doc_type="prescription")
    # 2. Normalize
    meds = normalize_medication_list(extracted.get("medications", []))
    
    print("\n✅ Extracted & Normalized Medications:")
    for m in meds:
        print(f" • Raw: '{m['raw_name']}' -> Generic: '{m['standard_name']}' | Dose: {m['dose']} | Freq: {m['frequency']} | Timing: {m['food_relation']} | Verified: {not m['needs_human_verification']}")

    print("\n=== TEST 2: Printed Lab Report Text -> Flagged Abnormal Values ===")
    sample_lab = """
    METROPOLIS HEALTHCARE LAB REPORT
    Patient: Ramesh Kumar, Age: 52
    Test Name           Result      Reference Interval
    HbA1c Glycated Hb   8.5 %       4.0 - 5.6 %
    Fasting Blood Sugar 145 mg/dL   70 - 99 mg/dL
    Hemoglobin          13.8 g/dL   12.0 - 17.5 g/dL
    Serum Creatinine    0.9 mg/dL   0.6 - 1.2 mg/dL
    """
    print("Raw OCR Input:\n", sample_lab)
    
    # 1. Extract
    lab_extracted = extract_entities(sample_lab, declared_doc_type="lab_report")
    # 2. Flag
    flagged_labs = flag_lab_results(lab_extracted.get("lab_results", []))
    
    print("\n✅ Extracted & Evaluated Lab Results:")
    for l in flagged_labs:
        print(f" • {l['test_name']}: {l['value']} -> Flag: [{l.get('flag')}] (Abnormal: {l.get('is_abnormal')})")

if __name__ == "__main__":
    test_intelligence_layer()