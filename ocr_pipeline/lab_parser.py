import re
from typing import Dict, List, Any

def parse_lab_values_from_raw_text(raw_text: str) -> Dict[str, Dict[str, Any]]:
    results = {}
    if not raw_text or not isinstance(raw_text, str):
        return results
        
    lines = [l.strip() for l in raw_text.split("\n") if l.strip()]
    
    test_patterns = {
        "Hemoglobin": r"(?i)^(hemoglobin|hgb)\b",
        "RBC Count": r"(?i)^(rbc\s*count)\b",
        "Hematocrit": r"(?i)^(hematocrit|pcv)\b",
        "MCV": r"(?i)^mcv\b",
        "MCH": r"(?i)^mch\b(?!c)",
        "MCHC": r"(?i)^mchc\b",
        "RDW CV": r"(?i)^rdw\s*cv\b",
        "WBC Count": r"(?i)^(wbc\s*count|total\s*wbc|tlc)\b",
        "Platelet Count": r"(?i)^(platelet\s*count)\b",
        "MPV": r"(?i)^mpv\b",
        "ESR": r"(?i)^esr\b",
        "Cholesterol": r"(?i)^cholesterol\b",
        "Triglyceride": r"(?i)^triglyceride\b",
        "HDL Cholesterol": r"(?i)^hdl\s*cholesterol\b",
        "Direct LDL": r"(?i)^direct\s*ldl\b",
        "VLDL": r"(?i)^vldl\b",
        "Fasting Blood Sugar": r"(?i)^(fasting\s*blood\s*sugar|fbs)\b",
        "HbA1c": r"(?i)^(hba1c|glycosylated)\b",
        "Mean Blood Glucose": r"(?i)^mean\s*blood\s*glucose\b",
        "T3": r"(?i)^t3\s*-",
        "T4": r"(?i)^t4\s*-",
        "TSH": r"(?i)^tsh\s*-",
        "Microalbumin": r"(?i)^microalbumin\b",
        "Total Protein": r"(?i)^total\s*protein\b",
        "Albumin": r"(?i)^albumin\b",
        "Globulin": r"(?i)^globulin\b",
        "A/G Ratio": r"(?i)^a/g\s*ratio\b",
        "Total Bilirubin": r"(?i)^total\s*bilirubin\b",
        "Conjugated Bilirubin": r"(?i)^conjugated\s*bilirubin\b",
        "Unconjugated Bilirubin": r"(?i)^unconjugated\s*bilirubin\b",
        "Delta Bilirubin": r"(?i)^delta\s*bilirubin\b",
        "Iron": r"(?i)^iron\b",
        "TIBC": r"(?i)^(total\s*iron\s*binding|tibc)\b",
        "Transferrin Saturation": r"(?i)^transferrin\s*saturation\b",
        "Homocysteine": r"(?i)^homocysteine\b",
        "Creatinine": r"(?i)^creatinine.*serum|^serum.*creatinine|^creatinine,\s*serum\b",
        "Urea": r"(?i)^urea\b",
        "Blood Urea Nitrogen": r"(?i)^blood\s*urea\s*nitrogen\b",
        "Uric Acid": r"(?i)^uric\s*acid\b",
        "Calcium": r"(?i)^calcium\b",
        "SGPT": r"(?i)^(sgpt|alt)\b",
        "SGOT": r"(?i)^(sgot|ast)\b",
        "Sodium": r"(?i)^sodium\s*\(na",
        "Potassium": r"(?i)^potassium\s*\(k",
        "Chloride": r"(?i)^chloride\s*\(cl",
        "Vitamin D": r"(?i)^25\(oh\)\s*vitamin\s*d|^vitamin\s*d\b",
        "Vitamin B12": r"(?i)^vitamin\s*b12\b",
        "PSA": r"(?i)^psa|^prostate\s*specific\b",
        "IgE": r"(?i)^ige\b",
        "Hb A": r"(?i)^hb\s*a\b(?!.*2)",
        "Hb A2": r"(?i)^hb\s*a2\b",
        "Foetal Hb": r"(?i)^(foetal\s*hb|hbf)\b",
    }
    
    for i, line in enumerate(lines):
        matched_test = None
        for test_name, pattern in test_patterns.items():
            if re.search(pattern, line):
                matched_test = test_name
                break
        
        if not matched_test:
            continue
        
        ref_range = None
        actual_value = None
        unit = None
        flag = None
        
        lookahead = lines[i+1 : i+12]
        
        for ahead_line in lookahead:
            if not ahead_line:
                continue
            
            if ahead_line in ["H", "L"] and flag is None:
                flag = ahead_line
                continue
            
            if re.match(r"(?i)^(mg/dl|g/dl|u/l|mmol/l|micromol/l|pg/ml|ng/ml|iu/ml|s/co|%|fl|pg|million/cmm|/cmm|cells/cumm|mm/1hr|micro\s*g/dl)$", ahead_line):
                unit = ahead_line
                continue
            
            range_match = re.search(r"(\d+\.?\d*)\s*-\s*(\d+\.?\d*)", ahead_line)
            if range_match and ref_range is None:
                ref_range = f"{range_match.group(1)} - {range_match.group(2)}"
                continue
            
            if ref_range is not None:
                val_match = re.match(r"^([<>]?\s*\d+\.?\d*)\s*$", ahead_line)
                if val_match:
                    actual_value = val_match.group(1).strip()
                    break
        
        if actual_value:
            results[matched_test.lower()] = {
                "test_name": matched_test,
                "value": actual_value,
                "unit": unit,
                "reference_range": ref_range,
                "report_flag": flag,
            }
    
    return results


def correct_llm_lab_results(
    llm_results: List[Dict[str, Any]],
    raw_text: str
) -> List[Dict[str, Any]]:
    if not isinstance(llm_results, list):
        llm_results = []

    regex_parsed = parse_lab_values_from_raw_text(raw_text)
    corrected = []
    matched_regex_keys = set()
    
    for lab in llm_results:
        if not isinstance(lab, dict):
            continue
        lab_copy = dict(lab)
        test_name = str(lab_copy.get("test_name") or "").lower()
        
        matched = None
        for rkey, rval in regex_parsed.items():
            if rkey in test_name or test_name in rkey:
                matched = rval
                matched_regex_keys.add(rkey)
                break
        
        if matched:
            lab_copy["value"] = matched["value"]
            lab_copy["regex_verified"] = True
            if matched.get("unit"):
                lab_copy["unit"] = matched["unit"]
            if matched.get("reference_range"):
                lab_copy["reference_range"] = matched["reference_range"]
            
            num_match = re.search(r"[-+]?\d*\.?\d+", matched["value"])
            if num_match:
                lab_copy["numeric_value"] = float(num_match.group(0))
        else:
            lab_copy["regex_verified"] = False
        
        corrected.append(lab_copy)
    
    for rkey, rval in regex_parsed.items():
        if rkey not in matched_regex_keys:
            num_match = re.search(r"[-+]?\d*\.?\d+", rval["value"])
            corrected.append({
                "test_name": rval["test_name"],
                "value": rval["value"],
                "unit": rval.get("unit"),
                "reference_range": rval.get("reference_range"),
                "numeric_value": float(num_match.group(0)) if num_match else None,
                "flag": "PENDING_EVALUATION",
                "is_abnormal": False,
                "regex_verified": True,
            })
    
    return corrected