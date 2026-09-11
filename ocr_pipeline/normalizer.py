import re
from typing import Dict, Any, List
from .data_loader import drug_db

NON_DRUG_KEYWORDS = [
    "cbc", "lft", "kft", "ldh", "marker", "viral", "flow", "cytogen", 
    "biopsy", "bm block", "mri", "x-ray", "ultrasound", "usg", "ct scan", 
    "culture", "smear", "organ donaton", "facility", "dharamshala",
    "molecular", "mm+", "mma+", "flow", "bank", "block", "donor", "agftoflife"
]

def is_likely_diagnostic_test(raw_name: str) -> bool:
    """Detects if a raw string is a lab/diagnostic order or OCR noise rather than a drug."""
    text = raw_name.lower().strip()
    
    # 1. Non-drug keywords
    for kw in NON_DRUG_KEYWORDS:
        if kw in text:
            return True
            
    # 2. Test names with '+' that don't have dosage units (e.g., "MM+FLOW", "CYTOGENETICS+")
    if "+" in text and not any(unit in text for unit in ["mg", "ml", "gm", "%"]):
        return True
        
    # 3. Unparsed OCR garbage strings with brackets/slashes
    if ("(" in text or "/" in text) and len(text) > 10 and not any(unit in text for unit in ["mg", "ml", "gm"]):
        return True
        
    return False

def normalize_medication_list(meds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalizes medications using Kaggle drug database and purges non-drug noise."""
    drug_db.load()
    normalized = []
    
    if not isinstance(meds, list):
        return normalized

    for med in meds:
        if not isinstance(med, dict):
            continue

        raw_name = str(med.get("raw_name") or "Unknown").strip()
        
        # Purge non-drug diagnostic test orders from medications array
        if is_likely_diagnostic_test(raw_name):
            print(f"🧹 Purged diagnostic order/noise from medications: '{raw_name}'")
            continue

        result = drug_db.lookup(raw_name)
        
        med_copy = dict(med)
        med_copy["raw_name"] = raw_name
        med_copy["standard_name"] = str(result.get("standard_name") or raw_name)
        med_copy["is_nlem_matched"] = bool(result.get("is_matched", False))
        med_copy["match_source"] = str(result.get("source", "unknown"))
        
        raw_conf = med.get("confidence")
        try:
            conf_val = float(raw_conf) if raw_conf is not None else 1.0
        except (ValueError, TypeError):
            conf_val = 1.0
        
        med_copy["confidence"] = conf_val
        med_copy["needs_human_verification"] = (
            conf_val < 0.75 or not result.get("is_matched", False)
        )
        normalized.append(med_copy)
    
    return normalized