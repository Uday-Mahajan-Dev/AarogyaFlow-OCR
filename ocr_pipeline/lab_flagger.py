import re
from typing import Dict, Any, List, Optional
from .data_loader import lab_db

def _parse_range_from_string(ref: Optional[str]):
    """Parses '74 - 106' or '0.66 - 1.25' from report text."""
    if not ref:
        return None, None
    m = re.search(r"(\d+\.?\d*)\s*-\s*(\d+\.?\d*)", str(ref))
    if m:
        try:
            return float(m.group(1)), float(m.group(2))
        except ValueError:
            pass
    return None, None

def flag_lab_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    lab_db.load()
    flagged = []
    
    if not isinstance(results, list):
        return flagged

    for item in results:
        if not isinstance(item, dict):
            continue

        item_copy = dict(item)
        test_name = str(item.get("test_name") or "Unknown Test").strip()
        value_str = str(item.get("value") or "N/A").strip()
        
        item_copy["test_name"] = test_name
        item_copy["value"] = value_str

        # Extract numeric value
        num_match = re.search(r"[-+]?\d*\.?\d+", value_str)
        if not num_match:
            item_copy["flag"] = "UNSPECIFIED"
            item_copy["is_abnormal"] = False
            flagged.append(item_copy)
            continue
        
        val = float(num_match.group(0))
        item_copy["numeric_value"] = val

        # 1. First attempt: Use reference range directly extracted from report PDF
        ref_min, ref_max = _parse_range_from_string(item.get("reference_range"))
        
        # 2. Second attempt: Fallback to Kaggle DB if report range not captured
        ref = lab_db.lookup(test_name)
        if ref_min is None and ref:
            ref_min = ref.get("min_value")
            ref_max = ref.get("max_value")
            item_copy["standard_test_name"] = ref.get("test_name")
            if ref.get("unit") and not item_copy.get("unit"):
                item_copy["unit"] = ref.get("unit")

        item_copy["reference_min"] = ref_min
        item_copy["reference_max"] = ref_max

        # Specific clinical thresholds for key Indian lab parameters
        t = test_name.lower()
        crit_high = ref.get("critical_high") if ref else None
        crit_low = ref.get("critical_low") if ref else None

        if "hba1c" in t and crit_high is None:
            crit_high = 6.5
        if "homocysteine" in t and ref_max is not None:
            crit_high = ref_max
        if "vitamin d" in t or "25(oh)" in t:
            crit_low = 10.0
            if ref_min is None:
                ref_min = 30.0
        if "b12" in t and ref_min is not None:
            crit_low = ref_min

        flag = "NORMAL"
        is_abnormal = False

        if crit_high is not None and val >= crit_high:
            flag, is_abnormal = "CRITICAL_HIGH", True
        elif crit_low is not None and val <= crit_low:
            flag, is_abnormal = "CRITICAL_LOW", True
        elif ref_max is not None and val > ref_max:
            flag, is_abnormal = "HIGH", True
        elif ref_min is not None and val < ref_min:
            flag, is_abnormal = "LOW", True
        elif ref_min is None and ref_max is None:
            flag = "NO_RANGE_DATA"

        # Explicit report H/L markers in OCR text
        if str(item.get("report_flag") or "").upper() == "H" and flag == "NORMAL":
            flag, is_abnormal = "HIGH", True
        if str(item.get("report_flag") or "").upper() == "L" and flag == "NORMAL":
            flag, is_abnormal = "LOW", True

        item_copy["flag"] = flag
        item_copy["is_abnormal"] = is_abnormal
        flagged.append(item_copy)
    
    return flagged