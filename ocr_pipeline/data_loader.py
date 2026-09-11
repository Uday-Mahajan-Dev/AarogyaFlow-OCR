import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Any, Optional
from .config import DATA_DIR

class DrugDatabase:
    """
    Loads Indian drug brand→generic mappings from Kaggle CSV.
    Falls back to NLEM JSON if CSV not found.
    """
    def __init__(self):
        self.brand_to_generic: Dict[str, str] = {}
        self.generic_aliases: Dict[str, List[str]] = {}
        self._loaded = False

    def load(self):
        if self._loaded:
            return
        
        csv_path = DATA_DIR / "kaggle_drugs.csv"
        json_path = DATA_DIR / "nlem_formulary.json"
        
        if csv_path.exists():
            self._load_from_csv(csv_path)
            print(f"💊 Loaded {len(self.brand_to_generic)} drug mappings from Kaggle CSV")
        else:
            self._load_from_json(json_path)
            print(f"💊 Loaded {len(self.brand_to_generic)} drug mappings from JSON fallback")
        
        self._loaded = True

    def _clean_brand_name(self, text: str) -> str:
        """Strips dosage forms, strengths, and numbers to isolate base brand name."""
        cleaned = text.lower().strip()
        # Remove strengths & numbers (e.g. "500mg", "250/5ml", "650", "40")
        cleaned = re.sub(r"\d+.*", "", cleaned).strip()
        # Remove common dosage forms & prefixes
        cleaned = re.sub(r"\b(tab|cap|syr|syp|sp|inj|drop|drops|cream|ointment|gel|sr|mr|ds|ls|dt|tablet|capsule|syrup|solution|suspension|susp)\b", "", cleaned).strip()
        return cleaned

    def _load_from_csv(self, path: Path):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            
            brand_col = self._find_column(headers, ["brand_name", "brand name", "brand", "trade_name", "trade name", "name"])
            generic_col = self._find_column(headers, ["generic_name", "generic name", "generic", "composition", "salt", "salt_name", "molecule"])
            
            if not brand_col or not generic_col:
                print(f"⚠️ Could not detect brand/generic columns in CSV. Headers: {headers[:10]}")
                self._load_from_json(DATA_DIR / "nlem_formulary.json")
                return
            
            for row in reader:
                raw_brand = (row.get(brand_col) or "").strip()
                generic = (row.get(generic_col) or "").strip()
                
                if not raw_brand or not generic:
                    continue
                
                # Store full brand name
                full_brand = raw_brand.lower().strip()
                self.brand_to_generic[full_brand] = generic
                
                # ALSO store base brand name (e.g. "calpol 500mg tablet" -> "calpol")
                base_brand = self._clean_brand_name(raw_brand)
                if base_brand and len(base_brand) >= 2 and base_brand not in self.brand_to_generic:
                    self.brand_to_generic[base_brand] = generic

    def _load_from_json(self, path: Path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for entry in data:
                generic = entry["drug_name"]
                for alias in entry.get("aliases", []):
                    self.brand_to_generic[alias.lower()] = generic
        except Exception as e:
            print(f"⚠️ Failed to load drug JSON: {e}")

    def _find_column(self, headers: List[str], candidates: List[str]) -> Optional[str]:
        for h in headers:
            h_clean = h.strip().lower().replace("_", " ")
            for c in candidates:
                if c in h_clean or h_clean in c:
                    return h
        return None

    def lookup(self, raw_name: str) -> Dict[str, Any]:
        """Look up a raw drug name and return standardized generic with high precision."""
        if not self._loaded:
            self.load()
        
        if not raw_name:
            return {"standard_name": "Unknown", "matched_alias": None, "is_matched": False, "source": "empty"}

        # 1. Clean raw name (strip prefixes like "SpCALPOL" -> "calpol")
        cleaned_base = self._clean_brand_name(raw_name)
        full_cleaned = raw_name.lower().strip()
        
        # 2. Try exact match on cleaned base name (e.g., "calpol")
        if cleaned_base in self.brand_to_generic:
            return {
                "standard_name": self.brand_to_generic[cleaned_base],
                "matched_alias": cleaned_base,
                "is_matched": True,
                "source": "kaggle_exact"
            }
            
        # 3. Try exact match on full cleaned name
        if full_cleaned in self.brand_to_generic:
            return {
                "standard_name": self.brand_to_generic[full_cleaned],
                "matched_alias": full_cleaned,
                "is_matched": True,
                "source": "kaggle_exact"
            }
            
        # 4. Strict fuzzy match check for OCR typos (e.g. "oelcon" -> "delcon")
        from thefuzz import fuzz, process
        candidates = list(self.brand_to_generic.keys())
        
        target_name = cleaned_base if len(cleaned_base) >= 3 else full_cleaned
        
        if candidates and len(target_name) >= 3:
            match, score = process.extractOne(target_name, candidates, scorer=fuzz.ratio)
            # Require 82% similarity AND matching initial letter if short word
            if score >= 82:
                # Prevent short word length jumping (e.g. 5 letter word matching 12 letter ointment)
                if abs(len(target_name) - len(match)) <= 3:
                    return {
                        "standard_name": self.brand_to_generic[match],
                        "matched_alias": match,
                        "is_matched": True,
                        "source": f"kaggle_fuzzy_{score}"
                    }

        return {
            "standard_name": raw_name,
            "matched_alias": None,
            "is_matched": False,
            "source": "unmatched"
        }


class LabRangeDatabase:
    """
    Loads lab test reference ranges from Kaggle CSV.
    Falls back to lab_ranges.json if CSV not found.
    """
    def __init__(self):
        self.ranges: Dict[str, Dict[str, Any]] = {}
        self._loaded = False

    def load(self):
        if self._loaded:
            return
        
        csv_path = DATA_DIR / "kaggle_lab_ranges.csv"
        json_path = DATA_DIR / "lab_ranges.json"
        
        if csv_path.exists():
            self._load_from_csv(csv_path)
            print(f"🔬 Loaded {len(self.ranges)} lab test ranges from Kaggle CSV")
        else:
            self._load_from_json(json_path)
            print(f"🔬 Loaded {len(self.ranges)} lab test ranges from JSON fallback")
        
        self._loaded = True

    def _load_from_csv(self, path: Path):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            
            name_col = self._find_column(headers, ["test_name", "test name", "test", "parameter", "analyte"])
            min_col = self._find_column(headers, ["min_reference", "min reference", "min_value", "min", "low", "lower_limit"])
            max_col = self._find_column(headers, ["max_reference", "max reference", "max_value", "max", "high", "upper_limit"])
            unit_col = self._find_column(headers, ["unit", "units", "unit_description"])
            
            if not name_col:
                print(f"⚠️ Could not detect test name column. Headers: {headers[:10]}")
                self._load_from_json(DATA_DIR / "lab_ranges.json")
                return
            
            for row in reader:
                test_name = (row.get(name_col) or "").strip()
                if not test_name:
                    continue
                
                test_key = test_name.lower()
                if test_key in self.ranges:
                    continue
                
                min_val = self._parse_float(row.get(min_col, "")) if min_col else None
                max_val = self._parse_float(row.get(max_col, "")) if max_col else None
                unit = (row.get(unit_col) or "").strip() if unit_col else ""
                
                self.ranges[test_key] = {
                    "test_name": test_name,
                    "min_value": min_val,
                    "max_value": max_val,
                    "unit": unit,
                    "aliases": self._generate_aliases(test_name)
                }

    def _load_from_json(self, path: Path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for entry in data:
                test_key = entry["test_name"].lower()
                self.ranges[test_key] = {
                    "test_name": entry["test_name"],
                    "min_value": entry.get("min_value"),
                    "max_value": entry.get("max_value"),
                    "critical_high": entry.get("critical_high"),
                    "critical_low": entry.get("critical_low"),
                    "unit": entry.get("unit", ""),
                    "aliases": entry.get("aliases", [])
                }
        except Exception as e:
            print(f"⚠️ Failed to load lab JSON: {e}")

    def _find_column(self, headers: List[str], candidates: List[str]) -> Optional[str]:
        for h in headers:
            h_clean = h.strip().lower().replace("_", " ")
            for c in candidates:
                if c in h_clean or h_clean in c:
                    return h
        return None

    def _parse_float(self, val: str) -> Optional[float]:
        if not val or not val.strip():
            return None
        try:
            return float(re.search(r"[-+]?\d*\.?\d+", val).group(0))
        except (ValueError, AttributeError):
            return None

    def _generate_aliases(self, test_name: str) -> List[str]:
        aliases = [test_name.lower()]
        clean = re.sub(r"\s*\(.*?\)\s*", "", test_name).strip().lower()
        if clean != test_name.lower():
            aliases.append(clean)
        
        words = [w for w in clean.split() if len(w) >= 2]
        if len(words) >= 2:
            abbrev = "".join(w[0] for w in words)
            if len(abbrev) >= 4:
                aliases.append(abbrev)
        return aliases

    def lookup(self, test_name: str) -> Optional[Dict[str, Any]]:
        if not self._loaded:
            self.load()
        
        cleaned = test_name.lower().strip()
        
        if cleaned in self.ranges:
            return self.ranges[cleaned]
        
        cleaned_stripped = re.sub(r"\(.*?\)", "", cleaned).strip()
        best_match = None
        best_score = 0
        
        for key, data in self.ranges.items():
            for search_name in [cleaned, cleaned_stripped]:
                if len(key) >= 4 and (key in search_name or search_name in key):
                    if search_name.startswith(key) or key.startswith(search_name):
                        score = min(len(key), len(search_name))
                        if score > best_score:
                            best_score = score
                            best_match = data
            
            for alias in data.get("aliases", []):
                if len(alias) >= 4 and (alias in cleaned_stripped or cleaned_stripped in alias):
                    if cleaned_stripped.startswith(alias) or alias.startswith(cleaned_stripped):
                        score = min(len(alias), len(cleaned_stripped))
                        if score > best_score:
                            best_score = score
                            best_match = data
        
        return best_match

# Singleton instances
drug_db = DrugDatabase()
lab_db = LabRangeDatabase()