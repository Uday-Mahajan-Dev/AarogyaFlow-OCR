import time
import traceback
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Query, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

from ocr_pipeline import process_document

app = FastAPI(
    title="AarogyaFlow OCR & Document AI Microservice",
    description="Production-grade clinical data extraction engine utilizing PaddleOCR and Gemini Flash API.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── FAIL-SAFE PYDANTIC SCHEMAS ──
class MedicationSchema(BaseModel):
    raw_name: Optional[str] = "Unknown"
    standard_name: Optional[str] = "Unknown"
    dose: Optional[str] = None
    frequency: Optional[str] = None
    timing: Optional[str] = None
    food_relation: Optional[str] = None
    duration: Optional[str] = None
    confidence: Optional[float] = 1.0
    is_nlem_matched: Optional[bool] = False
    needs_human_verification: Optional[bool] = True

class LabResultSchema(BaseModel):
    test_name: Optional[str] = "Unknown Test"
    value: Optional[str] = "N/A"
    unit: Optional[str] = None
    reference_range: Optional[str] = None
    numeric_value: Optional[float] = None
    standard_test_name: Optional[str] = None
    reference_min: Optional[float] = None
    reference_max: Optional[float] = None
    flag: Optional[str] = "UNSPECIFIED"
    is_abnormal: Optional[bool] = False
    regex_verified: Optional[bool] = False

class ExtractionResponse(BaseModel):
    status: str
    extraction_method: str
    document_type: str
    text_type: str
    page_count: int
    overall_confidence: float
    ocr_text: str
    patient_name: Optional[str] = None
    date: Optional[str] = None
    diagnoses: List[str] = []
    medications: List[MedicationSchema] = []
    lab_results: List[LabResultSchema] = []
    clinical_notes: Optional[str] = None
    safety_flags: List[str] = []
    requires_human_confirmation: bool

@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    return {"status": "healthy", "timestamp": time.time()}

@app.post("/extract", response_model=ExtractionResponse, status_code=status.HTTP_200_OK)
async def extract_document_api(
    file: UploadFile = File(..., description="PDF or Image of document"),
    doc_type: str = Query("auto"),
    text_mode: str = Query("auto"),
    lang: str = Query("en")
):
    allowed_extensions = {".pdf", ".png", ".jpg", ".jpeg", ".webp"}
    file_ext = Path(file.filename).suffix.lower() if file.filename else ""
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format. Use: {list(allowed_extensions)}"
        )

    try:
        file_bytes = await file.read()
        
        result = process_document(
            file_bytes=file_bytes,
            filename=file.filename,
            doc_type=doc_type,
            text_mode=text_mode,
            lang=lang
        )
        
        if result.get("status") == "rejected":
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=result.get("rejection_reason", "Quality check failed")
            )
            
        if result.get("status") == "error":
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=result.get("message", "Pipeline processing error")
            )
            
        return result

    except HTTPException as he:
        raise he
    except Exception as e:
        print("\n❌ TRACEBACK EXCEPTION IN /extract:")
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal extraction error: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8001, reload=True)