import io
import concurrent.futures
import numpy as np
from PIL import Image
from typing import Dict, Any, List
from .config import GEMINI_API_KEY, OLLAMA_HOST, OLLAMA_VISION_MODEL

# Order matters. Google currently tells new keys to use gemini-3.6-flash.
GEMINI_MODEL_CANDIDATES = [
    "gemini-3.6-flash",   # <-- THE one Google said
    "gemini-3-flash-preview",
    "gemini-2.0-flash",
]

_CACHED_WORKING_MODEL = None


def get_active_gemini_model(client=None) -> str:
    """Return cached working model. NEVER call models.list() (it can hang minutes)."""
    global _CACHED_WORKING_MODEL
    if _CACHED_WORKING_MODEL:
        return _CACHED_WORKING_MODEL
    return GEMINI_MODEL_CANDIDATES[0]


def _gemini_generate(client, model_id: str, contents) -> str:
    response = client.models.generate_content(model=model_id, contents=contents)
    if response and getattr(response, "text", None):
        return response.text.strip()
    return ""


def extract_handwritten_text(img_rgb: np.ndarray, lang: str = "en") -> Dict[str, Any]:
    prompt = f"""You are a specialized medical OCR assistant.
Transcribe ALL text from this medical document or prescription.
Language focus: {lang}
Rules:
1. Transcribe EXACTLY what is written, preserving layout and line breaks.
2. Capture dosages, frequencies (1-0-1, BD, TDS, OD, Q6H), and drug names.
3. If illegible, write [unclear].
4. Return ONLY the transcribed text."""

    pil_img = Image.fromarray(img_rgb)
    global _CACHED_WORKING_MODEL

    # ── PATH A: Gemini (hardcoded candidates, 10s timeout each, no models.list) ──
    if GEMINI_API_KEY:
        try:
            from google import genai
            client = genai.Client(api_key=GEMINI_API_KEY)

            models_to_try = []
            if _CACHED_WORKING_MODEL:
                models_to_try.append(_CACHED_WORKING_MODEL)
            for m in GEMINI_MODEL_CANDIDATES:
                if m not in models_to_try:
                    models_to_try.append(m)

            for model_id in models_to_try:
                try:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                        fut = ex.submit(_gemini_generate, client, model_id, [pil_img, prompt])
                        text = fut.result(timeout=12)
                    if text:
                        _CACHED_WORKING_MODEL = model_id
                        print(f"⚡ Gemini vision OK via {model_id}")
                        return {
                            "text": text,
                            "confidence": 0.65 if "[unclear]" in text.lower() else 0.88,
                            "has_unclear_tokens": "[unclear]" in text.lower(),
                            "engine": model_id,
                        }
                except concurrent.futures.TimeoutError:
                    print(f"⏱️ Gemini vision timeout on {model_id}")
                except Exception as e:
                    err = str(e)
                    if "404" in err or "NOT_FOUND" in err:
                        print(f"⚠️ Gemini vision 404 on {model_id}")
                    else:
                        print(f"⚠️ Gemini vision failed on {model_id}: {e}")
        except Exception as e:
            print(f"❌ Gemini client init failed: {e}")

    # ── PATH B: Ollama vision — short timeout only (optional) ──
    print("🔄 Gemini vision unavailable — trying Ollama vision (12s max)...")

    def _run_ollama():
        import ollama
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=75)
        img_bytes = buf.getvalue()
        client = ollama.Client(host=OLLAMA_HOST, timeout=12)
        response = client.chat(
            model=OLLAMA_VISION_MODEL,
            messages=[{"role": "user", "content": prompt, "images": [img_bytes]}],
            options={"temperature": 0.1, "num_ctx": 1024, "num_predict": 512},
        )
        return response["message"]["content"].strip()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            text = ex.submit(_run_ollama).result(timeout=12)
        if text:
            print(f"⚡ Ollama vision OK ({OLLAMA_VISION_MODEL})")
            return {
                "text": text,
                "confidence": 0.75,
                "has_unclear_tokens": "[unclear]" in text.lower(),
                "engine": OLLAMA_VISION_MODEL,
            }
    except concurrent.futures.TimeoutError:
        print("⏱️ Ollama vision timed out (12s) — aborting")
    except Exception as e:
        print(f"❌ Ollama vision failed: {e}")

    return {"text": "", "confidence": 0.0, "error": "vision_failed", "engine": "none"}