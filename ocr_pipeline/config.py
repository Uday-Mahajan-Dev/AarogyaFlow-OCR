import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

DATA_DIR = BASE_DIR / "data"

# Local Ollama Config
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").strip()
OLLAMA_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:3b").strip()
OLLAMA_TEXT_MODEL = os.getenv("OLLAMA_TEXT_MODEL", "qwen2.5:3b").strip()

# Image Thresholds
BLUR_THRESHOLD = float(os.getenv("BLUR_THRESHOLD", 80.0))
GLARE_THRESHOLD = float(os.getenv("GLARE_THRESHOLD", 0.90))

# Data File Paths
NLEM_PATH = DATA_DIR / "nlem_formulary.json"
LAB_RANGES_PATH = DATA_DIR / "lab_ranges.json"

print("🖥️ Running in 100% LOCAL GPU mode (RTX 4050 + PaddleOCR + Ollama)")