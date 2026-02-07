from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Paths
PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", ".")).resolve()
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", PROJECT_ROOT / "models"))

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = DATA_DIR / "outputs"

ENROLL_RAW_DIR = RAW_DIR / "enroll"
QUERIES_RAW_DIR = RAW_DIR / "queries"

ENROLL_PROC_DIR = PROCESSED_DIR / "enroll_16k_mono"
QUERIES_PROC_DIR = PROCESSED_DIR / "queries_16k_mono"

EMBEDDINGS_DIR = ARTIFACTS_DIR / "embeddings"
EMBEDDINGS_INDEX_PATH = EMBEDDINGS_DIR / "index.json"
THRESHOLDS_PATH = ARTIFACTS_DIR / "thresholds.json"

LOGS_DIR = ARTIFACTS_DIR / "logs"

# Audio / model constants
TARGET_SR = 16000  
# Matching
DEFAULT_THRESHOLD = float(os.getenv("SPEAKER_MATCH_THRESHOLD", "0.7"))

# Model identifiers
SPEECHBRAIN_ECAPA_SOURCE = os.getenv(
    "SPEECHBRAIN_ECAPA_SOURCE",
    "speechbrain/spkrec-ecapa-voxceleb",
)

DEVICE = os.getenv("DEVICE", "cuda")  # auto fallback handled elsewhere
