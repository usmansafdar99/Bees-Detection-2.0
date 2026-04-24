import os
from pathlib import Path

# Base Directory
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# ─── PATHS ───────────────────────────────────────────
MODEL_PATH    = BASE_DIR / "models" / "best.pt"
INPUT_DIR     = BASE_DIR / "data" / "input"
OUTPUT_DIR    = BASE_DIR / "data" / "output"
DEFAULT_VIDEO = INPUT_DIR / "855711-hd_1920_1080_25fps.mp4"
OUTPUT_JSON   = OUTPUT_DIR / "bee_output.json"

# ─── API CONFIG ─────────────────────────────────────
API_HOST = "127.0.0.1"
API_PORT = 8000
API_URL  = f"http://{API_HOST}:{API_PORT}"

# ─── DETECTION CONFIG ───────────────────────────────
CONF_THRESH   = 0.30      
IOU_THRESH    = 0.45      
SKIP_FRAMES   = 2         
MAX_ID_LOST   = 10        # YOLOv8 tracking default
TRACKER_TYPE  = "botsort.yaml"
IMG_SIZE      = 640
