# Bee AI Detection System 2.0 🐝

A production-ready AI system for real-time bee detection and tracking using YOLOv8.

## Project Structure
- `app/`: Source code for the system
  - `api/`: FastAPI backend
  - `core/`: Configuration and settings
  - `services/`: AI inference and tracking logic
- `data/`: Media and output data
- `models/`: YOLOv8 model files
- `frontend/`: Interactive dashboard

## Installation
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
Run the entire system (API + Detector):
```bash
python main.py
```

Run only the API:
```bash
python main.py --mode api
```

Run only the Detector:
```bash
python main.py --mode detector --video data/input/bee_video.mp4
```

## Features
- ✅ Real-time YOLOv8 tracking (BoTSORT)
- ✅ FastAPI backend for data serving
- ✅ Dynamic HTML/JS Dashboard
- ✅ Modular architecture
- ✅ Centralized configuration
