import argparse
import sys
import threading
import uvicorn
from app.api.main import app
from app.services.detection_service import BeeDetector
from app.core import config

def run_api():
    print(f"🚀 Starting API at {config.API_URL}")
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT, log_level="error")

def run_detector(video_path=None):
    print("🐝 Starting Bee Detector...")
    detector = BeeDetector()
    detector.run(video_path=video_path or str(config.DEFAULT_VIDEO))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bee AI Detection System")
    parser.add_argument("--mode", type=str, choices=["api", "detector", "both"], default="both",
                        help="Mode to run the system in")
    parser.add_argument("--video", type=str, help="Path to input video file")
    
    args = parser.parse_args()

    if args.mode == "api":
        run_api()
    elif args.mode == "detector":
        run_detector(args.video)
    elif args.mode == "both":
        # Run API in a separate thread
        api_thread = threading.Thread(target=run_api, daemon=True)
        api_thread.start()
        
        # Run detector in main thread
        run_detector(args.video)
