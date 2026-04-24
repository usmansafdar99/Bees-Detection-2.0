import json
import logging
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from app.core import config

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Bee AI Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global data store (in-memory for real-time demo, backed by JSON)
current_data = {"summary": {}, "frames": []}

def load_initial_data():
    global current_data
    try:
        if config.OUTPUT_JSON.exists():
            with open(config.OUTPUT_JSON, "r") as f:
                current_data = json.load(f)
            logger.info("Loaded initial data from JSON")
    except Exception as e:
        logger.error(f"Error loading initial data: {e}")

@app.on_event("startup")
async def startup_event():
    load_initial_data()

@app.get("/data")
def get_data():
    return current_data

@app.post("/upload")
async def upload_data(request: Request):
    global current_data
    try:
        new_frame_data = await request.json()
        
        # In a real app, you might save this to a database
        # For this demo, we append to the frames list
        current_data["frames"].append(new_frame_data)
        
        # Update summary (simple version)
        summary = current_data.get("summary", {})
        summary["total_frames_processed"] = len(current_data["frames"])
        
        unique_ids = set()
        for f in current_data["frames"]:
            for d in f.get("detections", []):
                if d["id"] != -1:
                    unique_ids.add(d["id"])
                    
        summary["unique_bee_ids"] = len(unique_ids)
        current_data["summary"] = summary
        
        return {"status": "success"}
    except Exception as e:
        logger.error(f"Upload error: {e}")
        return {"status": "error", "message": str(e)}

@app.get("/")
def read_root():
    return FileResponse("frontend/index.html")

# Serve frontend directory
app.mount("/static", StaticFiles(directory="frontend"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)