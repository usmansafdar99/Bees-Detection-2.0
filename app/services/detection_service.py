import cv2
import json
import time
import requests
import logging
import torch
from datetime import datetime
from collections import defaultdict
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from app.core import config

# Apply security fix for PyTorch 2.6+ (Structural models require weights_only=False)
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class BeeDetector:
    def __init__(self, model_path=str(config.MODEL_PATH)):
        self.model = YOLO(model_path)
        self.output_data = []
        self.id_seen_count = defaultdict(int)
        self.id_confidence = defaultdict(list)
        
    def format_timestamp(self, ts):
        """Unix timestamp to readable format"""
        return datetime.fromtimestamp(ts).strftime("%H:%M:%S.%f")[:-3]

    def send_to_api(self, data: dict):
        """Send tracking data to API"""
        try:
            url = f"{config.API_URL}/upload"
            resp = requests.post(url, json=data, timeout=0.1) # Fast timeout for real-time
            if resp.status_code != 200:
                logger.warning(f"API error: {resp.status_code}")
        except Exception:
            # Silent skip if API is down
            pass

    def run(self, video_path=str(config.DEFAULT_VIDEO), display=True, save_json=True):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Video file not found: {video_path}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Processing Video: {video_path} | Total frames: {total_frames}")

        frame_id = 0
        processed_count = 0
        start_time = time.time()

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_id % config.SKIP_FRAMES != 0:
                    frame_id += 1
                    continue

                timestamp = time.time()
                readable_ts = self.format_timestamp(timestamp)

                # Detection & Tracking
                results = self.model.track(
                    frame,
                    conf=config.CONF_THRESH,
                    iou=config.IOU_THRESH,
                    persist=True,
                    tracker=config.TRACKER_TYPE,
                    verbose=False,
                    imgsz=config.IMG_SIZE
                )

                detections = []
                if results[0].boxes is not None:
                    for box in results[0].boxes:
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        x1, y1, x2, y2 = map(float, box.xyxy[0])
                        track_id = int(box.id[0]) if box.id is not None else -1

                        if track_id != -1:
                            self.id_seen_count[track_id] += 1
                            self.id_confidence[track_id].append(conf)

                        detections.append({
                            "id": track_id,
                            "class": cls,
                            "class_name": "bee",
                            "confidence": round(conf, 4),
                            "bbox": {
                                "x1": round(x1, 2), "y1": round(y1, 2),
                                "x2": round(x2, 2), "y2": round(y2, 2)
                            }
                        })

                tracked_count = sum(1 for d in detections if d["id"] != -1)
                untracked_count = sum(1 for d in detections if d["id"] == -1)
                avg_conf = round(sum(d["confidence"] for d in detections) / len(detections), 4) if detections else 0.0

                frame_data = {
                    "frame_id": frame_id,
                    "timestamp": round(timestamp, 4),
                    "readable_time": readable_ts,
                    "video_second": round(frame_id / fps, 2),
                    "object_count": len(detections),
                    "tracked_count": tracked_count,
                    "untracked_count": untracked_count,
                    "avg_confidence": avg_conf,
                    "detections": detections,
                }

                self.output_data.append(frame_data)
                self.send_to_api(frame_data)

                if display:
                    annotated = results[0].plot()
                    cv2.putText(annotated, f"Bees: {len(detections)} (ID: {tracked_count})", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.imshow("Bee AI Tracking", annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                processed_count += 1
                frame_id += 1

                if processed_count % 50 == 0:
                    progress = (frame_id / total_frames) * 100 if total_frames > 0 else 0
                    logger.info(f"Progress: {progress:.1f}% | Processed: {processed_count} frames")

        except Exception as e:
            logger.error(f"Error during processing: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            
            if save_json:
                self.save_results()
            
            logger.info("Processing complete.")

    def save_results(self):
        unique_ids = set(self.id_seen_count.keys())
        summary = {
            "total_frames_processed": len(self.output_data),
            "unique_bee_ids": len(unique_ids),
            "id_statistics": {
                str(id_): {
                    "times_seen": self.id_seen_count[id_],
                    "avg_conf": round(sum(self.id_confidence[id_]) / len(self.id_confidence[id_]), 4),
                }
                for id_ in sorted(unique_ids)
            }
        }
        
        final_output = {"summary": summary, "frames": self.output_data}
        with open(config.OUTPUT_JSON, "w") as f:
            json.dump(final_output, f, indent=4)
        logger.info(f"Results saved to {config.OUTPUT_JSON}")

if __name__ == "__main__":
    detector = BeeDetector()
    detector.run()