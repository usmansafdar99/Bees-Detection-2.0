import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics import YOLO
import cv2

torch.serialization.add_safe_globals([DetectionModel])

model = YOLO("best.pt")

image_path = "images.jpg"
img = cv2.imread(image_path)

results = model.predict(img, conf=0.25)

annotated = results[0].plot()

cv2.imwrite("detected_bees.jpg", annotated)
