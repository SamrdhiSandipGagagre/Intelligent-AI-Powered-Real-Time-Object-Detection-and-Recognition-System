
from ultralytics import YOLO

# Load trained model
model = YOLO("runs/object_detection/weights/best.pt")

print("Object Detection Started!")

# Start webcam detection
model.predict(
    source=0,
    show=True,
    conf=0.5
)
