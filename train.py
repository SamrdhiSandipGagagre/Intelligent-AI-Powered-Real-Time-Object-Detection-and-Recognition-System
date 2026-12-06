
from pathlib import Path
from ultralytics import YOLO

print("Starting YOLO Object Detection Training...")

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Dataset paths
DATASET_DIR = BASE_DIR / "dataset"
IMAGES_DIR = DATASET_DIR / "images" / "train2017"
LABELS_DIR = DATASET_DIR / "labels" / "train2017"

# Check folders
if not IMAGES_DIR.exists():
    raise FileNotFoundError(f"Images folder not found: {IMAGES_DIR}")

if not LABELS_DIR.exists():
    raise FileNotFoundError(f"Labels folder not found: {LABELS_DIR}")

images = list(IMAGES_DIR.glob("*.jpg"))
labels = list(LABELS_DIR.glob("*.txt"))

print("Images found:", len(images))
print("Labels found:", len(labels))

if len(images) == 0 or len(labels) == 0:
    raise FileNotFoundError("Dataset images or labels are missing!")

# Use existing data.yaml file
DATASET_PATH = DATASET_DIR / "data.yaml"

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"data.yaml not found: {DATASET_PATH}")

# Load YOLO model
model = YOLO("yolo11n.pt")

print("Starting training...")

results = model.train(
    data=str(DATASET_PATH.resolve()),
    epochs=50,
    imgsz=416,
    batch=4,
    device="cpu",
    workers=0,
    project=str(BASE_DIR / "runs"),
    name="object_detection",
    exist_ok=True,
    plots=True
)

print("Training completed!")

print("Best model location:")
print(BASE_DIR / "runs" / "object_detection" / "weights" / "best.pt")
